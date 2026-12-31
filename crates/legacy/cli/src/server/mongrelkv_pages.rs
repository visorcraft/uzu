use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use mongrelkv::{MAX_HYBRID_PAGE_BYTES, MAX_MKKV_BLOB_BYTES};
use rocket::{
    Request, State,
    data::{ByteUnit, Data},
    delete, get,
    http::{ContentType, Status},
    post,
    request::{FromRequest, Outcome},
    response::status,
    serde::json::Json,
};
use serde::{Deserialize, Serialize};
use uzu_engine::mongrelkv::{
    MongrelKVConfig, MongrelKVError, MongrelKVRequest, VerifiedMongrelKVPage, VerifiedMongrelKVPayload,
    estimate_verified_page_memory_bytes, verify_page_bytes_for_cache,
};

use crate::server::{
    ChatState, ServerState,
    error::{OaiError, OaiErrorResponse},
};

pub const DEFAULT_PAGE_STORE_MAX_ENTRIES: usize = 64;
pub const DEFAULT_PAGE_STORE_MAX_BYTES: usize = 512 * 1024 * 1024;
const MAX_LABEL_LEN: usize = 128;

/// Pre-verified, `Arc`-shared cached MongrelKV page entry.
///
/// `PUT /v1/mongrelkv/pages` decodes, validates, and hashes the wire blob once;
/// subsequent `page_handle` hits clone only the `Arc` (zero 50-350 MiB wire copy
/// under the mutex, zero re-decode, and zero full-blob re-hash).
#[derive(Debug, Clone)]
pub struct CachedPageEntry {
    pub verified: Arc<VerifiedMongrelKVPage>,
    pub crc32: u32,
    pub sha256: String,
    #[allow(dead_code)]
    pub bytes_len: usize,
    /// Accurate host-memory charge (max of wire length and expanded decoded
    /// arrays, including MHSP FP32 recurrent `conv_state`/`state`/`indexer`).
    pub resident_bytes: usize,
}

#[derive(Debug, Default)]
struct StoreInner {
    entries: HashMap<(String, String), CachedPageEntry>,
    order: VecDeque<(String, String)>,
    total_bytes: usize,
}

#[derive(Debug)]
pub struct MongrelKVPageStore {
    max_entries: usize,
    max_total_bytes: usize,
    inner: Mutex<StoreInner>,
}

impl Default for MongrelKVPageStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MongrelKVPageStore {
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_PAGE_STORE_MAX_ENTRIES, DEFAULT_PAGE_STORE_MAX_BYTES)
    }

    pub fn with_limits(
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_total_bytes: max_total_bytes.max(1),
            inner: Mutex::new(StoreInner::default()),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entries.len()
    }

    #[cfg(test)]
    pub fn total_resident_bytes(&self) -> usize {
        self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner).total_bytes
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    pub fn put(
        &self,
        tenant_id: &str,
        requested_handle: Option<&str>,
        blob: Vec<u8>,
        strict_bolt_geometry: bool,
    ) -> Result<PutPageResponse, (&'static str, String)> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
        if blob.is_empty() || blob.len() > max_blob {
            return Err((
                "invalid_mongrel_kv_page",
                format!("MongrelKV page byte length {} outside [1, {max_blob}]", blob.len()),
            ));
        }
        if blob.len() > self.max_total_bytes {
            return Err((
                "invalid_mongrel_kv_request",
                format!("MongrelKV page size {} exceeds cache budget {}", blob.len(), self.max_total_bytes),
            ));
        }
        let cfg = MongrelKVConfig {
            strict_bolt_geometry,
            ..MongrelKVConfig::default()
        };
        let req = MongrelKVRequest {
            tenant_id: Some(tenant.clone()),
            ..MongrelKVRequest::default()
        };
        let bytes_len = blob.len();
        let (verified, crc32) = verify_page_bytes_for_cache(&blob, &req, &cfg).map_err(map_put_error)?;
        drop(blob);
        self.put_verified(&tenant, requested_handle, Arc::new(verified), crc32, bytes_len)
    }

    pub fn put_verified(
        &self,
        tenant_id: &str,
        requested_handle: Option<&str>,
        verified: Arc<VerifiedMongrelKVPage>,
        crc32: u32,
        bytes_len: usize,
    ) -> Result<PutPageResponse, (&'static str, String)> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
        if bytes_len == 0 || bytes_len > max_blob {
            return Err((
                "invalid_mongrel_kv_page",
                format!("MongrelKV page byte length {bytes_len} outside [1, {max_blob}]"),
            ));
        }
        let resident_bytes = bytes_len.max(estimate_verified_page_memory_bytes(&verified));
        if resident_bytes > self.max_total_bytes {
            return Err((
                "invalid_mongrel_kv_request",
                format!(
                    "MongrelKV decoded page resident memory ({resident_bytes} bytes; wire={bytes_len} bytes) exceeds cache budget {}",
                    self.max_total_bytes
                ),
            ));
        }
        let (fmt_label, n_tokens, n_layers) = match &verified.payload {
            VerifiedMongrelKVPayload::Mkkv(page) | VerifiedMongrelKVPayload::MkkvGenericGlobal(page) => {
                ("mkkv", page.n_tokens, page.layers.len())
            },
            VerifiedMongrelKVPayload::Mhsp(page) => ("mhsp", page.envelope.n_pos, page.layers.len()),
        };
        let sha = verified.page_sha256.clone();
        let handle = match requested_handle {
            Some(h) if !h.trim().is_empty() => normalize_label(h, "page_handle", false)?,
            _ => format!("mk_{}", &sha[..24]),
        };
        let entry = CachedPageEntry {
            verified,
            crc32,
            sha256: sha.clone(),
            bytes_len,
            resident_bytes,
        };
        let key = (tenant, handle.clone());
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(prev) = guard.entries.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.resident_bytes);
            guard.order.retain(|k| k != &key);
        }
        while guard.entries.len() >= self.max_entries
            || guard.total_bytes.saturating_add(resident_bytes) > self.max_total_bytes
        {
            let Some(oldest) = guard.order.pop_front() else {
                break;
            };
            if let Some(removed) = guard.entries.remove(&oldest) {
                guard.total_bytes = guard.total_bytes.saturating_sub(removed.resident_bytes);
            }
        }
        guard.entries.insert(key.clone(), entry);
        guard.order.push_back(key);
        guard.total_bytes = guard.total_bytes.saturating_add(resident_bytes);
        drop(guard);

        Ok(PutPageResponse {
            stored: true,
            page_handle: handle,
            sha256: sha,
            format: fmt_label.to_string(),
            n_tokens,
            n_layers,
            bytes: bytes_len,
        })
    }

    pub fn get(
        &self,
        tenant_id: &str,
        handle: &str,
    ) -> Result<CachedPageEntry, (&'static str, String)> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let clean_handle = normalize_label(handle, "page_handle", false)?;
        let key = (tenant, clean_handle.clone());
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.entries.get(&key).cloned().ok_or_else(|| {
            ("invalid_mongrel_kv_request", format!("MongrelKV page_handle '{clean_handle}' not found in tenant scope"))
        })?;
        if guard.order.back() != Some(&key) {
            guard.order.retain(|k| k != &key);
            guard.order.push_back(key);
        }
        Ok(entry)
    }

    pub fn delete(
        &self,
        tenant_id: &str,
        handle: &str,
    ) -> Result<bool, (&'static str, String)> {
        let tenant = normalize_label(tenant_id, "tenant_id", true)?;
        let clean_handle = normalize_label(handle, "page_handle", false)?;
        let key = (tenant, clean_handle);
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(removed) = guard.entries.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(removed.resident_bytes);
            guard.order.retain(|k| k != &key);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

fn map_put_error(err: MongrelKVError) -> (&'static str, String) {
    let code = match &err {
        MongrelKVError::UnsupportedArchitecture(_) => "unsupported_mongrel_kv_architecture",
        MongrelKVError::Security(_) => "mongrel_kv_security_error",
        _ => "invalid_mongrel_kv_page",
    };
    (code, err.to_string())
}

fn normalize_label(
    raw: &str,
    field: &str,
    allow_default: bool,
) -> Result<String, (&'static str, String)> {
    let s = raw.trim();
    if s.is_empty() {
        if allow_default {
            return Ok("default".to_string());
        }
        return Err(("invalid_mongrel_kv_request", format!("{field} must not be empty")));
    }
    if s.len() > MAX_LABEL_LEN
        || s.bytes().any(|b| b == 0 || b.is_ascii_control())
        || s.contains('/')
        || s.contains('\\')
        || s == "."
        || s == ".."
    {
        return Err((
            "invalid_mongrel_kv_request",
            format!("{field} contains forbidden characters or exceeds {MAX_LABEL_LEN} bytes"),
        ));
    }
    Ok(s.to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PutPageResponse {
    pub stored: bool,
    pub page_handle: String,
    pub sha256: String,
    pub format: String,
    pub n_tokens: u32,
    pub n_layers: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeletePageResponse {
    pub deleted: bool,
    pub page_handle: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub model: String,
    pub supports_mongrel_kv: bool,
    pub cached_pages: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropsResponse {
    pub model: String,
    pub supports_mongrel_kv: bool,
    pub supports_mongrel_kv_v2: bool,
    pub supports_mongrel_kv_hybrid: bool,
    pub supports_mongrel_kv_page_cache: bool,
    pub supports_mongrel_kv_binary_put: bool,
    pub supports_mongrel_kv_kv_min_pos: bool,
    pub mongrel_kv_format: &'static str,
    pub cached_pages: usize,
}

pub struct MongrelKVHeaders {
    pub tenant_id: Option<String>,
    pub handle: Option<String>,
    pub is_binary: bool,
}

#[rocket::async_trait]
impl<'r> FromRequest<'r> for MongrelKVHeaders {
    type Error = ();

    async fn from_request(req: &'r Request<'_>) -> Outcome<Self, Self::Error> {
        let tenant_id = req.headers().get_one("X-Tenant-Id").map(str::to_string);
        let handle = req
            .headers()
            .get_one("X-MongrelKV-Handle")
            .or_else(|| req.headers().get_one("X-MongrelKV-Page-Id"))
            .map(str::to_string);
        let is_binary = req.content_type().is_some_and(|ct| *ct == ContentType::Binary);
        Outcome::Success(Self {
            tenant_id,
            handle,
            is_binary,
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JsonPutPageBody {
    #[serde(default)]
    page_handle: Option<String>,
    #[serde(default)]
    tenant_id: Option<String>,
    #[serde(default)]
    mongrel_kv_v2_b64: Option<String>,
    #[serde(default)]
    mongrelkv_v2_b64: Option<String>,
    #[serde(default)]
    page_b64: Option<String>,
}

fn err_resp(
    status_code: Status,
    code: &str,
    message: String,
) -> status::Custom<Json<OaiErrorResponse>> {
    status::Custom(
        status_code,
        Json(OaiErrorResponse {
            error: OaiError {
                message,
                kind: if status_code == Status::NotFound {
                    "not_found_error".to_string()
                } else {
                    "invalid_request_error".to_string()
                },
                param: None,
                code: Some(code.to_string()),
            },
        }),
    )
}

pub fn build_props(
    model: &str,
    config: &MongrelKVConfig,
    has_validator: bool,
    page_store: &MongrelKVPageStore,
) -> PropsResponse {
    let active = config.is_enabled() && has_validator;
    PropsResponse {
        model: model.to_string(),
        supports_mongrel_kv: active,
        supports_mongrel_kv_v2: active,
        supports_mongrel_kv_hybrid: active,
        supports_mongrel_kv_page_cache: active,
        supports_mongrel_kv_binary_put: active,
        supports_mongrel_kv_kv_min_pos: active,
        mongrel_kv_format: if active {
            "mkkv+mhsp"
        } else {
            "none"
        },
        cached_pages: page_store.len(),
    }
}

#[get("/health")]
pub fn handle_health(
    state: &State<ServerState>,
    chat: Option<&State<ChatState>>,
) -> Json<HealthResponse> {
    let (enabled, cached) = chat.map_or((false, 0), |c| {
        (c.mongrel_kv_config.is_enabled() && c.mongrel_kv_validator.is_some(), c.mongrel_kv_page_store.len())
    });
    Json(HealthResponse {
        status: "ok",
        model: state.model_name.clone(),
        supports_mongrel_kv: enabled,
        cached_pages: cached,
    })
}

#[get("/props")]
pub fn handle_props(
    state: &State<ServerState>,
    chat: Option<&State<ChatState>>,
) -> Json<PropsResponse> {
    let props = match chat {
        Some(c) => build_props(
            &state.model_name,
            &c.mongrel_kv_config,
            c.mongrel_kv_validator.is_some(),
            &c.mongrel_kv_page_store,
        ),
        None => PropsResponse {
            model: state.model_name.clone(),
            supports_mongrel_kv: false,
            supports_mongrel_kv_v2: false,
            supports_mongrel_kv_hybrid: false,
            supports_mongrel_kv_page_cache: false,
            supports_mongrel_kv_binary_put: false,
            supports_mongrel_kv_kv_min_pos: false,
            mongrel_kv_format: "none",
            cached_pages: 0,
        },
    };
    Json(props)
}

#[post("/mongrelkv/pages", data = "<body>")]
pub async fn handle_put_mongrelkv_page(
    body: Data<'_>,
    headers: MongrelKVHeaders,
    chat: &State<ChatState>,
) -> Result<Json<PutPageResponse>, status::Custom<Json<OaiErrorResponse>>> {
    if !chat.mongrel_kv_config.is_enabled() {
        return Err(err_resp(
            Status::BadRequest,
            "mongrel_kv_disabled",
            "MongrelKV is disabled (no --enable-mongrel-kv-dir allowlist configured)".to_string(),
        ));
    }
    let raw = match body.open(ByteUnit::Mebibyte(256)).into_bytes().await {
        Ok(b) if b.is_complete() => b.into_inner(),
        Ok(_) => {
            return Err(err_resp(
                Status::BadRequest,
                "invalid_mongrel_kv_page",
                "MongrelKV page body exceeds 256 MiB ceiling".to_string(),
            ));
        },
        Err(e) => {
            return Err(err_resp(
                Status::BadRequest,
                "invalid_mongrel_kv_request",
                format!("failed to read request body: {e}"),
            ));
        },
    };
    let (tenant, handle, blob) = if headers.is_binary {
        (headers.tenant_id.as_deref().unwrap_or("default").to_string(), headers.handle.clone(), raw)
    } else {
        let parsed: JsonPutPageBody = serde_json::from_slice(&raw).map_err(|e| {
            err_resp(
                Status::BadRequest,
                "invalid_mongrel_kv_request",
                format!("invalid JSON body for /v1/mongrelkv/pages: {e}"),
            )
        })?;
        let b64_sources =
            [parsed.mongrel_kv_v2_b64.as_deref(), parsed.mongrelkv_v2_b64.as_deref(), parsed.page_b64.as_deref()];
        let present: Vec<&str> = b64_sources.into_iter().flatten().collect();
        if present.len() != 1 {
            return Err(err_resp(
                Status::BadRequest,
                "invalid_mongrel_kv_request",
                "expected exactly one of mongrel_kv_v2_b64, mongrelkv_v2_b64, or page_b64".to_string(),
            ));
        }
        let decoded = BASE64_STANDARD.decode(present[0].trim()).map_err(|e| {
            err_resp(Status::BadRequest, "invalid_mongrel_kv_request", format!("invalid base64 payload: {e}"))
        })?;
        let tenant = parsed.tenant_id.as_deref().or(headers.tenant_id.as_deref()).unwrap_or("default").to_string();
        let handle = parsed.page_handle.or(headers.handle);
        (tenant, handle, decoded)
    };

    // Decode, hash, and verify once on PUT; validate against the loaded model architecture
    // when available, then store the pre-verified `Arc<VerifiedMongrelKVPage>` directly.
    let bytes_len = blob.len();
    let req = MongrelKVRequest {
        tenant_id: Some(tenant.clone()),
        ..MongrelKVRequest::default()
    };
    let (verified, crc32) = verify_page_bytes_for_cache(&blob, &req, &chat.mongrel_kv_config).map_err(|e| {
        let (code, msg) = map_put_error(e);
        err_resp(Status::BadRequest, code, msg)
    })?;
    drop(blob);
    let verified = Arc::new(verified);

    if let Some(validator) = chat.mongrel_kv_validator.as_ref()
        && let Err(detail) = validator(Arc::clone(&verified) as Arc<dyn Any + Send + Sync>)
    {
        return Err(err_resp(Status::BadRequest, "invalid_mongrel_kv_page", detail));
    }

    let summary = chat
        .mongrel_kv_page_store
        .put_verified(&tenant, handle.as_deref(), verified, crc32, bytes_len)
        .map_err(|(code, msg)| err_resp(Status::BadRequest, code, msg))?;
    Ok(Json(summary))
}

#[delete("/mongrelkv/pages/<handle>")]
pub fn handle_delete_mongrelkv_page(
    handle: &str,
    headers: MongrelKVHeaders,
    chat: &State<ChatState>,
) -> Result<Json<DeletePageResponse>, status::Custom<Json<OaiErrorResponse>>> {
    if !chat.mongrel_kv_config.is_enabled() {
        return Err(err_resp(
            Status::BadRequest,
            "mongrel_kv_disabled",
            "MongrelKV is disabled (no --enable-mongrel-kv-dir allowlist configured)".to_string(),
        ));
    }
    let tenant = headers.tenant_id.as_deref().unwrap_or("default");
    match chat.mongrel_kv_page_store.delete(tenant, handle) {
        Ok(true) => Ok(Json(DeletePageResponse {
            deleted: true,
            page_handle: handle.to_string(),
        })),
        Ok(false) => Err(err_resp(
            Status::NotFound,
            "mongrel_kv_page_not_found",
            format!("MongrelKV page_handle '{handle}' not found"),
        )),
        Err((code, msg)) => Err(err_resp(Status::BadRequest, code, msg)),
    }
}
