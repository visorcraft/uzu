//! MongrelKV v1/v2 binary memory-page hydration for `uzu-engine`.
//!
//! Consumes the canonical `mongrelkv` crate (zero duplicated wire codec logic) to
//! verify and hydrate Mindfall Approach 2 binary pages into live `uzu-engine`
//! `AttentionState` (via backend-native Walsh-Hadamard + INT8 `AttentionPrepareKernel`)
//! and `DeltaNetState` (via transposed `[conv_dim, dconv - 1]` conv state + FP32
//! `[NV, DV, DK]` recurrent state) buffers across all `uzu-engine` backends
//! (`Cpu`, `Metal`, `Vulkan`, `WebGPU`).
//!
//! Supported formats:
//! - `MKKV` v1/v2 sparse global-only & multi-scope attention KV pages (`bf16`,
//!   `int8_g32`, `int4_g32`, and mixed v2 precisions such as `l23q8_restq4`) with
//!   exact empty-SWA semantics (unpopulated sliding-window layers keep
//!   `prefix_len() == 0` while advancing logical RoPE/log-scaling positions).
//! - `MHSP` v1/v2 Qwen4 hybrid GDN (`DeltaNet`) + QSA (`Attention`) pages (FP32
//!   v1 and disk-quantized `Int8Group32` / `Bf16` v2 restored once to FP32).
//!   Pages carrying unsupported subsystems (indexer ring, PLE conv, or MTP
//!   next-n state) fail closed with [`MongrelKVError::UnsupportedArchitecture`].
//! - `CHSP` v1/v2 Cascade 3 Mamba-2 hybrid pages are strictly verified and fail
//!   closed with [`MongrelKVError::UnsupportedArchitecture`] because `uzu-engine`
//!   does not implement a Mamba-2 SSM mixer.

use std::{
    any::Any,
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use half::{bf16, f16};
use mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_KV_HEADS, BOLT_LOCAL_HEAD_DIM, CHSP_FIXED_HEADER_BYTES, CascadeKvType,
    CascadeStatePage, ConfinedPageBundle, HYBRID_ENVELOPE_BYTES, HybridEnvelope, KvQuantKind, MAX_HYBRID_PAGE_BYTES,
    MAX_MANIFEST_BYTES, MAX_MKKV_BLOB_BYTES, MHSP_FIXED_HEADER_BYTES, MHSP_LAYER_ROW_BYTES, MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_QSA, MemoryPageManifest, MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy,
    PartialRopeDeltaTable, Qwen4KvType, Qwen4StatePage, RopeStyle, crc32_ieee, decode_mkkv_with_options,
    dequantize_hybrid_kv_to_f32, escape_standard_cache_salt, parse_manifest_json, sha256_hex,
    try_compute_prefix_cache_isolation_salt, verify_page_security,
};
use parking_lot::Mutex;

/// Canonical wire scope ID for architecture-agnostic global-only MKKV pages (`"generic_global"`).
pub const MKKV_SCOPE_ID_GENERIC_GLOBAL: u8 = 8;
const MKKV_GENERIC_GLOBAL_MAX_LAYERS: usize = 64;

fn validate_mkkv_tensor_wire_numeric(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    n_elements: usize,
) -> Result<(), MongrelKVError> {
    match quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = n_elements
                .checked_mul(2)
                .ok_or_else(|| MongrelKVError::Validation("MKKV bf16 size overflow".to_string()))?;
            if data.len() != exp_bytes || !scales_f16.is_empty() {
                return Err(MongrelKVError::Validation("MKKV bf16 buffer length mismatch".to_string()));
            }
            for &chunk in data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if (bits & 0x7F80) == 0x7F80 {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV bf16 payload contains non-finite value (0x{bits:04x})"
                    )));
                }
            }
            Ok(())
        },
        KvQuantKind::Int8Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(MongrelKVError::Validation(
                    "MKKV int8_g32 n_elements must be divisible by 32".to_string(),
                ));
            }
            let exp_scales = (n_elements / 32)
                .checked_mul(2)
                .ok_or_else(|| MongrelKVError::Validation("MKKV int8_g32 scales overflow".to_string()))?;
            if data.len() != n_elements || scales_f16.len() != exp_scales {
                return Err(MongrelKVError::Validation("MKKV int8_g32 buffer length mismatch".to_string()));
            }
            for (grp, &sb) in data.as_chunks::<32>().0.iter().zip(scales_f16.as_chunks::<2>().0) {
                let s_bits = u16::from_le_bytes(sb);
                if (s_bits & 0x8000) != 0 {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_bits_to_f32_finite(s_bits)?;
                for &b in grp {
                    let q = b as i8;
                    if q == i8::MIN {
                        return Err(MongrelKVError::Validation(
                            "MKKV int8_g32 contains non-canonical quantized value -128".to_string(),
                        ));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    if !(f32::from(q) * scale).is_finite() {
                        return Err(MongrelKVError::Validation(
                            "MKKV int8_g32 dequantized non-finite value".to_string(),
                        ));
                    }
                }
            }
            Ok(())
        },
        KvQuantKind::Int4Group32 => {
            if !n_elements.is_multiple_of(32) {
                return Err(MongrelKVError::Validation(
                    "MKKV int4_g32 n_elements must be divisible by 32".to_string(),
                ));
            }
            let exp_scales = (n_elements / 32)
                .checked_mul(2)
                .ok_or_else(|| MongrelKVError::Validation("MKKV int4_g32 scales overflow".to_string()))?;
            if data.len() != n_elements / 2 || scales_f16.len() != exp_scales {
                return Err(MongrelKVError::Validation("MKKV int4_g32 buffer length mismatch".to_string()));
            }
            for &sb in scales_f16.as_chunks::<2>().0 {
                let s_bits = u16::from_le_bytes(sb);
                let scale = f16_bits_to_f32_finite(s_bits)?;
                if !(8.0f32 * scale).is_finite() {
                    return Err(MongrelKVError::Validation(
                        "MKKV int4_g32 dequantized non-finite value".to_string(),
                    ));
                }
            }
            Ok(())
        },
    }
}

fn validate_mkkv_layer_wire_numeric(
    layer: &MkkvLayer,
    page_quant: KvQuantKind,
    n_tokens: u32,
    n_kv_heads: u16,
) -> Result<(), MongrelKVError> {
    let eff_quant = layer.effective_quant(page_quant);
    let n_el = (n_tokens as usize)
        .checked_mul(usize::from(n_kv_heads))
        .and_then(|v| v.checked_mul(usize::from(layer.head_dim)))
        .ok_or_else(|| MongrelKVError::Validation("MKKV layer element count overflow".to_string()))?;
    validate_mkkv_tensor_wire_numeric(&layer.k_data, &layer.k_scales_f16, eff_quant, n_el)?;
    validate_mkkv_tensor_wire_numeric(&layer.v_data, &layer.v_scales_f16, eff_quant, n_el)?;
    Ok(())
}

fn decode_mkkv_with_scope8(
    blob: &[u8],
    strict_bolt_geometry: bool,
) -> Result<(MkkvPage, u8), MongrelKVError> {
    if blob.len() < 20 || &blob[0..4] != b"MKKV" || blob[6] != MKKV_SCOPE_ID_GENERIC_GLOBAL {
        let page = decode_mkkv_with_options(blob, strict_bolt_geometry)?;
        let sid = page.scope.to_wire_id();
        return Ok((page, sid));
    }
    if strict_bolt_geometry {
        return Err(MongrelKVError::Validation(
            "MKKV scope_id 8 ('generic_global') is incompatible with strict Bolt geometry".to_string(),
        ));
    }
    let resolve_limit = |var_name: &str, default_bytes: usize, hard_max: usize| -> Result<usize, MongrelKVError> {
        match std::env::var(var_name) {
            Ok(raw) => {
                if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(MongrelKVError::Validation(format!(
                        "{var_name} must be a positive base-10 integer byte count"
                    )));
                }
                let parsed = raw.parse::<usize>().map_err(|_| {
                    MongrelKVError::Validation(format!(
                        "{var_name} value '{raw}' exceeds supported integer range"
                    ))
                })?;
                if parsed == 0 || parsed > hard_max {
                    return Err(MongrelKVError::Validation(format!(
                        "{var_name} ({parsed}) must be in 1..={hard_max}"
                    )));
                }
                Ok(parsed)
            }
            Err(std::env::VarError::NotPresent) => Ok(default_bytes),
            Err(std::env::VarError::NotUnicode(_)) => Err(MongrelKVError::Validation(format!(
                "{var_name} must be valid UTF-8 ASCII digits"
            ))),
        }
    };
    let default_blob = (1024usize * 1024 * 1024).max(MAX_MKKV_BLOB_BYTES);
    #[cfg(target_pointer_width = "64")]
    let (default_decoded, hard_blob, hard_decoded) = (
        4usize * 1024 * 1024 * 1024,
        4usize * 1024 * 1024 * 1024,
        16usize * 1024 * 1024 * 1024,
    );
    #[cfg(not(target_pointer_width = "64"))]
    let (default_decoded, hard_blob, hard_decoded) = (usize::MAX, usize::MAX, usize::MAX);
    let format_cap_hint = |var_name: &str, required: usize, hard_max: usize| -> String {
        if required > hard_max {
            format!("exceeds hard maximum {hard_max} bytes")
        } else {
            format!("set {var_name} to at least {required} to override")
        }
    };
    let max_blob_bytes = resolve_limit("MONGRELKV_MAX_BLOB_BYTES", default_blob, hard_blob)?;
    let max_decoded_bytes = resolve_limit("MONGRELKV_MAX_DECODED_BYTES", default_decoded, hard_decoded)?;
    if blob.len() > max_blob_bytes {
        let hint = format_cap_hint("MONGRELKV_MAX_BLOB_BYTES", blob.len(), hard_blob);
        return Err(MongrelKVError::Validation(format!(
            "MKKV blob length {} exceeds limit {max_blob_bytes} ({hint})",
            blob.len()
        )));
    }
    let version = u16::from_le_bytes([blob[4], blob[5]]);
    let quant_byte = blob[7];
    let group_size = u16::from_le_bytes([blob[8], blob[9]]);
    let n_kv_heads = u16::from_le_bytes([blob[10], blob[11]]);
    let n_tokens = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
    let n_layers = usize::from(u16::from_le_bytes([blob[16], blob[17]]));
    let flags = u16::from_le_bytes([blob[18], blob[19]]);
    if flags != 0 {
        return Err(MongrelKVError::Validation(format!("unsupported non-zero MKKV flags 0x{flags:04x}")));
    }
    if n_tokens == 0 || n_kv_heads == 0 {
        return Err(MongrelKVError::Validation("MKKV n_tokens and n_kv_heads must be >= 1".to_string()));
    }
    if n_layers == 0 || n_layers > MKKV_GENERIC_GLOBAL_MAX_LAYERS {
        return Err(MongrelKVError::Validation(format!(
            "MKKV generic_global n_layers ({n_layers}) must be in 1..={MKKV_GENERIC_GLOBAL_MAX_LAYERS}"
        )));
    }
    let is_mixed_v2 = match version {
        1 => false,
        2 => {
            if quant_byte != mongrelkv::MKKV_QUANT_MIXED_V2 || group_size != 0 {
                return Err(MongrelKVError::Validation("MKKV v2 header quant_id/group_size invalid".to_string()));
            }
            true
        },
        other => {
            return Err(MongrelKVError::Validation(format!("unsupported MKKV version {other}")));
        },
    };
    let page_quant = if is_mixed_v2 {
        KvQuantKind::Bf16
    } else {
        let q = KvQuantKind::from_v1_u8(quant_byte)
            .ok_or_else(|| MongrelKVError::Validation(format!("unknown MKKV v1 quant_id {quant_byte}")))?;
        if group_size != q.group_size() {
            return Err(MongrelKVError::Validation("MKKV v1 group_size mismatch".to_string()));
        }
        q
    };

    let mut pos = mongrelkv::MKKV_HEADER_BYTES;
    let mut prev_lid: Option<u16> = None;
    let mut expanded_fp32_bytes = 0usize;
    let mut layer_specs = Vec::with_capacity(n_layers);
    for idx in 0..n_layers {
        let (layer_id, head_dim, lq, k_len, v_len, ks_len, vs_len) = if !is_mixed_v2 {
            let end = pos
                .checked_add(mongrelkv::MKKV_V1_LAYER_DESC_BYTES)
                .ok_or_else(|| MongrelKVError::Validation("MKKV offset overflow".to_string()))?;
            let d = blob
                .get(pos..end)
                .ok_or_else(|| MongrelKVError::Validation("MKKV truncated v1 descriptor".to_string()))?;
            pos = end;
            let lid = u16::from_le_bytes([d[0], d[1]]);
            let hd = u16::from_le_bytes([d[2], d[3]]);
            if d[4] != 1 || d[5] != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MKKV v1 generic_global layer {lid} requires is_global=1 and reserved=0"
                )));
            }
            (
                lid,
                hd,
                page_quant,
                u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize,
                u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize,
                u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize,
                u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize,
            )
        } else {
            let end = pos
                .checked_add(mongrelkv::MKKV_V2_LAYER_DESC_BYTES)
                .ok_or_else(|| MongrelKVError::Validation("MKKV offset overflow".to_string()))?;
            let d = blob
                .get(pos..end)
                .ok_or_else(|| MongrelKVError::Validation("MKKV truncated v2 descriptor".to_string()))?;
            pos = end;
            let lid = u16::from_le_bytes([d[0], d[1]]);
            let hd = u16::from_le_bytes([d[2], d[3]]);
            let lq = KvQuantKind::from_v2_u8(d[4])
                .ok_or_else(|| MongrelKVError::Validation(format!("MKKV v2 invalid layer_quant_id {}", d[4])))?;
            if usize::from(d[5]) != usize::from(lq.group_size()) || d[6] != 0 || d[7] != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MKKV v2 layer {lid} invalid group_size or reserved bytes"
                )));
            }
            (
                lid,
                hd,
                lq,
                u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize,
                u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize,
                u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize,
                u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize,
            )
        };
        if head_dim == 0 {
            return Err(MongrelKVError::Validation(format!("MKKV layer {layer_id} head_dim must be >= 1")));
        }
        if let Some(prev) = prev_lid
            && layer_id <= prev
        {
            return Err(MongrelKVError::Validation(format!(
                "MKKV generic_global layer[{idx}] id ({layer_id}) must be strictly ascending after {prev}"
            )));
        }
        prev_lid = Some(layer_id);
        let (exp_dlen, exp_slen) = mongrelkv::mkkv::expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
        if k_len != exp_dlen || v_len != exp_dlen || ks_len != exp_slen || vs_len != exp_slen {
            return Err(MongrelKVError::Validation(format!(
                "MKKV layer {layer_id} payload/scale byte length mismatch"
            )));
        }
        let n_el = (n_tokens as usize)
            .checked_mul(usize::from(n_kv_heads))
            .and_then(|v| v.checked_mul(usize::from(head_dim)))
            .ok_or_else(|| MongrelKVError::Validation("MKKV element count overflow".to_string()))?;
        let layer_fp32 = n_el
            .checked_mul(8)
            .ok_or_else(|| MongrelKVError::Validation("MKKV FP32 size overflow".to_string()))?;
        expanded_fp32_bytes = expanded_fp32_bytes
            .checked_add(layer_fp32)
            .ok_or_else(|| MongrelKVError::Validation("MKKV expanded FP32 overflow".to_string()))?;
        let take_slice = |cursor: &mut usize, len: usize| -> Result<&[u8], MongrelKVError> {
            let end = cursor
                .checked_add(len)
                .ok_or_else(|| MongrelKVError::Validation("MKKV slice overflow".to_string()))?;
            let sl = blob
                .get(*cursor..end)
                .ok_or_else(|| MongrelKVError::Validation("MKKV truncated payload".to_string()))?;
            *cursor = end;
            Ok(sl)
        };
        let k_data = take_slice(&mut pos, k_len)?;
        let v_data = take_slice(&mut pos, v_len)?;
        let k_scales_f16 = take_slice(&mut pos, ks_len)?;
        let v_scales_f16 = take_slice(&mut pos, vs_len)?;
        layer_specs.push((layer_id, head_dim, lq, k_data, v_data, k_scales_f16, v_scales_f16));
    }
    if pos != blob.len() {
        return Err(MongrelKVError::Validation(format!(
            "MKKV trailing bytes after payload: {}",
            blob.len() - pos
        )));
    }
    if expanded_fp32_bytes > max_decoded_bytes {
        let hint = format_cap_hint("MONGRELKV_MAX_DECODED_BYTES", expanded_fp32_bytes, hard_decoded);
        return Err(MongrelKVError::Validation(format!(
            "MKKV expanded FP32 size {expanded_fp32_bytes} exceeds limit {max_decoded_bytes} ({hint})"
        )));
    }
    let mut layers = Vec::with_capacity(n_layers);
    for (layer_id, head_dim, lq, k_data, v_data, k_scales_f16, v_scales_f16) in layer_specs {
        let layer = MkkvLayer {
            layer_id,
            head_dim,
            is_global: true,
            quant: is_mixed_v2.then_some(lq),
            k_data: k_data.to_vec(),
            v_data: v_data.to_vec(),
            k_scales_f16: k_scales_f16.to_vec(),
            v_scales_f16: v_scales_f16.to_vec(),
        };
        validate_mkkv_layer_wire_numeric(&layer, page_quant, n_tokens, n_kv_heads)?;
        layers.push(layer);
    }
    Ok((
        MkkvPage {
            scope: MongrelKvScope::Fa5To23GlobalOnly,
            quant: page_quant,
            group_size: if is_mixed_v2 { 0 } else { group_size },
            n_tokens,
            n_kv_heads,
            is_mixed_v2,
            layers,
        },
        MKKV_SCOPE_ID_GENERIC_GLOBAL,
    ))
}

fn verify_generic_global_manifest(
    page: &MkkvPage,
    manifest: Option<&MemoryPageManifest>,
) -> Result<(), MongrelKVError> {
    let Some(m) = manifest else {
        return Ok(());
    };
    if !m.layer_set.is_empty() {
        let expected: Vec<u16> = page.layers.iter().map(|l| l.layer_id).collect();
        if m.layer_set != expected {
            return Err(MongrelKVError::Security(format!(
                "manifest layer_set {:?} does not match generic_global MKKV layers {:?}",
                m.layer_set, expected
            )));
        }
    }
    if !m.quantization.is_empty() {
        let exp_q = if page.is_mixed_v2 {
            "mixed_v2"
        } else {
            page.quant.as_str()
        };
        if m.quantization != exp_q {
            return Err(MongrelKVError::Security(format!(
                "manifest quantization '{}' does not match MKKV '{}'",
                m.quantization, exp_q
            )));
        }
    }
    Ok(())
}
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
        Context, Kernels,
        gpu_types::{qkv_norm::QKVNormParams, rope::RoPEKind},
        kernel::{AttentionPrepareKernel, kv_layout::KVLayout},
    },
    data_type::DataType,
    encodable_block::{
        mixer::{
            MixerState,
            attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionState, rope::RoPEAxes},
            delta_net::{DeltaNet, DeltaNetState},
        },
        transformer::{Transformer, TransformerState},
    },
    engine::language_model::{LanguageModel, state::LanguageModelState},
};

/// Policy governing unpopulated sliding-window attention (SWA) layers during
/// sparse `MKKV` hydration (e.g. Bolt E4B `fa_5_11_17_23`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SwaUnpopulatedPolicy {
    /// Mindfall Approach 2 default: keep unpopulated SWA layers strictly empty
    /// (`prefix_len() == 0`, preventing phantom softmax mass and stale-data
    /// leakage) while advancing their logical RoPE & log-scaling positions by
    /// `n_tokens` so continuation queries rotate at exact positions.
    #[default]
    CompactSkip,
    /// Strict mode: reject sparse pages unless every owned attention layer in
    /// the model is explicitly populated.
    Reject,
}

/// Engine/server configuration governing MongrelKV page loading and verification.
///
/// MongrelKV is **disabled by default** (`allowed_page_dirs` is empty) so zero
/// filesystem access occurs and all requests fail closed unless an operator
/// explicitly configures at least one allowlisted directory.
#[derive(Debug, Clone)]
pub struct MongrelKVConfig {
    /// Confined allowlist of directories from which page files (and their
    /// optional `.manifest.json` / `.raw` sidecars) may be loaded. Empty means
    /// MongrelKV is disabled.
    pub allowed_page_dirs: Vec<PathBuf>,
    /// Cryptographic and provenance security policy enforced before hydration.
    pub security_policy: PageSecurityPolicy,
    /// Behavior for unpopulated SWA layers on sparse `MKKV` pages.
    pub swa_unpopulated_policy: SwaUnpopulatedPolicy,
    /// Optional default RoPE base used for `MKKV` key rebasing when `delta_pos != 0`.
    pub default_rope_base: Option<f64>,
    /// Optional default rotated RoPE dimension for `MKKV` key rebasing.
    pub default_rope_dim: Option<usize>,
    /// RoPE pairing convention for `MKKV` key rebasing (default: `Gemma4Proportional`).
    pub default_rope_style: RopeStyle,
    /// Enforce strict Bolt E4B layer/head-dim geometry when decoding `MKKV` pages (default: `false`).
    pub strict_bolt_geometry: bool,
    /// Opt-in immutable path cache for disk-backed pages (default: `false`, TOCTOU-safe).
    /// When `false`, disk pages are always loaded via a single pinned `dirfd` and hashed
    /// against the TOCTOU-safe digest cache. When `true`, callers assert pages at a path are
    /// content-immutable; per-request security, provenance, and temporal bounds are still
    /// re-verified on every hit.
    pub immutable_page_cache: bool,
}

impl Default for MongrelKVConfig {
    fn default() -> Self {
        Self {
            allowed_page_dirs: Vec::new(),
            security_policy: PageSecurityPolicy::default(),
            swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
            default_rope_base: None,
            default_rope_dim: None,
            default_rope_style: RopeStyle::Gemma4Proportional,
            strict_bolt_geometry: false,
            immutable_page_cache: false,
        }
    }
}

impl MongrelKVConfig {
    pub fn is_enabled(&self) -> bool {
        !self.allowed_page_dirs.is_empty()
    }
}

/// Per-request MongrelKV hydration parameters.
#[derive(Debug, Clone, Default)]
pub struct MongrelKVRequest {
    pub page_path: PathBuf,
    pub pos_offset: u32,
    pub tenant_id: Option<String>,
    pub system_prompt_sha256: Option<String>,
    pub base_fingerprint: Option<String>,
    pub captured_token_origin: Option<u32>,
    pub expected_crc32: Option<u32>,
    pub expected_sha256: Option<String>,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<usize>,
    pub rope_style: Option<RopeStyle>,
}

/// Fail-closed error type for all MongrelKV verification and hydration paths.
#[derive(Debug, Error)]
pub enum MongrelKVError {
    #[error("MongrelKV is disabled (no --enable-mongrel-kv-dir allowlist configured)")]
    Disabled,
    #[error("MongrelKV security check failed: {0}")]
    Security(String),
    #[error("MongrelKV validation failed: {0}")]
    Validation(String),
    #[error("MongrelKV geometry mismatch: {0}")]
    GeometryMismatch(String),
    #[error("MongrelKV unsupported architecture: {0}")]
    UnsupportedArchitecture(String),
    #[error(
        "MongrelKV pos_offset mismatch: request requested pos_offset={expected_pos_offset}, \
         but engine state is at context_length={actual_context_length}"
    )]
    PositionOffsetMismatch {
        expected_pos_offset: u32,
        actual_context_length: u32,
    },
    #[error("MongrelKV hydration requires {required} tokens, exceeding context limit {limit}")]
    ContextLengthExceeded {
        required: u32,
        limit: u32,
    },
    #[error("MongrelKV backend error: {0}")]
    Backend(String),
}

impl From<mongrelkv::Error> for MongrelKVError {
    fn from(err: mongrelkv::Error) -> Self {
        match err {
            mongrelkv::Error::Security(msg) => Self::Security(msg),
            mongrelkv::Error::Validation(msg) => Self::Validation(msg),
            mongrelkv::Error::Io(err) => Self::Security(format!("I/O error: {err}")),
            mongrelkv::Error::Json(err) => Self::Validation(format!("manifest JSON error: {err}")),
        }
    }
}

/// Decoded and cryptographically verified payload ready for atomic engine hydration.
///
/// Wraps decoded layer payloads in `Arc` so cached `page_handle` hits rebind
/// per-request metadata (such as `isolation_salt` or `rope_*`) in O(1) without
/// copying 50-350 MiB KV buffers.
#[derive(Debug, Clone)]
pub enum VerifiedMongrelKVPayload {
    Mkkv(Arc<MkkvPage>),
    /// Architecture-agnostic global-only `MKKV` page (`scope_id = 8`, `"generic_global"`).
    MkkvGenericGlobal(Arc<MkkvPage>),
    Mhsp(Arc<Qwen4StatePage>),
}

/// Immutable, pre-verified MongrelKV page artifact returned by
/// [`load_and_verify_page`] so HTTP handlers can return HTTP 400 before
/// committing a response and hand the verified payload to the engine without
/// re-opening the file on disk (zero TOCTOU).
#[derive(Debug, Clone)]
pub struct VerifiedMongrelKVPage {
    pub format: PageFormat,
    pub page_sha256: String,
    pub isolation_salt: String,
    pub pos_offset: u32,
    pub captured_token_origin: u32,
    pub n_tokens: u32,
    pub rope_base: Option<f64>,
    pub rope_dim: Option<usize>,
    pub rope_style: RopeStyle,
    pub swa_unpopulated_policy: SwaUnpopulatedPolicy,
    pub manifest: Option<MemoryPageManifest>,
    pub payload: VerifiedMongrelKVPayload,
}

/// Summary report emitted after atomic hydration succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongrelKVHydrationReport {
    pub format: PageFormat,
    pub page_sha256: String,
    pub isolation_salt: String,
    pub pos_offset: u32,
    pub n_tokens: u32,
    pub delta_pos: i128,
    pub populated_attention_layers: Vec<u32>,
    pub skipped_swa_layers: Vec<u32>,
    pub populated_deltanet_layers: Vec<u32>,
}

/// Compute the prefix-cache isolation key for a standard (non-MongrelKV) request.
///
/// Escapes any caller-supplied salt attempting to forge the reserved
/// `mongrelkv:` prefix so standard requests can never alias MongrelKV-hydrated
/// cache states.
pub fn standard_prefix_cache_salt(user_salt: Option<&str>) -> String {
    escape_standard_cache_salt(user_salt.unwrap_or_default())
}

/// Parse a RoPE style identifier string (`gemma4_proportional`, `neox`, `norm`).
pub fn parse_rope_style(raw: &str) -> Result<RopeStyle, MongrelKVError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gemma4_proportional" | "gemma4" => Ok(RopeStyle::Gemma4Proportional),
        "neox" => Ok(RopeStyle::NeoX),
        "norm" => Ok(RopeStyle::Norm),
        other => Err(MongrelKVError::Validation(format!(
            "unsupported rope_style '{other}' (expected gemma4_proportional, neox, or norm)"
        ))),
    }
}

/// Decode a lowercase/uppercase hex string into raw bytes (e.g. for CLI HMAC keys).
pub fn decode_hex_bytes(
    hex: &str,
    label: &str,
) -> Result<Vec<u8>, MongrelKVError> {
    let trimmed = hex.trim();
    if trimmed.is_empty() || !trimmed.len().is_multiple_of(2) {
        return Err(MongrelKVError::Security(format!("{label} must be a non-empty even-length hex string")));
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    for pair in bytes.as_chunks::<2>().0 {
        let hi =
            hex_nibble(pair[0]).ok_or_else(|| MongrelKVError::Security(format!("{label} contains non-hex char")))?;
        let lo =
            hex_nibble(pair[1]).ok_or_else(|| MongrelKVError::Security(format!("{label} contains non-hex char")))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn eq_hex_ascii_ci(
    a: &str,
    b: &str,
) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    mongrelkv::constant_time_eq(a.as_bytes(), b.as_bytes())
}

#[cfg(unix)]
fn validate_confined_relative_components<'a>(
    rel_str: &'a str,
    label: &str,
) -> Result<Vec<&'a str>, MongrelKVError> {
    if rel_str.is_empty()
        || rel_str.contains('\0')
        || rel_str.contains('\\')
        || rel_str.starts_with('~')
        || rel_str.starts_with('/')
        || rel_str.ends_with('/')
    {
        return Err(MongrelKVError::Security(format!("invalid confined relative path '{label}'")));
    }
    let mut parts = Vec::new();
    for seg in rel_str.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(MongrelKVError::Security(format!("disallowed path segment '{seg}' in '{label}'")));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(MongrelKVError::Security(format!("confined path '{label}' has no filename")));
    }
    Ok(parts)
}

#[cfg(unix)]
fn read_open_regular_file_bounded(
    file: fs::File,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, MongrelKVError> {
    let meta = file.metadata().map_err(|err| MongrelKVError::Security(format!("I/O error on '{label}': {err}")))?;
    if !meta.file_type().is_file() {
        return Err(MongrelKVError::Security(format!("'{label}' is not a regular file")));
    }
    if meta.len() > max_bytes as u64 {
        return Err(MongrelKVError::Security(format!(
            "file '{label}' size {} exceeds max_bytes={max_bytes}",
            meta.len()
        )));
    }
    let limit = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::with_capacity(meta.len().min(max_bytes as u64) as usize);
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|err| MongrelKVError::Security(format!("I/O error reading '{label}': {err}")))?;
    if buf.len() > max_bytes {
        return Err(MongrelKVError::Security(format!("file '{label}' exceeded max_bytes={max_bytes} while reading")));
    }
    Ok(buf)
}

#[cfg(unix)]
fn open_confined_parent_dirfd(
    root: &Path,
    parts: &[&str],
) -> Result<Option<(std::os::unix::io::OwnedFd, String)>, MongrelKVError> {
    use std::{
        ffi::CString,
        os::unix::{
            ffi::OsStrExt,
            io::{AsRawFd, FromRawFd, OwnedFd},
        },
    };

    if parts.is_empty() {
        return Ok(None);
    }
    let c_root = CString::new(root.as_os_str().as_bytes())
        .map_err(|_| MongrelKVError::Security("allowed_dir contains NUL byte".to_string()))?;
    let dir_flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC;
    let root_fd = unsafe { libc::open(c_root.as_ptr(), dir_flags) };
    if root_fd < 0 {
        return Ok(None);
    }
    let mut cur_fd = unsafe { OwnedFd::from_raw_fd(root_fd) };
    for &part in &parts[..parts.len() - 1] {
        let c_part = CString::new(part.as_bytes())
            .map_err(|_| MongrelKVError::Security("path component contains NUL byte".to_string()))?;
        let next_fd = unsafe { libc::openat(cur_fd.as_raw_fd(), c_part.as_ptr(), dir_flags | libc::O_NOFOLLOW) };
        if next_fd < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ENOENT) {
                return Ok(None);
            }
            return Err(MongrelKVError::Security(format!("confined traversal failed at component '{part}': {err}")));
        }
        cur_fd = unsafe { OwnedFd::from_raw_fd(next_fd) };
    }
    Ok(Some((cur_fd, parts[parts.len() - 1].to_string())))
}

#[cfg(unix)]
fn open_leaf_in_dirfd(
    parent_fd: &std::os::unix::io::OwnedFd,
    leaf: &str,
) -> Result<Option<fs::File>, MongrelKVError> {
    use std::{
        ffi::CString,
        os::unix::io::{AsRawFd, FromRawFd},
    };

    let c_leaf = CString::new(leaf.as_bytes())
        .map_err(|_| MongrelKVError::Security("leaf filename contains NUL byte".to_string()))?;
    let leaf_flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let leaf_fd = unsafe { libc::openat(parent_fd.as_raw_fd(), c_leaf.as_ptr(), leaf_flags) };
    if leaf_fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        return Err(MongrelKVError::Security(format!("confined open failed at leaf '{leaf}': {err}")));
    }
    let file = unsafe { fs::File::from_raw_fd(leaf_fd) };
    let meta = file.metadata().map_err(|err| MongrelKVError::Security(format!("fstat failed on '{leaf}': {err}")))?;
    if !meta.file_type().is_file() {
        return Err(MongrelKVError::Security(format!("confined leaf '{leaf}' is not a regular file")));
    }
    Ok(Some(file))
}

#[cfg(unix)]
fn read_optional_sidecar_in_dirfd(
    parent_fd: &std::os::unix::io::OwnedFd,
    leaf: &str,
    suffix: &str,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, MongrelKVError> {
    let by_leaf = format!("{leaf}{suffix}");
    if let Some(file) = open_leaf_in_dirfd(parent_fd, &by_leaf)? {
        return Ok(Some(read_open_regular_file_bounded(file, max_bytes, &by_leaf)?));
    }
    if let Some(stem) = Path::new(leaf).file_stem().and_then(|s| s.to_str()) {
        let by_stem = format!("{stem}{suffix}");
        if by_stem != by_leaf
            && let Some(file) = open_leaf_in_dirfd(parent_fd, &by_stem)?
        {
            return Ok(Some(read_open_regular_file_bounded(file, max_bytes, &by_stem)?));
        }
    }
    Ok(None)
}

#[cfg(unix)]
fn read_bundle_in_root_pinned(
    root: &Path,
    parts: &[&str],
    max_page_bytes: usize,
) -> Result<Option<ConfinedPageBundle>, MongrelKVError> {
    let Some((parent_fd, leaf)) = open_confined_parent_dirfd(root, parts)? else {
        return Ok(None);
    };
    let Some(page_file) = open_leaf_in_dirfd(&parent_fd, &leaf)? else {
        return Ok(None);
    };
    let page_bytes = read_open_regular_file_bounded(page_file, max_page_bytes, &leaf)?;
    let manifest_json = read_optional_sidecar_in_dirfd(&parent_fd, &leaf, ".manifest.json", MAX_MANIFEST_BYTES)?;
    let raw_bytes = read_optional_sidecar_in_dirfd(&parent_fd, &leaf, ".raw", max_page_bytes)?;
    Ok(Some(ConfinedPageBundle {
        page_bytes,
        manifest_json,
        raw_bytes,
    }))
}

/// Read a MongrelKV page plus its optional `.manifest.json` and `.raw` sidecars
/// atomically relative to a single descriptor-pinned parent directory `dirfd`
/// (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` + `S_ISREG` + bounded read).
pub fn read_confined_page_bundle_pinned(
    page_path: &Path,
    allowed_dirs: &[PathBuf],
    max_page_bytes: usize,
) -> Result<ConfinedPageBundle, MongrelKVError> {
    if allowed_dirs.is_empty() {
        return Err(MongrelKVError::Disabled);
    }
    let path_str = page_path
        .to_str()
        .ok_or_else(|| MongrelKVError::Security("page_path is not valid UTF-8".to_string()))?;
    if path_str.is_empty() {
        return Err(MongrelKVError::Validation("page_path must not be empty".to_string()));
    }
    if path_str.contains('\0') || path_str.contains('\\') || path_str.starts_with('~') || path_str.ends_with('/') {
        return Err(MongrelKVError::Security(format!("invalid confined path '{path_str}'")));
    }

    #[cfg(unix)]
    {
        if page_path.is_absolute() {
            for allowed in allowed_dirs {
                let mut candidates = vec![allowed.clone()];
                if let Ok(canon) = fs::canonicalize(allowed)
                    && canon != *allowed
                {
                    candidates.push(canon);
                }
                for root in &candidates {
                    if let Ok(rel) = page_path.strip_prefix(root) {
                        let rel_s = rel
                            .to_str()
                            .ok_or_else(|| MongrelKVError::Security("relative path is not valid UTF-8".to_string()))?;
                        let parts = validate_confined_relative_components(rel_s, path_str)?;
                        if let Some(bundle) = read_bundle_in_root_pinned(allowed, &parts, max_page_bytes)? {
                            return Ok(bundle);
                        }
                    }
                }
            }
            return Err(MongrelKVError::Security(format!(
                "path '{path_str}' escapes or is not found inside allowed_dirs"
            )));
        }

        let parts = validate_confined_relative_components(path_str, path_str)?;
        for allowed in allowed_dirs {
            if let Some(bundle) = read_bundle_in_root_pinned(allowed, &parts, max_page_bytes)? {
                return Ok(bundle);
            }
        }
        Err(MongrelKVError::Security(format!("path '{path_str}' not found inside allowed_dirs")))
    }
    #[cfg(not(unix))]
    {
        mongrelkv::read_confined_page_bundle(page_path, allowed_dirs, max_page_bytes).map_err(Into::into)
    }
}

/// Lightweight wire framing summary parsed without decoding layer payloads or
/// running CPU FP32 recurrent dequantization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageMetadataSummary {
    pub format: PageFormat,
    pub version: u16,
    pub scope_id: Option<u8>,
    pub n_tokens: u32,
    pub n_layers: usize,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub wire_bytes: usize,
    pub estimated_expanded_bytes: usize,
}

/// Parse and bounds-check page framing, header fields, and aggregate expanded
/// memory limits WITHOUT copying layer payloads or running CPU FP32 recurrent
/// state dequantization.
pub fn parse_page_metadata(
    blob: &[u8],
    strict_bolt_geometry: bool,
) -> Result<PageMetadataSummary, MongrelKVError> {
    let format = PageFormat::detect(blob)?;
    match format {
        PageFormat::Mkkv => {
            if blob.len() < mongrelkv::MKKV_HEADER_BYTES || blob.len() > MAX_MKKV_BLOB_BYTES {
                return Err(MongrelKVError::Validation(format!(
                    "MKKV blob length {} outside [{}..={MAX_MKKV_BLOB_BYTES}]",
                    blob.len(),
                    mongrelkv::MKKV_HEADER_BYTES
                )));
            }
            let version = u16::from_le_bytes([blob[4], blob[5]]);
            let scope_id = blob[6];
            let quant_byte = blob[7];
            let group_size = u16::from_le_bytes([blob[8], blob[9]]);
            let n_kv_heads = u16::from_le_bytes([blob[10], blob[11]]);
            let n_tokens = u32::from_le_bytes([blob[12], blob[13], blob[14], blob[15]]);
            let n_layers = usize::from(u16::from_le_bytes([blob[16], blob[17]]));
            let flags = u16::from_le_bytes([blob[18], blob[19]]);
            if flags != 0 {
                return Err(MongrelKVError::Validation(format!("unsupported non-zero MKKV flags 0x{flags:04x}")));
            }
            if n_tokens == 0 || n_kv_heads == 0 || n_layers == 0 {
                return Err(MongrelKVError::Validation(
                    "MKKV n_tokens, n_kv_heads, and n_layers must be >= 1".to_string(),
                ));
            }
            let is_scope8 = scope_id == MKKV_SCOPE_ID_GENERIC_GLOBAL;
            let expected_scope = if is_scope8 {
                if strict_bolt_geometry {
                    return Err(MongrelKVError::Validation(
                        "MKKV scope_id 8 ('generic_global') is incompatible with strict Bolt geometry".to_string(),
                    ));
                }
                if n_layers > MKKV_GENERIC_GLOBAL_MAX_LAYERS {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV generic_global n_layers ({n_layers}) exceeds {MKKV_GENERIC_GLOBAL_MAX_LAYERS}"
                    )));
                }
                None
            } else {
                let scope = MongrelKvScope::from_wire_id(scope_id)?;
                let expected_ids = scope.layer_ids();
                if n_layers != expected_ids.len() {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV scope {} expects {} layers, got {n_layers}",
                        scope.as_str(),
                        expected_ids.len()
                    )));
                }
                if strict_bolt_geometry && n_kv_heads != BOLT_KV_HEADS {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV n_kv_heads ({n_kv_heads}) != Bolt E4B ({BOLT_KV_HEADS})"
                    )));
                }
                Some((scope, expected_ids))
            };
            let is_mixed_v2 = match version {
                1 => false,
                2 => {
                    if quant_byte != mongrelkv::MKKV_QUANT_MIXED_V2 || group_size != 0 {
                        return Err(MongrelKVError::Validation(
                            "MKKV v2 header quant_id/group_size invalid".to_string(),
                        ));
                    }
                    true
                },
                other => {
                    return Err(MongrelKVError::Validation(format!("unsupported MKKV version {other}")));
                },
            };
            let page_quant = if is_mixed_v2 {
                KvQuantKind::Bf16
            } else {
                let q = KvQuantKind::from_v1_u8(quant_byte)
                    .ok_or_else(|| MongrelKVError::Validation(format!("unknown MKKV v1 quant_id {quant_byte}")))?;
                if group_size != q.group_size() {
                    return Err(MongrelKVError::Validation("MKKV v1 group_size mismatch".to_string()));
                }
                q
            };
            let mut pos = mongrelkv::MKKV_HEADER_BYTES;
            let mut prev_lid: Option<u16> = None;
            let mut expanded_fp32_bytes = 0usize;
            let mut first_head_dim = 0u32;
            for idx in 0..n_layers {
                let (lid, head_dim, is_global, lq, k_len, v_len, ks_len, vs_len) = if !is_mixed_v2 {
                    let end = pos
                        .checked_add(mongrelkv::MKKV_V1_LAYER_DESC_BYTES)
                        .ok_or_else(|| MongrelKVError::Validation("MKKV offset overflow".to_string()))?;
                    let d = blob
                        .get(pos..end)
                        .ok_or_else(|| MongrelKVError::Validation("MKKV truncated v1 descriptor".to_string()))?;
                    pos = end;
                    if d[5] != 0 || d[4] > 1 {
                        return Err(MongrelKVError::Validation("MKKV v1 descriptor invalid flags".to_string()));
                    }
                    (
                        u16::from_le_bytes([d[0], d[1]]),
                        u16::from_le_bytes([d[2], d[3]]),
                        d[4] == 1,
                        page_quant,
                        u32::from_le_bytes([d[6], d[7], d[8], d[9]]) as usize,
                        u32::from_le_bytes([d[10], d[11], d[12], d[13]]) as usize,
                        u32::from_le_bytes([d[14], d[15], d[16], d[17]]) as usize,
                        u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize,
                    )
                } else {
                    let end = pos
                        .checked_add(mongrelkv::MKKV_V2_LAYER_DESC_BYTES)
                        .ok_or_else(|| MongrelKVError::Validation("MKKV offset overflow".to_string()))?;
                    let d = blob
                        .get(pos..end)
                        .ok_or_else(|| MongrelKVError::Validation("MKKV truncated v2 descriptor".to_string()))?;
                    pos = end;
                    let lid = u16::from_le_bytes([d[0], d[1]]);
                    let hd = u16::from_le_bytes([d[2], d[3]]);
                    let lq = KvQuantKind::from_v2_u8(d[4]).ok_or_else(|| {
                        MongrelKVError::Validation(format!("MKKV v2 invalid layer_quant_id {}", d[4]))
                    })?;
                    if usize::from(d[5]) != usize::from(lq.group_size()) || d[6] != 0 || d[7] != 0 {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV v2 layer {lid} invalid group_size or reserved bytes"
                        )));
                    }
                    let is_global = is_scope8 || MongrelKvScope::is_global_layer(lid);
                    (
                        lid,
                        hd,
                        is_global,
                        lq,
                        u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize,
                        u32::from_le_bytes([d[12], d[13], d[14], d[15]]) as usize,
                        u32::from_le_bytes([d[16], d[17], d[18], d[19]]) as usize,
                        u32::from_le_bytes([d[20], d[21], d[22], d[23]]) as usize,
                    )
                };
                if head_dim == 0 {
                    return Err(MongrelKVError::Validation(format!("MKKV layer {lid} head_dim must be >= 1")));
                }
                if idx == 0 {
                    first_head_dim = u32::from(head_dim);
                }
                if is_scope8 {
                    if !is_global {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV generic_global layer {lid} requires is_global=1"
                        )));
                    }
                    if let Some(prev) = prev_lid
                        && lid <= prev
                    {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV generic_global layer {lid} must be strictly ascending after {prev}"
                        )));
                    }
                    prev_lid = Some(lid);
                } else if let Some((_, exp_ids)) = &expected_scope {
                    let exp_id = exp_ids[idx];
                    if lid != exp_id {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV layer[{idx}] id ({lid}) != expected {exp_id}"
                        )));
                    }
                    let exp_global = MongrelKvScope::is_global_layer(exp_id);
                    if !is_mixed_v2 && is_global != exp_global {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV v1 layer {lid} is_global ({is_global}) != expected {exp_global}"
                        )));
                    }
                    if strict_bolt_geometry {
                        let exp_hd = if exp_global {
                            BOLT_GLOBAL_HEAD_DIM
                        } else {
                            BOLT_LOCAL_HEAD_DIM
                        };
                        if head_dim != exp_hd {
                            return Err(MongrelKVError::Validation(format!(
                                "MKKV layer {lid} head_dim ({head_dim}) != expected {exp_hd}"
                            )));
                        }
                    }
                }
                let (exp_dlen, exp_slen) = mongrelkv::mkkv::expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim)?;
                if k_len != exp_dlen || v_len != exp_dlen || ks_len != exp_slen || vs_len != exp_slen {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV layer {lid} payload/scale byte length mismatch"
                    )));
                }
                let n_el = (n_tokens as usize)
                    .checked_mul(usize::from(n_kv_heads))
                    .and_then(|v| v.checked_mul(usize::from(head_dim)))
                    .ok_or_else(|| MongrelKVError::Validation("MKKV element count overflow".to_string()))?;
                let layer_fp32 = n_el
                    .checked_mul(8)
                    .ok_or_else(|| MongrelKVError::Validation("MKKV FP32 size overflow".to_string()))?;
                expanded_fp32_bytes = expanded_fp32_bytes
                    .checked_add(layer_fp32)
                    .ok_or_else(|| MongrelKVError::Validation("MKKV expanded FP32 overflow".to_string()))?;
                if expanded_fp32_bytes > MAX_MKKV_BLOB_BYTES {
                    return Err(MongrelKVError::Validation(
                        "MKKV expanded FP32 size exceeds 256 MiB ceiling".to_string(),
                    ));
                }
                let payload_span = k_len
                    .checked_add(v_len)
                    .and_then(|v| v.checked_add(ks_len))
                    .and_then(|v| v.checked_add(vs_len))
                    .ok_or_else(|| MongrelKVError::Validation("MKKV payload span overflow".to_string()))?;
                pos = pos
                    .checked_add(payload_span)
                    .ok_or_else(|| MongrelKVError::Validation("MKKV cursor overflow".to_string()))?;
                if pos > blob.len() {
                    return Err(MongrelKVError::Validation("MKKV truncated payload".to_string()));
                }
            }
            if pos != blob.len() {
                return Err(MongrelKVError::Validation(format!(
                    "MKKV trailing bytes after payload: {}",
                    blob.len() - pos
                )));
            }
            Ok(PageMetadataSummary {
                format,
                version,
                scope_id: Some(scope_id),
                n_tokens,
                n_layers,
                n_kv_heads: u32::from(n_kv_heads),
                head_dim: first_head_dim,
                wire_bytes: blob.len(),
                estimated_expanded_bytes: expanded_fp32_bytes,
            })
        },
        PageFormat::Mhsp => {
            let env = HybridEnvelope::decode(blob)?;
            env.validate()?;
            let declared_total = env.declared_total_bytes()?;
            if declared_total != blob.len() {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP declared total bytes ({declared_total}) != blob length ({})",
                    blob.len()
                )));
            }
            let expected_hdr = HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES;
            if env.header_bytes as usize != expected_hdr {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP header_bytes ({}) != expected {expected_hdr}",
                    env.header_bytes
                )));
            }
            let h = blob
                .get(HYBRID_ENVELOPE_BYTES..expected_hdr)
                .ok_or_else(|| MongrelKVError::Validation("MHSP truncated family header".to_string()))?;
            let r_u32 = |idx: usize| -> u32 {
                let off = idx * 4;
                u32::from_le_bytes([h[off], h[off + 1], h[off + 2], h[off + 3]])
            };
            let hidden = r_u32(0);
            let n_layers = r_u32(1);
            let n_qsa = r_u32(2);
            let n_gdn = r_u32(3);
            let n_kv_heads = r_u32(4);
            let head_dim = r_u32(5);
            let gdn_nk = r_u32(10);
            let gdn_nv = r_u32(11);
            let gdn_dk = r_u32(12);
            let gdn_dv = r_u32(13);
            let gdn_dconv = r_u32(14);
            let vocab = r_u32(17);
            let kv_type = Qwen4KvType::from_u8(h[72])?;
            let has_mtp = h[73];
            let enable_thinking = h[74];
            let reserved = h[75];
            if enable_thinking != 0 || reserved != 0 || has_mtp > 1 {
                return Err(MongrelKVError::Validation("MHSP header flags/reserved invalid".to_string()));
            }
            if hidden == 0 || head_dim == 0 || n_kv_heads == 0 || vocab == 0 || gdn_dconv == 0 {
                return Err(MongrelKVError::Validation("MHSP header geometry fields must be >= 1".to_string()));
            }
            if n_qsa.checked_add(n_gdn) != Some(n_layers) {
                return Err(MongrelKVError::Validation("MHSP n_qsa + n_gdn != n_layers".to_string()));
            }
            let total_rows = (n_layers as usize)
                .checked_add(usize::from(has_mtp))
                .ok_or_else(|| MongrelKVError::Validation("MHSP row count overflow".to_string()))?;
            let table_bytes = total_rows
                .checked_mul(MHSP_LAYER_ROW_BYTES)
                .ok_or_else(|| MongrelKVError::Validation("MHSP layer table size overflow".to_string()))?;
            if (env.payload_bytes as usize) < table_bytes {
                return Err(MongrelKVError::Validation("MHSP payload truncated before layer table".to_string()));
            }
            let gdn_c = u64::from(gdn_nk)
                .checked_mul(u64::from(gdn_dk))
                .and_then(|v| v.checked_mul(2))
                .and_then(|v| v.checked_add(u64::from(gdn_nv).checked_mul(u64::from(gdn_dv))?))
                .ok_or_else(|| MongrelKVError::Validation("MHSP gdn_c overflow".to_string()))?;
            let gdn_conv_bytes = u64::from(gdn_dconv - 1)
                .checked_mul(gdn_c)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| MongrelKVError::Validation("MHSP GDN conv byte overflow".to_string()))?;
            let gdn_state_bytes = u64::from(gdn_nv)
                .checked_mul(u64::from(gdn_dv))
                .and_then(|v| v.checked_mul(u64::from(gdn_dk)))
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| MongrelKVError::Validation("MHSP GDN state byte overflow".to_string()))?;
            let qsa_kv_wire = (env.n_pos as u64)
                .checked_mul(u64::from(n_kv_heads))
                .and_then(|v| v.checked_mul(kv_type.head_bytes(head_dim).ok()? as u64))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| MongrelKVError::Validation("MHSP QSA KV byte overflow".to_string()))?;
            let expanded = u64::from(n_gdn)
                .checked_mul(gdn_conv_bytes.saturating_add(gdn_state_bytes))
                .and_then(|g| g.checked_add(u64::from(n_qsa).checked_mul(qsa_kv_wire)?))
                .ok_or_else(|| MongrelKVError::Validation("MHSP expanded byte overflow".to_string()))?;
            if expanded > MAX_HYBRID_PAGE_BYTES as u64 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP expanded size {expanded} exceeds {MAX_HYBRID_PAGE_BYTES}"
                )));
            }
            Ok(PageMetadataSummary {
                format,
                version: env.version,
                scope_id: None,
                n_tokens: env.n_pos,
                n_layers: n_layers as usize,
                n_kv_heads,
                head_dim,
                wire_bytes: blob.len(),
                estimated_expanded_bytes: (expanded as usize).max(blob.len()),
            })
        },
        PageFormat::Chsp => {
            let env = HybridEnvelope::decode(blob)?;
            env.validate()?;
            let declared_total = env.declared_total_bytes()?;
            if declared_total != blob.len() {
                return Err(MongrelKVError::Validation(format!(
                    "CHSP declared total bytes ({declared_total}) != blob length ({})",
                    blob.len()
                )));
            }
            let min_hdr = HYBRID_ENVELOPE_BYTES + CHSP_FIXED_HEADER_BYTES;
            if (env.header_bytes as usize) < min_hdr {
                return Err(MongrelKVError::Validation(format!(
                    "CHSP header_bytes ({}) < minimum {min_hdr}",
                    env.header_bytes
                )));
            }
            let h = blob
                .get(HYBRID_ENVELOPE_BYTES..min_hdr)
                .ok_or_else(|| MongrelKVError::Validation("CHSP truncated family header".to_string()))?;
            let r_u32 = |idx: usize| -> u32 {
                let off = idx * 4;
                u32::from_le_bytes([h[off], h[off + 1], h[off + 2], h[off + 3]])
            };
            let n_mamba = r_u32(1);
            let n_attn = r_u32(2);
            let n_kv_heads = r_u32(4);
            let head_dim = r_u32(5);
            let _kv_type = CascadeKvType::from_u8(h[52])?;
            let total_layers = n_mamba
                .checked_add(n_attn)
                .ok_or_else(|| MongrelKVError::Validation("CHSP layer count overflow".to_string()))?;
            Ok(PageMetadataSummary {
                format,
                version: env.version,
                scope_id: None,
                n_tokens: env.n_pos,
                n_layers: total_layers as usize,
                n_kv_heads,
                head_dim,
                wire_bytes: blob.len(),
                estimated_expanded_bytes: blob.len(),
            })
        },
    }
}

/// Accurate resident host-memory footprint of a decoded [`VerifiedMongrelKVPage`],
/// accounting for wire KV buffers AND expanded FP32 recurrent arrays (`MHSP`
/// `conv_state`, `state`, `indexer`, `ple_conv`, `last_h_nextn`, `tok_hist`).
pub fn estimate_verified_page_memory_bytes(verified: &VerifiedMongrelKVPage) -> usize {
    let mut total = std::mem::size_of::<VerifiedMongrelKVPage>()
        .saturating_add(verified.page_sha256.len())
        .saturating_add(verified.isolation_salt.len());
    match &verified.payload {
        VerifiedMongrelKVPayload::Mkkv(page) | VerifiedMongrelKVPayload::MkkvGenericGlobal(page) => {
            total = total.saturating_add(std::mem::size_of::<MkkvPage>());
            for layer in &page.layers {
                total = total
                    .saturating_add(std::mem::size_of::<MkkvLayer>())
                    .saturating_add(layer.k_data.len())
                    .saturating_add(layer.v_data.len())
                    .saturating_add(layer.k_scales_f16.len())
                    .saturating_add(layer.v_scales_f16.len());
            }
        },
        VerifiedMongrelKVPayload::Mhsp(page) => {
            total = total
                .saturating_add(std::mem::size_of::<Qwen4StatePage>())
                .saturating_add(page.tok_hist.len().saturating_mul(std::mem::size_of::<i32>()))
                .saturating_add(page.ple_conv.len().saturating_mul(std::mem::size_of::<f32>()))
                .saturating_add(page.last_h_nextn.len().saturating_mul(std::mem::size_of::<f32>()));
            for layer in &page.layers {
                total = total.saturating_add(std::mem::size_of_val(layer));
                if let Some(ref k) = layer.k_bytes {
                    total = total.saturating_add(k.len());
                }
                if let Some(ref v) = layer.v_bytes {
                    total = total.saturating_add(v.len());
                }
                if let Some(ref gdn) = layer.gdn {
                    if let Some(ref conv) = gdn.conv_state {
                        total = total.saturating_add(conv.len().saturating_mul(std::mem::size_of::<f32>()));
                    }
                    if let Some(ref state) = gdn.state {
                        total = total.saturating_add(state.len().saturating_mul(std::mem::size_of::<f32>()));
                    }
                }
                if let Some(ref idx) = layer.indexer {
                    total = total
                        .saturating_add(idx.ring.len().saturating_mul(std::mem::size_of::<f32>()))
                        .saturating_add(idx.pooled_keys.len().saturating_mul(std::mem::size_of::<f32>()));
                }
            }
        },
    }
    total
}

fn build_effective_policy(
    base: &PageSecurityPolicy,
    request: &MongrelKVRequest,
) -> Result<PageSecurityPolicy, MongrelKVError> {
    let mut policy = base.clone();
    if let Some(req_crc) = request.expected_crc32 {
        if let Some(cfg_crc) = policy.expected_crc32
            && cfg_crc != req_crc
        {
            return Err(MongrelKVError::Security(format!(
                "request expected_crc32 (0x{req_crc:08x}) conflicts with server policy (0x{cfg_crc:08x})"
            )));
        }
        policy.expected_crc32 = Some(req_crc);
    }
    if let Some(ref req_sha) = request.expected_sha256 {
        if let Some(ref cfg_sha) = policy.expected_sha256
            && !eq_hex_ascii_ci(cfg_sha, req_sha)
        {
            return Err(MongrelKVError::Security("request expected_sha256 conflicts with server policy".to_string()));
        }
        policy.expected_sha256 = Some(req_sha.clone());
    }
    Ok(policy)
}

/// Phase 0: Single-`dirfd` confined bundle read (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`),
/// sidecar verification, cryptographic provenance checks, and strict binary decoding.
///
/// Performs **zero** mutations to any engine state and returns an immutable
/// [`VerifiedMongrelKVPage`] suitable for both HTTP 400 pre-flight validation
/// and TOCTOU-free hydration.
pub fn load_and_verify_page(
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    if !config.is_enabled() {
        return Err(MongrelKVError::Disabled);
    }
    if request.page_path.as_os_str().is_empty() {
        return Err(MongrelKVError::Validation("page_path must not be empty".to_string()));
    }
    if request.page_path.to_string_lossy().contains('\0') {
        return Err(MongrelKVError::Security("page_path contains embedded NUL byte".to_string()));
    }

    let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
    let bundle = read_confined_page_bundle_pinned(&request.page_path, &config.allowed_page_dirs, max_blob)?;
    let manifest: Option<MemoryPageManifest> = match bundle.manifest_json {
        Some(bytes) => Some(parse_manifest_json(&bytes)?),
        None => None,
    };

    let effective_policy = build_effective_policy(&config.security_policy, request)?;
    verify_loaded_bytes(
        &bundle.page_bytes,
        manifest,
        bundle.raw_bytes.as_deref(),
        request,
        config,
        &effective_policy,
    )
}

/// Verify an already-loaded byte buffer using the server's security policy merged
/// with any per-request CRC32/SHA-256 integrity expectations.
pub fn verify_page_bytes(
    blob: &[u8],
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    let effective_policy = build_effective_policy(&config.security_policy, request)?;
    verify_loaded_bytes(blob, manifest, raw_sidecar, request, config, &effective_policy)
}

/// Decode, verify, and precompute `(VerifiedMongrelKVPage, crc32)` once for
/// in-memory `page_handle` cache insertion (single decode + single SHA-256 +
/// single CRC32).
pub fn verify_page_bytes_for_cache(
    blob: &[u8],
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<(VerifiedMongrelKVPage, u32), MongrelKVError> {
    let effective_policy = build_effective_policy(&config.security_policy, request)?;
    let crc32 = crc32_ieee(blob);
    let verified =
        verify_loaded_bytes_inner(blob, Some(crc32), None, None, None, request, config, &effective_policy)?;
    Ok((verified, crc32))
}

/// Verify an already-cached, pre-decoded [`VerifiedMongrelKVPage`] against a
/// per-request [`MongrelKVRequest`] and server [`MongrelKVConfig`] in O(1) time
/// (zero wire copy, zero re-decode, zero full-blob SHA-256/CRC32 re-hashing).
pub fn verify_cached_page(
    cached: &Arc<VerifiedMongrelKVPage>,
    cached_crc32: u32,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<Arc<VerifiedMongrelKVPage>, MongrelKVError> {
    verify_cached_page_inner(cached, cached_crc32, false, request, config)
}

fn verify_cached_page_inner(
    cached: &Arc<VerifiedMongrelKVPage>,
    cached_crc32: u32,
    raw_sidecar_verified: bool,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
) -> Result<Arc<VerifiedMongrelKVPage>, MongrelKVError> {
    let effective_policy = build_effective_policy(&config.security_policy, request)?;
    if let Some(exp_crc) = effective_policy.expected_crc32
        && cached_crc32 != exp_crc
    {
        return Err(MongrelKVError::Security(format!(
            "page CRC32 mismatch: actual 0x{cached_crc32:08x} != expected 0x{exp_crc:08x}"
        )));
    }
    if let Some(ref exp_sha) = effective_policy.expected_sha256
        && !eq_hex_ascii_ci(&cached.page_sha256, exp_sha)
    {
        return Err(MongrelKVError::Security("page SHA-256 digest mismatch".to_string()));
    }

    let mut policy_for_remaining = effective_policy.clone();
    policy_for_remaining.expected_crc32 = None;
    policy_for_remaining.expected_sha256 = None;
    let mut manifest_for_remaining = cached.manifest.clone();

    if let Some(ref m) = cached.manifest {
        let declares_raw_binding = !m.content_hash.is_empty() || !m.checksum.is_empty();
        if declares_raw_binding && !raw_sidecar_verified {
            return Err(MongrelKVError::Security(
                "cached manifest declares content_hash/checksum without retained .raw sidecar".to_string(),
            ));
        }
        if raw_sidecar_verified {
            if let Some(ref key) = effective_policy.manifest_hmac_key {
                m.verify_hmac(key)?;
            }
            let require_binding = effective_policy.require_checksum || effective_policy.manifest_hmac_key.is_some();
            if require_binding {
                if m.checksum.is_empty() || m.content_hash.is_empty() {
                    return Err(MongrelKVError::Security(
                        "authenticated / checksum-required manifest must bind non-empty content_hash and checksum to the page"
                            .to_string(),
                    ));
                }
                mongrelkv::security::parse_hex_32(&m.content_hash, "manifest.content_hash")?;
                mongrelkv::security::parse_hex_32(&m.checksum, "manifest.checksum")?;
            }
            policy_for_remaining.manifest_hmac_key = None;
            policy_for_remaining.require_checksum = false;
            if let Some(ref mut cloned_m) = manifest_for_remaining {
                cloned_m.content_hash.clear();
                cloned_m.checksum.clear();
            }
        }
    }

    if cached.manifest.is_some() && policy_for_remaining.current_unix_ts.is_none() {
        let now_u64 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|err| MongrelKVError::Security(format!("system clock precedes UNIX_EPOCH: {err}")))?
            .as_secs();
        let now_i64 = i64::try_from(now_u64)
            .map_err(|_| MongrelKVError::Security("system clock timestamp overflows i64".to_string()))?;
        policy_for_remaining.current_unix_ts = Some(now_i64);
    }

    let manifest_origin = cached.manifest.as_ref().and_then(|m| m.captured_token_origin);
    if let (Some(req_origin), Some(man_origin)) = (request.captured_token_origin, manifest_origin)
        && req_origin != man_origin
    {
        return Err(MongrelKVError::Security(format!(
            "request captured_token_origin ({req_origin}) disagrees with manifest captured_token_origin ({man_origin})"
        )));
    }
    let captured_token_origin = request.captured_token_origin.or(manifest_origin).unwrap_or(0);
    let effective_sys_prompt = request
        .system_prompt_sha256
        .as_deref()
        .or_else(|| cached.manifest.as_ref().and_then(|m| m.system_prompt_sha256.as_deref()))
        .or(effective_policy.expected_system_prompt_sha256.as_deref());
    let effective_base_fp = request
        .base_fingerprint
        .as_deref()
        .or_else(|| cached.manifest.as_ref().and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref()))
        .or(effective_policy.expected_base_fingerprint.as_deref());

    let rope_base = request.rope_base.or(config.default_rope_base);
    let rope_dim = request.rope_dim.or(config.default_rope_dim);
    let rope_style = request.rope_style.unwrap_or(config.default_rope_style);

    match &cached.payload {
        VerifiedMongrelKVPayload::Mkkv(page) | VerifiedMongrelKVPayload::MkkvGenericGlobal(page) => {
            let is_generic_global = matches!(cached.payload, VerifiedMongrelKVPayload::MkkvGenericGlobal(_));
            if config.strict_bolt_geometry {
                if is_generic_global {
                    return Err(MongrelKVError::Validation(
                        "MKKV scope_id 8 ('generic_global') is incompatible with strict Bolt geometry".to_string(),
                    ));
                }
                if page.n_kv_heads != BOLT_KV_HEADS {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV n_kv_heads ({}) does not match Bolt E4B ({BOLT_KV_HEADS})",
                        page.n_kv_heads
                    )));
                }
                for layer in &page.layers {
                    let exp_hd = if layer.is_global {
                        BOLT_GLOBAL_HEAD_DIM
                    } else {
                        BOLT_LOCAL_HEAD_DIM
                    };
                    if layer.head_dim != exp_hd {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV layer {} head_dim ({}) does not match Bolt E4B ({exp_hd})",
                            layer.layer_id, layer.head_dim
                        )));
                    }
                }
            }
            verify_page_security(
                &[],
                &policy_for_remaining,
                manifest_for_remaining.as_ref(),
                None,
                if is_generic_global {
                    None
                } else {
                    Some(page.as_ref())
                },
                None,
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if is_generic_global {
                verify_generic_global_manifest(page.as_ref(), cached.manifest.as_ref())?;
            }
            let origin_tag;
            let page_refs: Vec<&str> = if captured_token_origin != 0 {
                origin_tag = format!("origin:{captured_token_origin}");
                vec![cached.page_sha256.as_str(), origin_tag.as_str()]
            } else {
                vec![cached.page_sha256.as_str()]
            };
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                request.tenant_id.as_deref().unwrap_or(""),
                &page_refs,
                effective_sys_prompt,
                effective_base_fp,
                request.pos_offset,
            )?;
            if cached.pos_offset == request.pos_offset
                && cached.captured_token_origin == captured_token_origin
                && cached.rope_base == rope_base
                && cached.rope_dim == rope_dim
                && cached.rope_style == rope_style
                && cached.swa_unpopulated_policy == config.swa_unpopulated_policy
                && cached.isolation_salt == isolation_salt
            {
                return Ok(Arc::clone(cached));
            }
            Ok(Arc::new(VerifiedMongrelKVPage {
                format: cached.format,
                page_sha256: cached.page_sha256.clone(),
                isolation_salt,
                pos_offset: request.pos_offset,
                captured_token_origin,
                n_tokens: cached.n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_unpopulated_policy: config.swa_unpopulated_policy,
                manifest: cached.manifest.clone(),
                payload: cached.payload.clone(),
            }))
        },
        VerifiedMongrelKVPayload::Mhsp(page) => {
            verify_page_security(
                &[],
                &policy_for_remaining,
                manifest_for_remaining.as_ref(),
                None,
                None,
                Some(&page.envelope),
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if request.pos_offset != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP recurrent state requires pos_offset == 0, got {}",
                    request.pos_offset
                )));
            }
            if captured_token_origin != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP recurrent state requires captured_token_origin == 0, got {captured_token_origin}"
                )));
            }
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                request.tenant_id.as_deref().unwrap_or(""),
                &[cached.page_sha256.as_str()],
                effective_sys_prompt,
                effective_base_fp,
                0,
            )?;
            if cached.pos_offset == 0
                && cached.captured_token_origin == 0
                && cached.rope_base == rope_base
                && cached.rope_dim == rope_dim
                && cached.rope_style == rope_style
                && cached.swa_unpopulated_policy == config.swa_unpopulated_policy
                && cached.isolation_salt == isolation_salt
            {
                return Ok(Arc::clone(cached));
            }
            Ok(Arc::new(VerifiedMongrelKVPage {
                format: cached.format,
                page_sha256: cached.page_sha256.clone(),
                isolation_salt,
                pos_offset: 0,
                captured_token_origin: 0,
                n_tokens: cached.n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_unpopulated_policy: config.swa_unpopulated_policy,
                manifest: cached.manifest.clone(),
                payload: cached.payload.clone(),
            }))
        },
    }
}

pub const DEFAULT_ADMISSION_CACHE_MAX_ENTRIES: usize = 16;
pub const DEFAULT_ADMISSION_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DigestCacheKey {
    page_sha256: String,
    page_crc32: u32,
    manifest_sha256: Option<String>,
    raw_sha256: Option<String>,
    strict_bolt_geometry: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ImmutablePathCacheKey {
    page_path: PathBuf,
    allowed_dirs: Vec<PathBuf>,
    strict_bolt_geometry: bool,
    generation: u64,
}

#[derive(Debug, Clone)]
struct CachedAdmissionEntry {
    verified: Arc<VerifiedMongrelKVPage>,
    crc32: u32,
    raw_sidecar_verified: bool,
    resident_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdmissionCacheStats {
    pub digest_hits: usize,
    pub digest_misses: usize,
    pub immutable_hits: usize,
    pub immutable_misses: usize,
    pub digest_entries: usize,
    pub immutable_entries: usize,
    pub digest_bytes: usize,
    pub immutable_bytes: usize,
}

#[derive(Debug)]
struct BoundedLruTable<K> {
    entries: HashMap<K, CachedAdmissionEntry>,
    order: VecDeque<K>,
    total_bytes: usize,
    max_entries: usize,
    max_total_bytes: usize,
}

impl<K: Eq + std::hash::Hash + Clone> BoundedLruTable<K> {
    fn new(
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_bytes: 0,
            max_entries: max_entries.max(1),
            max_total_bytes: max_total_bytes.max(1),
        }
    }

    fn get_and_touch(
        &mut self,
        key: &K,
    ) -> Option<CachedAdmissionEntry> {
        let entry = self.entries.get(key).cloned()?;
        if self.order.back() != Some(key) {
            self.order.retain(|k| k != key);
            self.order.push_back(key.clone());
        }
        Some(entry)
    }

    fn insert(
        &mut self,
        key: K,
        entry: CachedAdmissionEntry,
    ) {
        if entry.resident_bytes > self.max_total_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.resident_bytes);
            self.order.retain(|k| k != &key);
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(entry.resident_bytes) > self.max_total_bytes
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.resident_bytes);
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(entry.resident_bytes);
        self.entries.insert(key.clone(), entry);
        self.order.push_back(key);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}

#[derive(Debug)]
struct AdmissionCacheInner {
    digest_cache: BoundedLruTable<DigestCacheKey>,
    immutable_cache: BoundedLruTable<ImmutablePathCacheKey>,
    immutable_generation: u64,
    digest_hits: usize,
    digest_misses: usize,
    immutable_hits: usize,
    immutable_misses: usize,
}

/// Request-admission cache placed before session-lock acquisition.
///
/// - **Default (`config.immutable_page_cache == false`, TOCTOU-safe):** reads
///   page + sidecars via a single pinned `dirfd`, computes SHA-256/CRC32 digests,
///   and caches decoded [`VerifiedMongrelKVPage`] objects keyed by full bundle
///   digests so repeat hits skip binary decoding and MHSP recurrent FP32
///   dequantization while detecting any on-disk overwrite immediately.
/// - **Opt-in (`config.immutable_page_cache == true`):** caches by confined path
///   before hitting disk while still re-verifying ALL per-request security,
///   CRC32/SHA-256 pins, HMAC signatures, provenance, and `[valid_from_ts,
///   valid_to_ts]` temporal windows on every request.
#[derive(Debug)]
pub struct MongrelKVAdmissionCache {
    inner: Mutex<AdmissionCacheInner>,
}

impl Default for MongrelKVAdmissionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MongrelKVAdmissionCache {
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_ADMISSION_CACHE_MAX_ENTRIES, DEFAULT_ADMISSION_CACHE_MAX_BYTES)
    }

    pub fn with_limits(
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            inner: Mutex::new(AdmissionCacheInner {
                digest_cache: BoundedLruTable::new(max_entries, max_total_bytes),
                immutable_cache: BoundedLruTable::new(max_entries, max_total_bytes),
                immutable_generation: 0,
                digest_hits: 0,
                digest_misses: 0,
                immutable_hits: 0,
                immutable_misses: 0,
            }),
        }
    }

    /// Drop all entries from the opt-in immutable path cache so subsequent
    /// requests reload from disk.
    pub fn invalidate_immutable_cache(&self) {
        let mut guard = self.inner.lock();
        guard.immutable_generation = guard.immutable_generation.wrapping_add(1);
        guard.immutable_cache.clear();
    }

    pub fn stats(&self) -> AdmissionCacheStats {
        let guard = self.inner.lock();
        AdmissionCacheStats {
            digest_hits: guard.digest_hits,
            digest_misses: guard.digest_misses,
            immutable_hits: guard.immutable_hits,
            immutable_misses: guard.immutable_misses,
            digest_entries: guard.digest_cache.entries.len(),
            immutable_entries: guard.immutable_cache.entries.len(),
            digest_bytes: guard.digest_cache.total_bytes,
            immutable_bytes: guard.immutable_cache.total_bytes,
        }
    }

    pub fn load_and_verify_page_cached(
        &self,
        request: &MongrelKVRequest,
        config: &MongrelKVConfig,
    ) -> Result<Arc<VerifiedMongrelKVPage>, MongrelKVError> {
        if !config.is_enabled() {
            return Err(MongrelKVError::Disabled);
        }
        if request.page_path.as_os_str().is_empty() {
            return Err(MongrelKVError::Validation("page_path must not be empty".to_string()));
        }
        if request.page_path.to_string_lossy().contains('\0') {
            return Err(MongrelKVError::Security("page_path contains embedded NUL byte".to_string()));
        }

        let imm_gen = if config.immutable_page_cache {
            let mut guard = self.inner.lock();
            let imm_generation = guard.immutable_generation;
            let imm_key = ImmutablePathCacheKey {
                page_path: request.page_path.clone(),
                allowed_dirs: config.allowed_page_dirs.clone(),
                strict_bolt_geometry: config.strict_bolt_geometry,
                generation: imm_generation,
            };
            if let Some(hit) = guard.immutable_cache.get_and_touch(&imm_key) {
                guard.immutable_hits += 1;
                drop(guard);
                return verify_cached_page_inner(&hit.verified, hit.crc32, hit.raw_sidecar_verified, request, config);
            }
            guard.immutable_misses += 1;
            Some(imm_generation)
        } else {
            None
        };

        let max_blob = MAX_MKKV_BLOB_BYTES.max(MAX_HYBRID_PAGE_BYTES);
        let bundle = read_confined_page_bundle_pinned(&request.page_path, &config.allowed_page_dirs, max_blob)?;
        let page_crc32 = crc32_ieee(&bundle.page_bytes);
        let page_sha256 = sha256_hex(&bundle.page_bytes);
        let manifest_sha256 = bundle.manifest_json.as_deref().map(sha256_hex);
        let raw_sha256 = bundle.raw_bytes.as_deref().map(sha256_hex);

        let digest_key = DigestCacheKey {
            page_sha256: page_sha256.clone(),
            page_crc32,
            manifest_sha256,
            raw_sha256,
            strict_bolt_geometry: config.strict_bolt_geometry,
        };

        let digest_hit = {
            let mut guard = self.inner.lock();
            if let Some(hit) = guard.digest_cache.get_and_touch(&digest_key) {
                guard.digest_hits += 1;
                Some(hit)
            } else {
                guard.digest_misses += 1;
                None
            }
        };

        if let Some(hit) = digest_hit {
            let verified =
                verify_cached_page_inner(&hit.verified, hit.crc32, hit.raw_sidecar_verified, request, config)?;
            if let Some(imm_generation) = imm_gen {
                let mut guard = self.inner.lock();
                if guard.immutable_generation == imm_generation {
                    let imm_key = ImmutablePathCacheKey {
                        page_path: request.page_path.clone(),
                        allowed_dirs: config.allowed_page_dirs.clone(),
                        strict_bolt_geometry: config.strict_bolt_geometry,
                        generation: imm_generation,
                    };
                    guard.immutable_cache.insert(imm_key, hit);
                }
            }
            return Ok(verified);
        }

        // Fast metadata framing & expanded-ceiling rejection before allocating decoded tensors.
        let _summary = parse_page_metadata(&bundle.page_bytes, config.strict_bolt_geometry)?;
        let manifest = match bundle.manifest_json {
            Some(bytes) => Some(parse_manifest_json(&bytes)?),
            None => None,
        };
        let effective_policy = build_effective_policy(&config.security_policy, request)?;
        let raw_sidecar_present = bundle.raw_bytes.is_some();
        let verified = Arc::new(verify_loaded_bytes_inner(
            &bundle.page_bytes,
            Some(page_crc32),
            Some(page_sha256),
            manifest,
            bundle.raw_bytes.as_deref(),
            request,
            config,
            &effective_policy,
        )?);
        let resident_bytes = estimate_verified_page_memory_bytes(&verified).max(bundle.page_bytes.len());
        let entry = CachedAdmissionEntry {
            verified: Arc::clone(&verified),
            crc32: page_crc32,
            raw_sidecar_verified: raw_sidecar_present,
            resident_bytes,
        };

        let mut guard = self.inner.lock();
        guard.digest_cache.insert(digest_key, entry.clone());
        if let Some(imm_generation) = imm_gen
            && guard.immutable_generation == imm_generation
        {
            let imm_key = ImmutablePathCacheKey {
                page_path: request.page_path.clone(),
                allowed_dirs: config.allowed_page_dirs.clone(),
                strict_bolt_geometry: config.strict_bolt_geometry,
                generation: imm_generation,
            };
            guard.immutable_cache.insert(imm_key, entry);
        }
        Ok(verified)
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_page_security_prehashed(
    blob: &[u8],
    precomputed_crc32: Option<u32>,
    page_sha256: &str,
    effective_policy: &PageSecurityPolicy,
    manifest: Option<&MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    mkkv_page: Option<&MkkvPage>,
    hybrid_envelope: Option<&mongrelkv::HybridEnvelope>,
    request_system_prompt_sha256: Option<&str>,
    request_base_fingerprint: Option<&str>,
) -> Result<(), MongrelKVError> {
    if let Some(exp_crc) = effective_policy.expected_crc32 {
        let actual_crc = precomputed_crc32.unwrap_or_else(|| crc32_ieee(blob));
        if actual_crc != exp_crc {
            return Err(MongrelKVError::Security(format!(
                "page CRC32 mismatch: actual 0x{actual_crc:08x} != expected 0x{exp_crc:08x}"
            )));
        }
    }
    if let Some(ref exp_sha) = effective_policy.expected_sha256
        && !eq_hex_ascii_ci(page_sha256, exp_sha)
    {
        return Err(MongrelKVError::Security("page SHA-256 digest mismatch".to_string()));
    }
    let mut policy_remaining = effective_policy.clone();
    policy_remaining.expected_crc32 = None;
    policy_remaining.expected_sha256 = None;
    verify_page_security(
        blob,
        &policy_remaining,
        manifest,
        raw_sidecar,
        mkkv_page,
        hybrid_envelope,
        request_system_prompt_sha256,
        request_base_fingerprint,
    )?;
    Ok(())
}

/// Verify an already-loaded byte buffer (used by [`load_and_verify_page`] and
/// deterministic unit tests).
pub fn verify_loaded_bytes(
    blob: &[u8],
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
    effective_policy: &PageSecurityPolicy,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    verify_loaded_bytes_inner(blob, None, None, manifest, raw_sidecar, request, config, effective_policy)
}

#[allow(clippy::too_many_arguments)]
fn verify_loaded_bytes_inner(
    blob: &[u8],
    precomputed_crc32: Option<u32>,
    precomputed_sha256: Option<String>,
    manifest: Option<MemoryPageManifest>,
    raw_sidecar: Option<&[u8]>,
    request: &MongrelKVRequest,
    config: &MongrelKVConfig,
    effective_policy: &PageSecurityPolicy,
) -> Result<VerifiedMongrelKVPage, MongrelKVError> {
    let mut policy_storage = effective_policy.clone();
    if manifest.is_some() && policy_storage.current_unix_ts.is_none() {
        let now_u64 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|err| MongrelKVError::Security(format!("system clock precedes UNIX_EPOCH: {err}")))?
            .as_secs();
        let now_i64 = i64::try_from(now_u64)
            .map_err(|_| MongrelKVError::Security("system clock timestamp overflows i64".to_string()))?;
        policy_storage.current_unix_ts = Some(now_i64);
    }
    let effective_policy = &policy_storage;

    let format = PageFormat::detect(blob)?;
    let page_sha256 = precomputed_sha256.unwrap_or_else(|| sha256_hex(blob));
    let manifest_origin = manifest.as_ref().and_then(|m| m.captured_token_origin);
    if let (Some(req_origin), Some(man_origin)) = (request.captured_token_origin, manifest_origin)
        && req_origin != man_origin
    {
        return Err(MongrelKVError::Security(format!(
            "request captured_token_origin ({req_origin}) disagrees with manifest captured_token_origin ({man_origin})"
        )));
    }
    let captured_token_origin = request.captured_token_origin.or(manifest_origin).unwrap_or(0);
    let effective_sys_prompt = request
        .system_prompt_sha256
        .as_deref()
        .or_else(|| manifest.as_ref().and_then(|m| m.system_prompt_sha256.as_deref()))
        .or(effective_policy.expected_system_prompt_sha256.as_deref());
    let effective_base_fp = request
        .base_fingerprint
        .as_deref()
        .or_else(|| manifest.as_ref().and_then(|m| m.base_fingerprint.as_ref()?.vo_basis_sha256.as_deref()))
        .or(effective_policy.expected_base_fingerprint.as_deref());

    let rope_base = request.rope_base.or(config.default_rope_base);
    let rope_dim = request.rope_dim.or(config.default_rope_dim);
    let rope_style = request.rope_style.unwrap_or(config.default_rope_style);

    match format {
        PageFormat::Mkkv => {
            let (page, scope_id) = decode_mkkv_with_scope8(blob, config.strict_bolt_geometry)?;
            let is_generic_global = scope_id == MKKV_SCOPE_ID_GENERIC_GLOBAL;
            verify_page_security_prehashed(
                blob,
                precomputed_crc32,
                &page_sha256,
                effective_policy,
                manifest.as_ref(),
                raw_sidecar,
                if is_generic_global {
                    None
                } else {
                    Some(&page)
                },
                None,
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if is_generic_global {
                verify_generic_global_manifest(&page, manifest.as_ref())?;
            }
            let n_tokens = page.n_tokens;
            if n_tokens == 0 {
                return Err(MongrelKVError::Validation("MKKV page has n_tokens == 0".to_string()));
            }
            let origin_tag;
            let page_refs: Vec<&str> = if captured_token_origin != 0 {
                origin_tag = format!("origin:{captured_token_origin}");
                vec![page_sha256.as_str(), origin_tag.as_str()]
            } else {
                vec![page_sha256.as_str()]
            };
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                request.tenant_id.as_deref().unwrap_or(""),
                &page_refs,
                effective_sys_prompt,
                effective_base_fp,
                request.pos_offset,
            )?;
            Ok(VerifiedMongrelKVPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: request.pos_offset,
                captured_token_origin,
                n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_unpopulated_policy: config.swa_unpopulated_policy,
                manifest,
                payload: if is_generic_global {
                    VerifiedMongrelKVPayload::MkkvGenericGlobal(Arc::new(page))
                } else {
                    VerifiedMongrelKVPayload::Mkkv(Arc::new(page))
                },
            })
        },
        PageFormat::Mhsp => {
            let page = Qwen4StatePage::decode(blob)?;
            verify_page_security_prehashed(
                blob,
                precomputed_crc32,
                &page_sha256,
                effective_policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if request.pos_offset != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP recurrent state requires pos_offset == 0, got {}",
                    request.pos_offset
                )));
            }
            if captured_token_origin != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP recurrent state requires captured_token_origin == 0, got {captured_token_origin}"
                )));
            }
            if page.header.has_mtp != 0 || !page.last_h_nextn.is_empty() {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP page carries MTP next-n recurrent state which uzu-engine does not support".to_string(),
                ));
            }
            if !page.ple_conv.is_empty() {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP page carries stateful PLE causal-conv state which uzu-engine does not support".to_string(),
                ));
            }
            if page.layers.iter().any(|layer| layer.indexer.is_some()) {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP page carries Qwen4 sparse-attention indexer ring state which uzu-engine does not yet hydrate"
                        .to_string(),
                ));
            }
            let n_tokens = page.envelope.n_pos;
            if n_tokens == 0 {
                return Err(MongrelKVError::Validation("MHSP page has n_pos == 0".to_string()));
            }
            page.recurrent_quant()?;
            let isolation_salt = try_compute_prefix_cache_isolation_salt(
                request.tenant_id.as_deref().unwrap_or(""),
                &[page_sha256.as_str()],
                effective_sys_prompt,
                effective_base_fp,
                0,
            )?;
            Ok(VerifiedMongrelKVPage {
                format,
                page_sha256,
                isolation_salt,
                pos_offset: 0,
                captured_token_origin,
                n_tokens,
                rope_base,
                rope_dim,
                rope_style,
                swa_unpopulated_policy: config.swa_unpopulated_policy,
                manifest,
                payload: VerifiedMongrelKVPayload::Mhsp(Arc::new(page)),
            })
        },
        PageFormat::Chsp => {
            // Decode and verify security first so corrupt/tampered CHSP blobs report
            // exact validation/security errors; valid CHSP pages fail closed cleanly.
            let page = CascadeStatePage::decode(blob)?;
            verify_page_security_prehashed(
                blob,
                precomputed_crc32,
                &page_sha256,
                effective_policy,
                manifest.as_ref(),
                raw_sidecar,
                None,
                Some(&page.envelope),
                request.system_prompt_sha256.as_deref(),
                request.base_fingerprint.as_deref(),
            )?;
            if request.pos_offset != 0 || captured_token_origin != 0 {
                return Err(MongrelKVError::Validation(format!(
                    "CHSP recurrent state requires pos_offset == 0 and captured_token_origin == 0, got pos_offset={}, captured_token_origin={captured_token_origin}",
                    request.pos_offset
                )));
            }
            Err(MongrelKVError::UnsupportedArchitecture(
                "CHSP (Cascade 3 Mamba-2 hybrid) is not supported by uzu-engine: no Mamba-2 SSM mixer exists"
                    .to_string(),
            ))
        },
    }
}

/// Transpose an `MHSP` GDN `conv_state` from canonical wire layout
/// `[dconv - 1, conv_dim]` (`tap * conv_dim + ch`) into `uzu-engine`'s
/// `DeltaNetState` layout `[conv_dim, dconv - 1]` (`ch * (dconv - 1) + tap`).
pub fn transpose_mhsp_conv_state(
    conv_taps_major: &[f32],
    taps: usize,
    conv_dim: usize,
) -> Result<Vec<f32>, MongrelKVError> {
    let expected = taps
        .checked_mul(conv_dim)
        .ok_or_else(|| MongrelKVError::Validation("MHSP conv_state dimension overflow".to_string()))?;
    if conv_taps_major.len() != expected {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "MHSP conv_state len {} != taps({taps}) * conv_dim({conv_dim}) ({expected})",
            conv_taps_major.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for tap in 0..taps {
        let src_row = &conv_taps_major[tap * conv_dim..(tap + 1) * conv_dim];
        for (ch, &val) in src_row.iter().enumerate() {
            if !val.is_finite() {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP conv_state contains non-finite value at tap={tap}, ch={ch}"
                )));
            }
            out[ch * taps + tap] = val;
        }
    }
    Ok(out)
}

/// Pack separate `[n_tokens, n_kv_heads, head_dim]` K and V FP32 slices into
/// token-major interleaved `[n_tokens, 2 * n_kv_heads * head_dim]` rows expected
/// by passthrough `AttentionPrepareKernel` (`num_q_heads = 0`, `has_queries = false`,
/// `append_kv = true`, `rope_kind = RoPEKind::None`).
pub fn pack_kv_for_prepare_kernel(
    k_f32: &[f32],
    v_f32: &[f32],
    n_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, MongrelKVError> {
    let token_kv_elems = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| MongrelKVError::Validation("KV element count overflow".to_string()))?;
    let expected = n_tokens
        .checked_mul(token_kv_elems)
        .ok_or_else(|| MongrelKVError::Validation("KV tensor size overflow".to_string()))?;
    if k_f32.len() != expected || v_f32.len() != expected {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "K/V length mismatch: got K={}, V={}, expected {expected}",
            k_f32.len(),
            v_f32.len()
        )));
    }
    if k_f32.iter().any(|x| !x.is_finite()) || v_f32.iter().any(|x| !x.is_finite()) {
        return Err(MongrelKVError::Validation("KV tensor contains non-finite FP32 value".to_string()));
    }
    let row_stride = token_kv_elems
        .checked_mul(2)
        .ok_or_else(|| MongrelKVError::Validation("KV row stride overflow".to_string()))?;
    let mut packed = vec![0.0f32; n_tokens * row_stride];
    for t in 0..n_tokens {
        let k_src = &k_f32[t * token_kv_elems..(t + 1) * token_kv_elems];
        let v_src = &v_f32[t * token_kv_elems..(t + 1) * token_kv_elems];
        let dst = &mut packed[t * row_stride..(t + 1) * row_stride];
        dst[..token_kv_elems].copy_from_slice(k_src);
        dst[token_kv_elems..].copy_from_slice(v_src);
    }
    Ok(packed)
}

fn validate_inv_freq_rebase_params(
    layer_id: u32,
    head_dim: usize,
    layer_rope_dim: usize,
    requested_rope_dim: Option<usize>,
    inv_freqs_len: usize,
    rope_style: RopeStyle,
) -> Result<usize, MongrelKVError> {
    if layer_rope_dim == 0
        || layer_rope_dim > head_dim
        || !layer_rope_dim.is_multiple_of(2)
        || inv_freqs_len != layer_rope_dim / 2
    {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "invalid layer {layer_id} RoPE geometry: head_dim={head_dim}, rope_dim={layer_rope_dim}, inv_freqs={inv_freqs_len}"
        )));
    }
    match rope_style {
        RopeStyle::NeoX | RopeStyle::Norm => {
            if let Some(req_dim) = requested_rope_dim
                && req_dim != layer_rope_dim
            {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} requested rope_dim ({req_dim}) != model layer rope_dim ({layer_rope_dim})"
                )));
            }
            Ok(layer_rope_dim)
        },
        RopeStyle::Gemma4Proportional => {
            if layer_rope_dim != head_dim {
                return Err(MongrelKVError::Validation(format!(
                    "layer {layer_id} Gemma4Proportional rebasing requires layer rope_dim ({layer_rope_dim}) == head_dim ({head_dim}) or explicit rope_base"
                )));
            }
            let eff_rope_dim = requested_rope_dim.unwrap_or(head_dim);
            if eff_rope_dim == 0 || eff_rope_dim > head_dim || !eff_rope_dim.is_multiple_of(2) {
                return Err(MongrelKVError::Validation(format!(
                    "layer {layer_id} invalid Gemma4Proportional rope_dim={eff_rope_dim} for head_dim={head_dim}"
                )));
            }
            Ok(eff_rope_dim)
        },
    }
}

#[cfg(test)]
fn rebase_keys_with_inv_freqs(
    layer_id: u32,
    keys: &mut [f32],
    head_dim: usize,
    layer_rope_dim: usize,
    requested_rope_dim: Option<usize>,
    inv_freqs: &[f32],
    delta_pos: i128,
    rope_style: RopeStyle,
) -> Result<(), MongrelKVError> {
    if delta_pos == 0 {
        return Ok(());
    }
    let eff_rope_dim = validate_inv_freq_rebase_params(
        layer_id,
        head_dim,
        layer_rope_dim,
        requested_rope_dim,
        inv_freqs.len(),
        rope_style,
    )?;
    let n_pairs = eff_rope_dim / 2;
    let dp = delta_pos as f64;
    let mut cos_sin = Vec::with_capacity(n_pairs);
    for &freq in &inv_freqs[..n_pairs] {
        if !freq.is_finite() {
            return Err(MongrelKVError::Validation("layer RoPE inverse frequency is non-finite".to_string()));
        }
        let (s, c) = (dp * f64::from(freq)).sin_cos();
        cos_sin.push((c, s));
    }
    let half_head = head_dim / 2;
    for key in keys.chunks_exact_mut(head_dim) {
        for (j, &(c, s)) in cos_sin.iter().enumerate() {
            let (idx0, idx1) = match rope_style {
                RopeStyle::NeoX => (j, j + n_pairs),
                RopeStyle::Norm => (2 * j, 2 * j + 1),
                RopeStyle::Gemma4Proportional => (j, j + half_head),
            };
            let x0 = f64::from(key[idx0]);
            let x1 = f64::from(key[idx1]);
            let y0 = (x0 * c - x1 * s) as f32;
            let y1 = (x0 * s + x1 * c) as f32;
            if !y0.is_finite() || !y1.is_finite() {
                return Err(MongrelKVError::Validation("RoPE rebase produced non-finite key value".to_string()));
            }
            key[idx0] = y0;
            key[idx1] = y1;
        }
    }
    Ok(())
}

/// Interleaved `[n_tokens, 2 * n_kv_heads * head_dim]` buffer matching the
/// target `AttentionPrepareKernel` element dtype (`DataType::BF16` or `DataType::F32`).
#[derive(Debug, Clone)]
pub(crate) enum StagedPackedKv {
    Bf16(Vec<bf16>),
    F32(Vec<f32>),
}

impl StagedPackedKv {
    fn data_type(&self) -> DataType {
        match self {
            Self::Bf16(_) => DataType::BF16,
            Self::F32(_) => DataType::F32,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Bf16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }
}

fn target_prepare_dtype(layer_data_type: DataType) -> DataType {
    match layer_data_type {
        DataType::F32 => DataType::F32,
        // All four backends (Cpu, Metal, Vulkan, WebGPU) specialize AttentionPrepare
        // for {BF16, F32}; pack non-F32 layers directly into compact BF16 (2x smaller).
        _ => DataType::BF16,
    }
}

trait PackElem: Copy + Send + Sync {
    fn zero() -> Self;
    fn from_finite_f32(v: f32) -> Result<Self, MongrelKVError>;
    fn from_bf16_bits_finite(bits: u16) -> Result<Self, MongrelKVError>;
}

impl PackElem for f32 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }

    #[inline(always)]
    fn from_finite_f32(v: f32) -> Result<Self, MongrelKVError> {
        if !v.is_finite() {
            return Err(MongrelKVError::Validation("KV tensor contains non-finite FP32 value".to_string()));
        }
        Ok(v)
    }

    #[inline(always)]
    fn from_bf16_bits_finite(bits: u16) -> Result<Self, MongrelKVError> {
        if (bits & 0x7F80) == 0x7F80 {
            return Err(MongrelKVError::Validation(format!(
                "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
            )));
        }
        Ok(f32::from_bits(u32::from(bits) << 16))
    }
}

impl PackElem for bf16 {
    #[inline(always)]
    fn zero() -> Self {
        bf16::ZERO
    }

    #[inline(always)]
    fn from_finite_f32(v: f32) -> Result<Self, MongrelKVError> {
        if !v.is_finite() {
            return Err(MongrelKVError::Validation("KV tensor contains non-finite FP32 value".to_string()));
        }
        let b = bf16::from_f32(v);
        if !b.is_finite() {
            return Err(MongrelKVError::Validation(format!("KV value overflowed BF16 to non-finite ({v})")));
        }
        Ok(b)
    }

    #[inline(always)]
    fn from_bf16_bits_finite(bits: u16) -> Result<Self, MongrelKVError> {
        if (bits & 0x7F80) == 0x7F80 {
            return Err(MongrelKVError::Validation(format!(
                "MKKV BF16 payload contains non-finite value (0x{bits:04x})"
            )));
        }
        Ok(bf16::from_bits(bits))
    }
}

enum LayerRopePlan {
    Table(PartialRopeDeltaTable),
    InvFreqs {
        style: RopeStyle,
        head_dim: usize,
        n_pairs: usize,
        cos_sin: Vec<(f64, f64)>,
    },
}

impl LayerRopePlan {
    fn apply_head(
        &self,
        key: &mut [f32],
    ) -> Result<(), MongrelKVError> {
        match self {
            Self::Table(table) => {
                table.apply_in_place(key)?;
                Ok(())
            },
            Self::InvFreqs {
                style,
                head_dim,
                n_pairs,
                cos_sin,
            } => {
                let half_head = head_dim / 2;
                for (j, &(c, s)) in cos_sin.iter().enumerate() {
                    let (idx0, idx1) = match style {
                        RopeStyle::NeoX => (j, j + *n_pairs),
                        RopeStyle::Norm => (2 * j, 2 * j + 1),
                        RopeStyle::Gemma4Proportional => (j, j + half_head),
                    };
                    let x0 = f64::from(key[idx0]);
                    let x1 = f64::from(key[idx1]);
                    let y0 = (x0 * c - x1 * s) as f32;
                    let y1 = (x0 * s + x1 * c) as f32;
                    if !y0.is_finite() || !y1.is_finite() {
                        return Err(MongrelKVError::Validation(
                            "RoPE rebase produced non-finite key value".to_string(),
                        ));
                    }
                    key[idx0] = y0;
                    key[idx1] = y1;
                }
                Ok(())
            },
        }
    }
}

#[inline]
fn f16_bits_to_f32_finite(bits: u16) -> Result<f32, MongrelKVError> {
    if (bits & 0x7C00) == 0x7C00 {
        return Err(MongrelKVError::Validation(format!("KV payload contains non-finite FP16 value (0x{bits:04x})")));
    }
    Ok(f16::from_bits(bits).to_f32())
}

fn dequant_mkkv_slice_into<T: PackElem>(
    data: &[u8],
    scales_f16: &[u8],
    quant: KvQuantKind,
    dst: &mut [T],
) -> Result<(), MongrelKVError> {
    match quant {
        KvQuantKind::Bf16 => {
            for (&chunk, out) in data.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                let bits = u16::from_le_bytes(chunk);
                *out = T::from_bf16_bits_finite(bits)?;
            }
            Ok(())
        },
        KvQuantKind::Int8Group32 => {
            for ((grp, &sb), out_grp) in data
                .as_chunks::<32>()
                .0
                .iter()
                .zip(scales_f16.as_chunks::<2>().0.iter())
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let s_bits = u16::from_le_bytes(sb);
                if (s_bits & 0x8000) != 0 {
                    return Err(MongrelKVError::Validation(format!(
                        "MKKV int8_g32 scale contains negative FP16 value (0x{s_bits:04x})"
                    )));
                }
                let scale = f16_bits_to_f32_finite(s_bits)?;
                for (&b, out) in grp.iter().zip(out_grp.iter_mut()) {
                    let q = b as i8;
                    if q == i8::MIN {
                        return Err(MongrelKVError::Validation(
                            "MKKV int8_g32 contains non-canonical quantized value -128".to_string(),
                        ));
                    }
                    if s_bits == 0 && q != 0 {
                        return Err(MongrelKVError::Validation(format!(
                            "MKKV int8_g32 has zero scale with non-zero quantized element {q}"
                        )));
                    }
                    *out = T::from_finite_f32(f32::from(q) * scale)?;
                }
            }
            Ok(())
        },
        KvQuantKind::Int4Group32 => {
            for ((grp, &sb), out_grp) in data
                .as_chunks::<16>()
                .0
                .iter()
                .zip(scales_f16.as_chunks::<2>().0.iter())
                .zip(dst.as_chunks_mut::<32>().0)
            {
                let s_bits = u16::from_le_bytes(sb);
                let scale = f16_bits_to_f32_finite(s_bits)?;
                for (bi, &packed) in grp.iter().enumerate() {
                    let lo = ((packed as i8) << 4) >> 4;
                    let hi = (packed as i8) >> 4;
                    out_grp[bi * 2] = T::from_finite_f32(f32::from(lo) * scale)?;
                    out_grp[bi * 2 + 1] = T::from_finite_f32(f32::from(hi) * scale)?;
                }
            }
            Ok(())
        },
    }
}

/// Fused single-pass MKKV wire -> optional per-head L1 RoPE rebase -> interleaved
/// `[n_tokens, 2 * n_kv_heads * head_dim]` target buffer (`bf16` or `f32`).
/// Eliminates separate `k_f32`/`v_f32` vectors, the copy in `pack_kv_for_prepare_kernel`,
/// and the redundant finiteness scan.
#[cfg(test)]
fn fused_dequant_pack_mkkv_layer<T: PackElem>(
    layer: &MkkvLayer,
    page_quant: KvQuantKind,
    n_tokens: usize,
    n_kv_heads: usize,
    rope_plan: Option<&LayerRopePlan>,
) -> Result<Vec<T>, MongrelKVError> {
    fused_dequant_pack_mkkv_layer_slice(layer, page_quant, n_tokens, 0, n_tokens, n_kv_heads, rope_plan)
}

/// Fused single-pass MKKV wire slice `[slice_start .. slice_start + slice_tokens)` ->
/// optional per-head L1 RoPE rebase -> interleaved `[slice_tokens, 2 * n_kv_heads * head_dim]`
/// target buffer (`bf16` or `f32`). Used by pure-GQA partial-overlap slice-injection to
/// avoid dequantizing or uploading already-cached prefix tokens.
fn fused_dequant_pack_mkkv_layer_slice<T: PackElem>(
    layer: &MkkvLayer,
    page_quant: KvQuantKind,
    n_tokens: usize,
    slice_start: usize,
    slice_tokens: usize,
    n_kv_heads: usize,
    rope_plan: Option<&LayerRopePlan>,
) -> Result<Vec<T>, MongrelKVError> {
    let slice_end = slice_start
        .checked_add(slice_tokens)
        .ok_or_else(|| MongrelKVError::Validation("MKKV slice range overflow".to_string()))?;
    if slice_end > n_tokens {
        return Err(MongrelKVError::Validation(format!(
            "MKKV slice [{slice_start}..{slice_end}) exceeds page n_tokens={n_tokens}"
        )));
    }
    let head_dim = usize::from(layer.head_dim);
    let eff_quant = layer.effective_quant(page_quant);
    let token_kv_elems = n_kv_heads
        .checked_mul(head_dim)
        .ok_or_else(|| MongrelKVError::Validation("KV element count overflow".to_string()))?;
    let total_elems = n_tokens
        .checked_mul(token_kv_elems)
        .ok_or_else(|| MongrelKVError::Validation("KV tensor size overflow".to_string()))?;
    let row_stride = token_kv_elems
        .checked_mul(2)
        .ok_or_else(|| MongrelKVError::Validation("KV row stride overflow".to_string()))?;
    let total_packed = slice_tokens
        .checked_mul(row_stride)
        .ok_or_else(|| MongrelKVError::Validation("packed KV size overflow".to_string()))?;

    let (head_data_bytes, head_scale_bytes) = match eff_quant {
        KvQuantKind::Bf16 => {
            let exp_bytes = total_elems
                .checked_mul(2)
                .ok_or_else(|| MongrelKVError::Validation("MKKV bf16 size overflow".to_string()))?;
            if layer.k_data.len() != exp_bytes
                || layer.v_data.len() != exp_bytes
                || !layer.k_scales_f16.is_empty()
                || !layer.v_scales_f16.is_empty()
            {
                return Err(MongrelKVError::GeometryMismatch("MKKV bf16 buffer length mismatch".to_string()));
            }
            (head_dim * 2, 0usize)
        },
        KvQuantKind::Int8Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(MongrelKVError::Validation("MKKV int8_g32 head_dim must be divisible by 32".to_string()));
            }
            let exp_scales = (total_elems / 32) * 2;
            if layer.k_data.len() != total_elems
                || layer.v_data.len() != total_elems
                || layer.k_scales_f16.len() != exp_scales
                || layer.v_scales_f16.len() != exp_scales
            {
                return Err(MongrelKVError::GeometryMismatch("MKKV int8_g32 buffer length mismatch".to_string()));
            }
            (head_dim, (head_dim / 32) * 2)
        },
        KvQuantKind::Int4Group32 => {
            if !head_dim.is_multiple_of(32) {
                return Err(MongrelKVError::Validation("MKKV int4_g32 head_dim must be divisible by 32".to_string()));
            }
            let exp_data = total_elems / 2;
            let exp_scales = (total_elems / 32) * 2;
            if layer.k_data.len() != exp_data
                || layer.v_data.len() != exp_data
                || layer.k_scales_f16.len() != exp_scales
                || layer.v_scales_f16.len() != exp_scales
            {
                return Err(MongrelKVError::GeometryMismatch("MKKV int4_g32 buffer length mismatch".to_string()));
            }
            (head_dim / 2, (head_dim / 32) * 2)
        },
    };
    if slice_tokens == 0 {
        return Ok(Vec::new());
    }
    let tok_data_bytes = n_kv_heads * head_data_bytes;
    let tok_scale_bytes = n_kv_heads * head_scale_bytes;

    let mut packed = vec![T::zero(); total_packed];
    let process_token = |rel_t: usize, row: &mut [T]| -> Result<(), MongrelKVError> {
        let t = slice_start + rel_t;
        let (k_dst, v_dst) = row.split_at_mut(token_kv_elems);
        let d_off = t * tok_data_bytes;
        let s_off = t * tok_scale_bytes;

        if let Some(plan) = rope_plan {
            let mut head_f32 = vec![0.0f32; head_dim];
            for h in 0..n_kv_heads {
                let hd_off = d_off + h * head_data_bytes;
                let hs_off = s_off + h * head_scale_bytes;
                dequant_mkkv_slice_into(
                    &layer.k_data[hd_off..hd_off + head_data_bytes],
                    &layer.k_scales_f16[hs_off..hs_off + head_scale_bytes],
                    eff_quant,
                    &mut head_f32,
                )?;
                plan.apply_head(&mut head_f32)?;
                let out_head = &mut k_dst[h * head_dim..(h + 1) * head_dim];
                for (&val, out) in head_f32.iter().zip(out_head.iter_mut()) {
                    *out = T::from_finite_f32(val)?;
                }
            }
        } else {
            dequant_mkkv_slice_into(
                &layer.k_data[d_off..d_off + tok_data_bytes],
                &layer.k_scales_f16[s_off..s_off + tok_scale_bytes],
                eff_quant,
                k_dst,
            )?;
        }

        dequant_mkkv_slice_into(
            &layer.v_data[d_off..d_off + tok_data_bytes],
            &layer.v_scales_f16[s_off..s_off + tok_scale_bytes],
            eff_quant,
            v_dst,
        )
    };

    #[cfg(not(target_arch = "wasm32"))]
    if slice_tokens >= 32 {
        packed.par_chunks_exact_mut(row_stride).enumerate().try_for_each(|(t, row)| process_token(t, row))?;
        return Ok(packed);
    }

    for (t, row) in packed.chunks_exact_mut(row_stride).enumerate() {
        process_token(t, row)?;
    }
    Ok(packed)
}

fn dequant_hybrid_slice_into<T: PackElem>(
    bytes: &[u8],
    is_q8_0: bool,
    dst: &mut [T],
) -> Result<(), MongrelKVError> {
    if !is_q8_0 {
        for (&chunk, out) in bytes.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            let bits = u16::from_le_bytes(chunk);
            let v = f16_bits_to_f32_finite(bits)?;
            *out = T::from_finite_f32(v)?;
        }
        return Ok(());
    }
    for (blk, out_grp) in bytes.as_chunks::<34>().0.iter().zip(dst.as_chunks_mut::<32>().0) {
        let s_bits = u16::from_le_bytes([blk[0], blk[1]]);
        let scale = f16_bits_to_f32_finite(s_bits)?;
        for (&b, out) in blk[2..34].iter().zip(out_grp.iter_mut()) {
            let q = b as i8;
            *out = T::from_finite_f32(f32::from(q) * scale)?;
        }
    }
    Ok(())
}

/// Fused single-pass hybrid (`MHSP`) wire KV (`F16` or `Q8_0`) -> interleaved
/// `[n_tokens, 2 * n_kv_heads * head_dim]` target buffer (`bf16` or `f32`).
fn fused_dequant_pack_hybrid_kv<T: PackElem>(
    k_bytes: &[u8],
    v_bytes: &[u8],
    is_q8_0: bool,
    n_tokens: u32,
    n_kv_heads: u32,
    head_dim: u32,
) -> Result<Vec<T>, MongrelKVError> {
    let n_tokens_usize = n_tokens as usize;
    let token_kv_elems = (n_kv_heads as usize)
        .checked_mul(head_dim as usize)
        .ok_or_else(|| MongrelKVError::Validation("MHSP KV element count overflow".to_string()))?;
    let total_elems = n_tokens_usize
        .checked_mul(token_kv_elems)
        .ok_or_else(|| MongrelKVError::Validation("MHSP KV tensor size overflow".to_string()))?;
    let row_stride = token_kv_elems
        .checked_mul(2)
        .ok_or_else(|| MongrelKVError::Validation("MHSP KV row stride overflow".to_string()))?;
    let total_packed = n_tokens_usize
        .checked_mul(row_stride)
        .ok_or_else(|| MongrelKVError::Validation("MHSP packed KV size overflow".to_string()))?;

    if !is_q8_0 || token_kv_elems.is_multiple_of(32) {
        let tok_bytes = if is_q8_0 {
            (token_kv_elems / 32) * 34
        } else {
            token_kv_elems * 2
        };
        let exp_bytes = n_tokens_usize
            .checked_mul(tok_bytes)
            .ok_or_else(|| MongrelKVError::Validation("MHSP KV byte length overflow".to_string()))?;
        if k_bytes.len() != exp_bytes || v_bytes.len() != exp_bytes {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MHSP KV byte length mismatch: K={}, V={}, expected {exp_bytes}",
                k_bytes.len(),
                v_bytes.len()
            )));
        }
        let mut packed = vec![T::zero(); total_packed];
        let process_token = |t: usize, row: &mut [T]| -> Result<(), MongrelKVError> {
            let (k_dst, v_dst) = row.split_at_mut(token_kv_elems);
            let off = t * tok_bytes;
            dequant_hybrid_slice_into(&k_bytes[off..off + tok_bytes], is_q8_0, k_dst)?;
            dequant_hybrid_slice_into(&v_bytes[off..off + tok_bytes], is_q8_0, v_dst)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if n_tokens_usize >= 32 {
            packed.par_chunks_exact_mut(row_stride).enumerate().try_for_each(|(t, row)| process_token(t, row))?;
            return Ok(packed);
        }
        for (t, row) in packed.chunks_exact_mut(row_stride).enumerate() {
            process_token(t, row)?;
        }
        return Ok(packed);
    }

    // General fallback for synthetic Q8_0 geometries where a block straddles a token row.
    if !total_elems.is_multiple_of(32) {
        return Err(MongrelKVError::GeometryMismatch("MHSP Q8_0 element count not divisible by 32".to_string()));
    }
    let k_f32 = dequantize_hybrid_kv_to_f32(k_bytes, is_q8_0, n_tokens, n_kv_heads, head_dim, "MHSP QSA K")?;
    let v_f32 = dequantize_hybrid_kv_to_f32(v_bytes, is_q8_0, n_tokens, n_kv_heads, head_dim, "MHSP QSA V")?;
    let mut packed = vec![T::zero(); total_packed];
    for t in 0..n_tokens_usize {
        let (k_dst, v_dst) = packed[t * row_stride..(t + 1) * row_stride].split_at_mut(token_kv_elems);
        for (&val, out) in k_f32[t * token_kv_elems..(t + 1) * token_kv_elems].iter().zip(k_dst.iter_mut()) {
            *out = T::from_finite_f32(val)?;
        }
        for (&val, out) in v_f32[t * token_kv_elems..(t + 1) * token_kv_elems].iter().zip(v_dst.iter_mut()) {
            *out = T::from_finite_f32(val)?;
        }
    }
    Ok(packed)
}

pub const DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES: usize = 16;
pub const DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PrepareKernelKey {
    data_type: DataType,
    head_dim: u32,
    num_kv_heads: u32,
    backend_opaque_layout: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct HydratedGpuCacheKey {
    isolation_salt: String,
    page_sha256: String,
    pos_offset: u32,
    captured_token_origin: u32,
    n_tokens: u32,
    rope_base_bits: Option<u64>,
    rope_dim: Option<usize>,
    rope_style_id: u8,
}

impl HydratedGpuCacheKey {
    fn from_verified(verified: &VerifiedMongrelKVPage) -> Self {
        let rope_style_id = match verified.rope_style {
            RopeStyle::Gemma4Proportional => 0,
            RopeStyle::NeoX => 1,
            RopeStyle::Norm => 2,
        };
        Self {
            isolation_salt: verified.isolation_salt.clone(),
            page_sha256: verified.page_sha256.clone(),
            pos_offset: verified.pos_offset,
            captured_token_origin: verified.captured_token_origin,
            n_tokens: verified.n_tokens,
            rope_base_bits: verified.rope_base.map(f64::to_bits),
            rope_dim: verified.rope_dim,
            rope_style_id,
        }
    }
}

struct CachedGpuAttentionLayer<B: Backend> {
    layer_id: u32,
    state_id: usize,
    layout: KVLayout,
    target_dtype: DataType,
    k_codes: B::GlobalGpuBuffer,
    v_codes: B::GlobalGpuBuffer,
    k_scales: B::GlobalGpuBuffer,
    v_scales: B::GlobalGpuBuffer,
}

struct CachedGpuDeltaNetLayer<B: Backend> {
    layer_id: u32,
    state_id: usize,
    conv_state: B::GlobalGpuBuffer,
    ssm_state: B::GlobalGpuBuffer,
}

struct CachedGpuHydration<B: Backend> {
    n_tokens: u32,
    delta_pos: i128,
    attention_layers: Vec<CachedGpuAttentionLayer<B>>,
    skipped_swa_layers: Vec<(u32, usize)>,
    deltanet_layers: Vec<CachedGpuDeltaNetLayer<B>>,
    total_bytes: usize,
}

struct HydratedGpuCacheInner<B: Backend> {
    entries: HashMap<HydratedGpuCacheKey, Arc<CachedGpuHydration<B>>>,
    order: VecDeque<HydratedGpuCacheKey>,
    total_bytes: usize,
    max_entries: usize,
    max_total_bytes: usize,
    hits: usize,
    misses: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MongrelKVModelCachesStats {
    pub prepare_kernel_builds: usize,
    pub prepare_kernel_entries: usize,
    pub gpu_cache_hits: usize,
    pub gpu_cache_misses: usize,
    pub gpu_cache_entries: usize,
    pub gpu_cache_bytes: usize,
}

/// Per-model caches owned by [`LanguageModel`] to hoist passthrough
/// `AttentionPrepareKernel` construction out of the 48–54L hydration loop and
/// reuse hydrated GPU KV/DeltaNet buffers across repeat requests via pure
/// GPU-to-GPU copies (zero CPU re-dequantization or PCIe re-upload).
pub(crate) struct MongrelKVModelCaches<B: Backend> {
    prepare_kernels: Mutex<HashMap<PrepareKernelKey, Arc<<B::Kernels as Kernels<B>>::AttentionPrepareKernel>>>,
    prepare_kernel_builds: AtomicUsize,
    gpu_cache: Mutex<HydratedGpuCacheInner<B>>,
}

impl<B: Backend> MongrelKVModelCaches<B> {
    pub(crate) fn new() -> Self {
        Self::with_gpu_limits(DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES, DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES)
    }

    pub(crate) fn with_gpu_limits(
        max_entries: usize,
        max_total_bytes: usize,
    ) -> Self {
        Self {
            prepare_kernels: Mutex::new(HashMap::new()),
            prepare_kernel_builds: AtomicUsize::new(0),
            gpu_cache: Mutex::new(HydratedGpuCacheInner {
                entries: HashMap::new(),
                order: VecDeque::new(),
                total_bytes: 0,
                max_entries: max_entries.max(1),
                max_total_bytes: max_total_bytes.max(1),
                hits: 0,
                misses: 0,
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> MongrelKVModelCachesStats {
        let kernels = self.prepare_kernels.lock();
        let gpu = self.gpu_cache.lock();
        MongrelKVModelCachesStats {
            prepare_kernel_builds: self.prepare_kernel_builds.load(Ordering::Relaxed),
            prepare_kernel_entries: kernels.len(),
            gpu_cache_hits: gpu.hits,
            gpu_cache_misses: gpu.misses,
            gpu_cache_entries: gpu.entries.len(),
            gpu_cache_bytes: gpu.total_bytes,
        }
    }

    fn get_or_build_prepare_kernel(
        &self,
        context: &B::Context,
        key: PrepareKernelKey,
    ) -> Result<Arc<<B::Kernels as Kernels<B>>::AttentionPrepareKernel>, MongrelKVError> {
        if let Some(existing) = self.prepare_kernels.lock().get(&key).cloned() {
            return Ok(existing);
        }
        let built = Arc::new(build_passthrough_prepare_kernel::<B>(context, key)?);
        let mut guard = self.prepare_kernels.lock();
        if let Some(existing) = guard.get(&key).cloned() {
            return Ok(existing);
        }
        self.prepare_kernel_builds.fetch_add(1, Ordering::Relaxed);
        guard.insert(key, Arc::clone(&built));
        Ok(built)
    }

    fn lookup_gpu_hit(
        &self,
        key: &HydratedGpuCacheKey,
    ) -> Option<Arc<CachedGpuHydration<B>>> {
        let mut guard = self.gpu_cache.lock();
        if let Some(entry) = guard.entries.get(key).cloned() {
            if guard.order.back() != Some(key) {
                guard.order.retain(|k| k != key);
                guard.order.push_back(key.clone());
            }
            guard.hits += 1;
            Some(entry)
        } else {
            guard.misses += 1;
            None
        }
    }

    fn max_gpu_cache_bytes(&self) -> usize {
        self.gpu_cache.lock().max_total_bytes
    }

    fn insert_gpu_entry(
        &self,
        key: HydratedGpuCacheKey,
        entry: Arc<CachedGpuHydration<B>>,
    ) {
        let mut guard = self.gpu_cache.lock();
        if entry.total_bytes > guard.max_total_bytes {
            return;
        }
        if let Some(prev) = guard.entries.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.total_bytes);
            guard.order.retain(|k| k != &key);
        }
        while guard.entries.len() >= guard.max_entries
            || guard.total_bytes.saturating_add(entry.total_bytes) > guard.max_total_bytes
        {
            let Some(oldest) = guard.order.pop_front() else {
                break;
            };
            if let Some(removed) = guard.entries.remove(&oldest) {
                guard.total_bytes = guard.total_bytes.saturating_sub(removed.total_bytes);
            }
        }
        guard.total_bytes = guard.total_bytes.saturating_add(entry.total_bytes);
        guard.entries.insert(key.clone(), entry);
        guard.order.push_back(key);
    }
}

fn build_passthrough_prepare_kernel<B: Backend>(
    context: &B::Context,
    key: PrepareKernelKey,
) -> Result<<B::Kernels as Kernels<B>>::AttentionPrepareKernel, MongrelKVError> {
    <B::Kernels as Kernels<B>>::AttentionPrepareKernel::new(
        context,
        key.data_type,
        key.head_dim,
        RoPEKind::None,
        0,
        None,
        key.num_kv_heads,
        key.backend_opaque_layout,
        true,
        false,
        false,
        false,
        false,
        false,
        0,
        false,
        false,
        None,
        None,
        None,
        None,
        None,
        false,
        None,
        None,
    )
    .map_err(|err| MongrelKVError::Backend(format!("failed to create passthrough AttentionPrepareKernel: {err:?}")))
}

fn get_hoisted_prepare_kernel<B: Backend>(
    context: &B::Context,
    caches: Option<&MongrelKVModelCaches<B>>,
    local_kernels: &mut HashMap<PrepareKernelKey, Arc<<B::Kernels as Kernels<B>>::AttentionPrepareKernel>>,
    key: PrepareKernelKey,
) -> Result<Arc<<B::Kernels as Kernels<B>>::AttentionPrepareKernel>, MongrelKVError> {
    if let Some(model_caches) = caches {
        return model_caches.get_or_build_prepare_kernel(context, key);
    }
    if let Some(existing) = local_kernels.get(&key).cloned() {
        return Ok(existing);
    }
    let built = Arc::new(build_passthrough_prepare_kernel::<B>(context, key)?);
    local_kernels.insert(key, Arc::clone(&built));
    Ok(built)
}

#[allow(clippy::too_many_arguments)]
fn encode_passthrough_kv_hydrate_with_kernel<B: Backend>(
    prepare_kernel: &<B::Kernels as Kernels<B>>::AttentionPrepareKernel,
    state: &mut AttentionState<B>,
    packed_kv: &StagedPackedKv,
    n_tokens: u32,
    kv_token_offset: u32,
    num_kv_heads: u32,
    head_dim: u32,
    command_buffer: &mut B::Encoder,
) -> Result<(), MongrelKVError> {
    if n_tokens == 0 {
        return Ok(());
    }
    let row_stride = 2u32
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| MongrelKVError::Validation("KV row stride overflow".to_string()))?;
    let expected = (n_tokens as usize)
        .checked_mul(row_stride as usize)
        .ok_or_else(|| MongrelKVError::Validation("packed KV length overflow".to_string()))?;
    if packed_kv.len() != expected {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "packed KV length {} != expected {expected}",
            packed_kv.len()
        )));
    }

    let chunk_cap = ATTENTION_SUFFIX_CAPACITY as usize;
    let total_tokens = n_tokens as usize;
    let row_stride_usize = row_stride as usize;
    for chunk_start in (0..total_tokens).step_by(chunk_cap) {
        let chunk_len = (total_tokens - chunk_start).min(chunk_cap);
        let elem_range = chunk_start * row_stride_usize..(chunk_start + chunk_len) * row_stride_usize;
        let qkv_buf = match packed_kv {
            StagedPackedKv::Bf16(v) => command_buffer.allocate_constant_from_slice(&v[elem_range]),
            StagedPackedKv::F32(v) => command_buffer.allocate_constant_from_slice(&v[elem_range]),
        }
        .map_err(|err| MongrelKVError::Backend(format!("failed to stage KV upload buffer: {err:?}")))?;
        prepare_kernel.encode(
            &qkv_buf,
            None::<&mut B::ScratchBuffer>,
            None::<&mut B::ScratchBuffer>,
            Some(state.kv.k_codes.as_mut()),
            Some(state.kv.k_scales.as_mut()),
            Some(state.kv.v_codes.as_mut()),
            Some(state.kv.v_scales.as_mut()),
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            QKVNormParams::default(),
            0,
            None,
            None,
            None,
            kv_token_offset + chunk_start as u32,
            row_stride,
            chunk_len as u32,
            None,
            None,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&mut B::ScratchBuffer>,
            command_buffer,
        );
    }

    Ok(())
}

struct StagedAttentionLayer {
    layer_id: u32,
    state_id: usize,
    num_kv_heads: u32,
    head_dim: u32,
    layout: KVLayout,
    packed_kv: StagedPackedKv,
}

struct StagedDeltaNetLayer {
    layer_id: u32,
    state_id: usize,
    conv_state_cd: Vec<f32>,
    ssm_state_nv_dv_dk: Vec<f32>,
}

struct StagedHydration {
    write_offset: u32,
    write_len: u32,
    slice_start: u32,
    page_n_tokens: u32,
    delta_pos: i128,
    attention_layers: Vec<StagedAttentionLayer>,
    skipped_swa_layers: Vec<(u32, usize)>,
    deltanet_layers: Vec<StagedDeltaNetLayer>,
}

fn validate_transformer_layout<B: Backend>(
    transformer: &Transformer<B>,
    max_context_length: Option<u32>,
    pos_offset: u32,
    n_tokens: u32,
) -> Result<Vec<Option<usize>>, MongrelKVError> {
    let Some(owned_map) = transformer.owned_layer_state_map() else {
        return Err(MongrelKVError::UnsupportedArchitecture(
            "looped transformer schedules are not supported for MongrelKV hydration".to_string(),
        ));
    };
    let final_context = pos_offset
        .checked_add(n_tokens)
        .ok_or_else(|| MongrelKVError::Validation("pos_offset + n_tokens overflow".to_string()))?;
    if let Some(limit) = max_context_length
        && final_context > limit
    {
        return Err(MongrelKVError::ContextLengthExceeded {
            required: final_context,
            limit,
        });
    }
    for (idx, layer) in transformer.layers().iter().enumerate() {
        if layer.has_output_conv() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful output convolution, unsupported for MongrelKV hydration"
            )));
        }
        if layer.has_stateful_stream_ops() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful stream ops (e.g. n-gram injection), unsupported for MongrelKV hydration"
            )));
        }
    }
    Ok(owned_map)
}

fn validate_transformer_common<B: Backend>(
    transformer: &Transformer<B>,
    state: &TransformerState<B>,
    max_context_length: Option<u32>,
    pos_offset: u32,
    n_tokens: u32,
) -> Result<Vec<Option<usize>>, MongrelKVError> {
    let owned_map = validate_transformer_layout(transformer, max_context_length, pos_offset, n_tokens)?;
    if state.context_length() != pos_offset {
        return Err(MongrelKVError::PositionOffsetMismatch {
            expected_pos_offset: pos_offset,
            actual_context_length: state.context_length(),
        });
    }
    for (idx, stream_ops) in state.stream_ops().iter().enumerate() {
        if stream_ops.has_stateful_ops() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful stream ops (e.g. n-gram injection), unsupported for MongrelKV hydration"
            )));
        }
    }
    Ok(owned_map)
}

fn validate_delta_pos_rope<B: Backend>(
    layer_id: u32,
    page_layer_is_global: bool,
    attention: &Attention<B>,
    verified: &VerifiedMongrelKVPage,
    delta_pos: i128,
) -> Result<(), MongrelKVError> {
    if delta_pos == 0 {
        return Ok(());
    }
    if !page_layer_is_global || attention.ring_capacity().is_some() {
        return Err(MongrelKVError::Validation(format!(
            "layer {layer_id} is a local/sliding-window layer: non-zero delta_pos={delta_pos} is forbidden by spec/MKKV-v2.md §6"
        )));
    }
    let head_dim_usize = attention.head_dim() as usize;
    if let Some(rope) = attention.rope() {
        if (rope.scale - 1.0).abs() > 1e-6 {
            return Err(MongrelKVError::Validation(format!(
                "layer {layer_id} uses YaRN/LongRoPE attention scale ({}) != 1.0, unsupported with non-zero delta_pos={delta_pos}",
                rope.scale
            )));
        }
        if rope.axes != RoPEAxes::Sequential {
            return Err(MongrelKVError::Validation(format!(
                "layer {layer_id} uses non-sequential RoPE axes ({:?}), unsupported with non-zero delta_pos={delta_pos}",
                rope.axes
            )));
        }
    }
    if let Some(rope_base) = verified.rope_base {
        let rope_dim = verified.rope_dim.or_else(|| attention.rope().map(|r| r.dim as usize)).unwrap_or(head_dim_usize);
        let _ = PartialRopeDeltaTable::new_with_options(
            delta_pos,
            head_dim_usize,
            rope_dim,
            rope_base,
            verified.rope_style,
            1.0,
            None,
        )?;
    } else if let Some(rope) = attention.rope() {
        let _ = validate_inv_freq_rebase_params(
            layer_id,
            head_dim_usize,
            rope.dim as usize,
            verified.rope_dim,
            rope.inverse_frequencies_cpu().len(),
            verified.rope_style,
        )?;
    } else {
        return Err(MongrelKVError::Validation(format!(
            "layer {layer_id} requires RoPE rebasing (delta_pos={delta_pos}) but has neither layer RoPE nor configured rope_base"
        )));
    }
    Ok(())
}

/// Pure read-only validation of model/layer/geometry/context/RoPE compatibility
/// against `transformer` without requiring mutable state (used for HTTP 400
/// pre-flight checks before committing HTTP 200).
pub fn validate_verified_against_transformer<B: Backend>(
    transformer: &Transformer<B>,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
) -> Result<(), MongrelKVError> {
    match &verified.payload {
        VerifiedMongrelKVPayload::Mkkv(page) | VerifiedMongrelKVPayload::MkkvGenericGlobal(page) => {
            let pos_offset = verified.pos_offset;
            let n_tokens = page.n_tokens;
            let owned_map = validate_transformer_layout(transformer, max_context_length, pos_offset, n_tokens)?;
            let final_context = pos_offset + n_tokens;
            let delta_pos = i128::from(pos_offset) - i128::from(verified.captured_token_origin);
            let mut page_layers = BTreeMap::new();
            for layer in &page.layers {
                let lid = u32::from(layer.layer_id);
                if page_layers.insert(lid, layer).is_some() {
                    return Err(MongrelKVError::Validation(format!("duplicate MKKV layer_id {lid}")));
                }
            }
            let layers = transformer.layers();
            let mut matched_page_layers = BTreeSet::new();
            for (layer_idx, state_id_opt) in owned_map.iter().enumerate() {
                let layer_id = layer_idx as u32;
                if state_id_opt.is_none() {
                    if page_layers.contains_key(&layer_id) {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV page targets layer {layer_id}, which shares KV cache with another layer"
                        )));
                    }
                    continue;
                }
                let mixer = layers[layer_idx].mixer.as_ref();
                if let Some(page_layer) = page_layers.get(&layer_id) {
                    let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV page targets layer {layer_id}, which is not an Attention mixer"
                        )));
                    };
                    if attention.has_indexer() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "layer {layer_id} uses SparseAttention indexer which MKKV cannot populate"
                        )));
                    }
                    if attention.has_stacked() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "layer {layer_id} uses stacked KV convolutions which MKKV cannot populate"
                        )));
                    }
                    let is_model_global = attention.ring_capacity().is_none();
                    if page_layer.is_global != is_model_global {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV layer {layer_id} global flag ({}) disagrees with model layer globalness ({is_model_global})",
                            page_layer.is_global
                        )));
                    }
                    let Some(model_kv_heads) = attention.num_kv_heads() else {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "layer {layer_id} does not own KV heads"
                        )));
                    };
                    if model_kv_heads != u32::from(page.n_kv_heads) {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "layer {layer_id} n_kv_heads mismatch: model={model_kv_heads}, page={}",
                            page.n_kv_heads
                        )));
                    }
                    if attention.head_dim() != u32::from(page_layer.head_dim) {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "layer {layer_id} head_dim mismatch: model={}, page={}",
                            attention.head_dim(),
                            page_layer.head_dim
                        )));
                    }
                    if let Some(rope) = attention.rope()
                        && final_context > rope.max_sequence_length
                    {
                        return Err(MongrelKVError::ContextLengthExceeded {
                            required: final_context,
                            limit: rope.max_sequence_length,
                        });
                    }
                    if let Some(cap) = attention.ring_capacity()
                        && final_context > cap
                    {
                        return Err(MongrelKVError::ContextLengthExceeded {
                            required: final_context,
                            limit: cap,
                        });
                    }
                    validate_delta_pos_rope(layer_id, page_layer.is_global, attention, verified, delta_pos)?;
                    matched_page_layers.insert(layer_id);
                } else {
                    let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "MKKV page omits non-Attention recurrent layer {layer_id}"
                        )));
                    };
                    let Some(ring_cap) = attention.ring_capacity() else {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "MKKV page omits global (non-SWA) Attention layer {layer_id}"
                        )));
                    };
                    if verified.swa_unpopulated_policy == SwaUnpopulatedPolicy::Reject {
                        return Err(MongrelKVError::GeometryMismatch(format!(
                            "SwaUnpopulatedPolicy::Reject forbids unpopulated SWA layer {layer_id}"
                        )));
                    }
                    if attention.has_indexer() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "unpopulated SWA layer {layer_id} has indexer state"
                        )));
                    }
                    if attention.has_stacked() {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "unpopulated SWA layer {layer_id} has stacked KV convolution state"
                        )));
                    }
                    if let Some(rope) = attention.rope()
                        && final_context > rope.max_sequence_length
                    {
                        return Err(MongrelKVError::ContextLengthExceeded {
                            required: final_context,
                            limit: rope.max_sequence_length,
                        });
                    }
                    if pos_offset > 0 && n_tokens < ring_cap {
                        return Err(MongrelKVError::Validation(format!(
                            "unpopulated SWA layer {layer_id} with pos_offset={pos_offset} > 0 and n_tokens={n_tokens} < ring_capacity={ring_cap} cannot preserve exact sliding-window eviction distance"
                        )));
                    }
                }
            }
            for &lid in page_layers.keys() {
                if !matched_page_layers.contains(&lid) {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MKKV page layer_id {lid} exceeds model layer count {}",
                        layers.len()
                    )));
                }
            }
            Ok(())
        },
        VerifiedMongrelKVPayload::Mhsp(page) => {
            if has_per_layer_embedding {
                return Err(MongrelKVError::UnsupportedArchitecture(
                    "MHSP hydration is not supported on decoders with per-layer embeddings".to_string(),
                ));
            }
            let n_tokens = page.envelope.n_pos;
            let owned_map = validate_transformer_layout(transformer, max_context_length, 0, n_tokens)?;
            let layers = transformer.layers();
            if page.header.n_layers as usize != layers.len() {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MHSP header n_layers ({}) != model layers ({})",
                    page.header.n_layers,
                    layers.len()
                )));
            }
            let expected_gdn_c = page.header.gdn_c()? as u32;
            if page.header.vocab > 0 {
                let vocab_i64 = i64::from(page.header.vocab);
                for &tok in &page.tok_hist {
                    if i64::from(tok) < 0 || i64::from(tok) >= vocab_i64 {
                        return Err(MongrelKVError::Validation(format!(
                            "MHSP tok_hist token id {tok} out of [0, {}) bounds",
                            page.header.vocab
                        )));
                    }
                }
            }
            let mut seen_layers = BTreeSet::new();
            let mut seen_qsa = 0u32;
            let mut seen_gdn = 0u32;
            for layer_state in &page.layers {
                let row = &layer_state.row;
                let layer_idx = usize::from(row.layer_id);
                if layer_idx >= layers.len() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer_id {} out of bounds for {} model layers",
                        row.layer_id,
                        layers.len()
                    )));
                }
                if !seen_layers.insert(row.layer_id) {
                    return Err(MongrelKVError::Validation(format!("duplicate MHSP layer_id {}", row.layer_id)));
                }
                if owned_map[layer_idx].is_none() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer {} targets a KV-sharing layer",
                        row.layer_id
                    )));
                }
                let mixer = layers[layer_idx].mixer.as_ref();
                match row.layer_type {
                    MHSP_LAYER_TYPE_GDN => {
                        let Some(gdn) = layer_state.gdn.as_ref() else {
                            return Err(MongrelKVError::Validation(format!(
                                "MHSP GDN layer {} is missing GDN state payload",
                                row.layer_id
                            )));
                        };
                        if gdn.conv_state.is_none() || gdn.state.is_none() {
                            return Err(MongrelKVError::Validation(format!(
                                "MHSP GDN layer {} is missing required conv_state or recurrent state (partial GDN state rejected fail-closed)",
                                row.layer_id
                            )));
                        }
                        let Some(delta_net) = (mixer as &dyn Any).downcast_ref::<DeltaNet<B>>() else {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP layer {} is GDN but model layer is not DeltaNet",
                                row.layer_id
                            )));
                        };
                        if delta_net.num_groups() != page.header.gdn_nk
                            || delta_net.num_heads() != page.header.gdn_nv
                            || delta_net.head_dim() != page.header.gdn_dk
                            || delta_net.value_head_dim() != page.header.gdn_dv
                            || delta_net.kernel_size() != page.header.gdn_dconv
                            || delta_net.conv_dim() != expected_gdn_c
                        {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP GDN layer {} geometry mismatch: model=(nk={},nv={},dk={},dv={},dconv={},c={}), page=(nk={},nv={},dk={},dv={},dconv={},c={})",
                                row.layer_id,
                                delta_net.num_groups(),
                                delta_net.num_heads(),
                                delta_net.head_dim(),
                                delta_net.value_head_dim(),
                                delta_net.kernel_size(),
                                delta_net.conv_dim(),
                                page.header.gdn_nk,
                                page.header.gdn_nv,
                                page.header.gdn_dk,
                                page.header.gdn_dv,
                                page.header.gdn_dconv,
                                expected_gdn_c,
                            )));
                        }
                        seen_gdn += 1;
                    },
                    MHSP_LAYER_TYPE_QSA => {
                        if layer_state.indexer.is_some() {
                            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                                "MHSP QSA layer {} carries indexer state which uzu-engine does not yet hydrate",
                                row.layer_id
                            )));
                        }
                        if layer_state.k_bytes.is_none() || layer_state.v_bytes.is_none() {
                            return Err(MongrelKVError::Validation(format!(
                                "MHSP QSA layer {} is missing required K/V bytes",
                                row.layer_id
                            )));
                        }
                        let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP layer {} is QSA but model layer is not Attention",
                                row.layer_id
                            )));
                        };
                        if attention.has_indexer() {
                            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                                "model layer {} uses SparseAttention indexer without hydrated indexer state",
                                row.layer_id
                            )));
                        }
                        if attention.has_stacked() {
                            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                                "model layer {} uses stacked KV convolutions unsupported for MHSP hydration",
                                row.layer_id
                            )));
                        }
                        if attention.ring_capacity().is_some() {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP QSA layer {} targets a sliding-window layer",
                                row.layer_id
                            )));
                        }
                        if attention.num_kv_heads() != Some(page.header.n_kv_heads)
                            || attention.head_dim() != page.header.head_dim
                        {
                            return Err(MongrelKVError::GeometryMismatch(format!(
                                "MHSP QSA layer {} KV geometry mismatch: model=({:?}, {}), page=({}, {})",
                                row.layer_id,
                                attention.num_kv_heads(),
                                attention.head_dim(),
                                page.header.n_kv_heads,
                                page.header.head_dim,
                            )));
                        }
                        if let Some(rope) = attention.rope()
                            && n_tokens > rope.max_sequence_length
                        {
                            return Err(MongrelKVError::ContextLengthExceeded {
                                required: n_tokens,
                                limit: rope.max_sequence_length,
                            });
                        }
                        seen_qsa += 1;
                    },
                    other_type => {
                        return Err(MongrelKVError::UnsupportedArchitecture(format!(
                            "unsupported MHSP layer type {other_type} at layer {}",
                            row.layer_id
                        )));
                    },
                }
            }
            if seen_layers.len() != layers.len() || seen_qsa != page.header.n_qsa || seen_gdn != page.header.n_gdn {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MHSP layer counts (total={}, qsa={seen_qsa}, gdn={seen_gdn}) disagree with model/header (total={}, qsa={}, gdn={})",
                    seen_layers.len(),
                    layers.len(),
                    page.header.n_qsa,
                    page.header.n_gdn
                )));
            }
            Ok(())
        },
    }
}

fn stage_mkkv_hydration<B: Backend>(
    transformer: &Transformer<B>,
    state: &TransformerState<B>,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
    page: &MkkvPage,
) -> Result<StagedHydration, MongrelKVError> {
    let pos_offset = verified.pos_offset;
    let n_tokens = page.n_tokens;
    let owned_map = validate_transformer_layout(transformer, max_context_length, pos_offset, n_tokens)?;
    for (idx, stream_ops) in state.stream_ops().iter().enumerate() {
        if stream_ops.has_stateful_ops() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful stream ops (e.g. n-gram injection), unsupported for MongrelKV hydration"
            )));
        }
    }
    let final_context = pos_offset + n_tokens;
    let existing_ctx = state.context_length();
    let (write_offset, slice_start, write_len, is_partial_overlap) = if existing_ctx == pos_offset {
        (pos_offset, 0u32, n_tokens, false)
    } else if existing_ctx > pos_offset && existing_ctx <= final_context {
        let overlap = existing_ctx - pos_offset;
        (existing_ctx, overlap, final_context - existing_ctx, true)
    } else {
        return Err(MongrelKVError::PositionOffsetMismatch {
            expected_pos_offset: pos_offset,
            actual_context_length: existing_ctx,
        });
    };
    let delta_pos = i128::from(pos_offset) - i128::from(verified.captured_token_origin);

    let mut page_layers = BTreeMap::new();
    for layer in &page.layers {
        let lid = u32::from(layer.layer_id);
        if page_layers.insert(lid, layer).is_some() {
            return Err(MongrelKVError::Validation(format!("duplicate MKKV layer_id {lid}")));
        }
    }

    let layers = transformer.layers();
    let states = state.states();
    struct MkkvLayerJob<'a> {
        layer_id: u32,
        state_id: usize,
        num_kv_heads: u32,
        head_dim: u32,
        layout: KVLayout,
        target_dtype: DataType,
        page_layer: &'a MkkvLayer,
        rope_plan: Option<LayerRopePlan>,
    }
    let mut layer_jobs = Vec::with_capacity(page.layers.len());
    let mut skipped_swa = Vec::new();
    let mut matched_page_layers = BTreeSet::new();

    for (layer_idx, state_id_opt) in owned_map.iter().enumerate() {
        let Some(state_id) = *state_id_opt else {
            // KV-sharing layer: fails closed if the page directly targets a shared layer.
            if page_layers.contains_key(&(layer_idx as u32)) {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV page targets layer {layer_idx}, which shares KV cache with another layer"
                )));
            }
            continue;
        };
        let layer_id = layer_idx as u32;
        let mixer = layers[layer_idx].mixer.as_ref();
        let mixer_state = states[state_id].mixer.as_ref();

        if let Some(&page_layer) = page_layers.get(&layer_id) {
            let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV page targets layer {layer_id}, which is not an Attention mixer"
                )));
            };
            let Some(attn_state) = (mixer_state as &dyn Any).downcast_ref::<AttentionState<B>>() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} state is not an AttentionState"
                )));
            };
            if attention.has_indexer() || attn_state.has_indexer() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "layer {layer_id} uses SparseAttention indexer which MKKV cannot populate"
                )));
            }
            if attention.has_stacked() || attn_state.has_stacked_conv() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "layer {layer_id} uses stacked KV convolutions which MKKV cannot populate"
                )));
            }
            let is_model_global = attention.ring_capacity().is_none();
            if page_layer.is_global != is_model_global {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV layer {layer_id} global flag ({}) disagrees with model layer globalness ({is_model_global})",
                    page_layer.is_global
                )));
            }
            if is_partial_overlap && !is_model_global {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: existing_ctx,
                });
            }
            let Some(model_kv_heads) = attention.num_kv_heads() else {
                return Err(MongrelKVError::GeometryMismatch(format!("layer {layer_id} does not own KV heads")));
            };
            if model_kv_heads != u32::from(page.n_kv_heads) {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} n_kv_heads mismatch: model={model_kv_heads}, page={}",
                    page.n_kv_heads
                )));
            }
            if attention.head_dim() != u32::from(page_layer.head_dim) {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} head_dim mismatch: model={}, page={}",
                    attention.head_dim(),
                    page_layer.head_dim
                )));
            }
            if let Some(rope) = attention.rope()
                && final_context > rope.max_sequence_length
            {
                return Err(MongrelKVError::ContextLengthExceeded {
                    required: final_context,
                    limit: rope.max_sequence_length,
                });
            }
            if let Some(cap) = attention.ring_capacity()
                && final_context > cap
            {
                return Err(MongrelKVError::ContextLengthExceeded {
                    required: final_context,
                    limit: cap,
                });
            }
            let cache = attn_state.cache();
            if cache.context_length() != existing_ctx
                || cache.rope_position() != existing_ctx
                || cache.unpopulated_prefix_len() != 0
            {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: cache.context_length(),
                });
            }

            validate_delta_pos_rope(layer_id, page_layer.is_global, attention, verified, delta_pos)?;

            let rope_plan = if delta_pos != 0 {
                let head_dim_usize = attention.head_dim() as usize;
                if let Some(rope_base) = verified.rope_base {
                    let rope_dim = verified
                        .rope_dim
                        .or_else(|| attention.rope().map(|r| r.dim as usize))
                        .unwrap_or(head_dim_usize);
                    Some(LayerRopePlan::Table(PartialRopeDeltaTable::new_with_options(
                        delta_pos,
                        head_dim_usize,
                        rope_dim,
                        rope_base,
                        verified.rope_style,
                        1.0,
                        None,
                    )?))
                } else if let Some(rope) = attention.rope() {
                    let inv_freqs = rope.inverse_frequencies_cpu();
                    let eff_rope_dim = validate_inv_freq_rebase_params(
                        layer_id,
                        head_dim_usize,
                        rope.dim as usize,
                        verified.rope_dim,
                        inv_freqs.len(),
                        verified.rope_style,
                    )?;
                    let n_pairs = eff_rope_dim / 2;
                    let dp = delta_pos as f64;
                    let mut cos_sin = Vec::with_capacity(n_pairs);
                    for &freq in &inv_freqs[..n_pairs] {
                        if !freq.is_finite() {
                            return Err(MongrelKVError::Validation(
                                "layer RoPE inverse frequency is non-finite".to_string(),
                            ));
                        }
                        let (s, c) = (dp * f64::from(freq)).sin_cos();
                        cos_sin.push((c, s));
                    }
                    Some(LayerRopePlan::InvFreqs {
                        style: verified.rope_style,
                        head_dim: head_dim_usize,
                        n_pairs,
                        cos_sin,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            layer_jobs.push(MkkvLayerJob {
                layer_id,
                state_id,
                num_kv_heads: model_kv_heads,
                head_dim: attention.head_dim(),
                layout: attention.kv_layout(),
                target_dtype: target_prepare_dtype(attention.data_type()),
                page_layer,
                rope_plan,
            });
            matched_page_layers.insert(layer_id);
        } else {
            // Unpopulated owned layer: ONLY sliding-window Attention layers may be skipped under CompactSkip.
            let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "MKKV page omits non-Attention recurrent layer {layer_id}"
                )));
            };
            let Some(attn_state) = (mixer_state as &dyn Any).downcast_ref::<AttentionState<B>>() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "layer {layer_id} state is not an AttentionState"
                )));
            };
            let Some(ring_cap) = attention.ring_capacity() else {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "MKKV page omits global (non-SWA) Attention layer {layer_id}"
                )));
            };
            if is_partial_overlap {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: existing_ctx,
                });
            }
            if verified.swa_unpopulated_policy == SwaUnpopulatedPolicy::Reject {
                return Err(MongrelKVError::GeometryMismatch(format!(
                    "SwaUnpopulatedPolicy::Reject forbids unpopulated SWA layer {layer_id}"
                )));
            }
            if attention.has_indexer() || attn_state.has_indexer() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "unpopulated SWA layer {layer_id} has indexer state"
                )));
            }
            if attention.has_stacked() || attn_state.has_stacked_conv() {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "unpopulated SWA layer {layer_id} has stacked KV convolution state"
                )));
            }
            if let Some(rope) = attention.rope()
                && final_context > rope.max_sequence_length
            {
                return Err(MongrelKVError::ContextLengthExceeded {
                    required: final_context,
                    limit: rope.max_sequence_length,
                });
            }
            if pos_offset > 0 && n_tokens < ring_cap {
                return Err(MongrelKVError::Validation(format!(
                    "unpopulated SWA layer {layer_id} with pos_offset={pos_offset} > 0 and n_tokens={n_tokens} < ring_capacity={ring_cap} cannot preserve exact sliding-window eviction distance"
                )));
            }
            let cache = attn_state.cache();
            if cache.context_length() != pos_offset
                || cache.rope_position() != pos_offset
                || cache.unpopulated_prefix_len() != 0
            {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: cache.context_length(),
                });
            }
            skipped_swa.push((layer_id, state_id));
        }
    }

    for &lid in page_layers.keys() {
        if !matched_page_layers.contains(&lid) {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MKKV page layer_id {lid} exceeds model layer count {}",
                layers.len()
            )));
        }
    }

    let build_layer = |job: MkkvLayerJob<'_>| -> Result<StagedAttentionLayer, MongrelKVError> {
        let packed_kv = match job.target_dtype {
            DataType::F32 => StagedPackedKv::F32(fused_dequant_pack_mkkv_layer_slice::<f32>(
                job.page_layer,
                page.quant,
                n_tokens as usize,
                slice_start as usize,
                write_len as usize,
                job.num_kv_heads as usize,
                job.rope_plan.as_ref(),
            )?),
            _ => StagedPackedKv::Bf16(fused_dequant_pack_mkkv_layer_slice::<bf16>(
                job.page_layer,
                page.quant,
                n_tokens as usize,
                slice_start as usize,
                write_len as usize,
                job.num_kv_heads as usize,
                job.rope_plan.as_ref(),
            )?),
        };
        Ok(StagedAttentionLayer {
            layer_id: job.layer_id,
            state_id: job.state_id,
            num_kv_heads: job.num_kv_heads,
            head_dim: job.head_dim,
            layout: job.layout,
            packed_kv,
        })
    };

    #[cfg(not(target_arch = "wasm32"))]
    let staged_attention: Vec<StagedAttentionLayer> =
        layer_jobs.into_par_iter().map(build_layer).collect::<Result<Vec<_>, _>>()?;
    #[cfg(target_arch = "wasm32")]
    let staged_attention: Vec<StagedAttentionLayer> =
        layer_jobs.into_iter().map(build_layer).collect::<Result<Vec<_>, _>>()?;

    Ok(StagedHydration {
        write_offset,
        write_len,
        slice_start,
        page_n_tokens: n_tokens,
        delta_pos,
        attention_layers: staged_attention,
        skipped_swa_layers: skipped_swa,
        deltanet_layers: Vec::new(),
    })
}

fn stage_mhsp_hydration<B: Backend>(
    transformer: &Transformer<B>,
    state: &TransformerState<B>,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    page: &Qwen4StatePage,
) -> Result<StagedHydration, MongrelKVError> {
    if has_per_layer_embedding {
        return Err(MongrelKVError::UnsupportedArchitecture(
            "MHSP hydration is not supported on decoders with per-layer embeddings".to_string(),
        ));
    }
    let n_tokens = page.envelope.n_pos;
    let owned_map = validate_transformer_common(transformer, state, max_context_length, 0, n_tokens)?;
    let layers = transformer.layers();
    let states = state.states();

    if page.header.n_layers as usize != layers.len() {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "MHSP header n_layers ({}) != model layers ({})",
            page.header.n_layers,
            layers.len()
        )));
    }
    let expected_gdn_c = page.header.gdn_c()? as u32;
    let conv_taps =
        page.header
            .gdn_dconv
            .checked_sub(1)
            .ok_or_else(|| MongrelKVError::Validation("MHSP gdn_dconv must be >= 1".to_string()))? as usize;

    if page.header.vocab > 0 {
        let vocab_i64 = i64::from(page.header.vocab);
        for &tok in &page.tok_hist {
            if i64::from(tok) < 0 || i64::from(tok) >= vocab_i64 {
                return Err(MongrelKVError::Validation(format!(
                    "MHSP tok_hist token id {tok} out of [0, {}) bounds",
                    page.header.vocab
                )));
            }
        }
    }

    struct MhspAttnJob<'a> {
        layer_id: u32,
        state_id: usize,
        layout: KVLayout,
        target_dtype: DataType,
        k_bytes: &'a [u8],
        v_bytes: &'a [u8],
    }
    struct MhspDeltaNetJob<'a> {
        layer_id: u32,
        state_id: usize,
        conv_taps_major: &'a [f32],
        ssm_fp32: &'a [f32],
        expected_conv_bytes: usize,
        expected_ssm_bytes: usize,
    }
    let mut attn_jobs = Vec::new();
    let mut deltanet_jobs = Vec::new();
    let mut seen_layers = BTreeSet::new();
    let mut seen_qsa = 0u32;
    let mut seen_gdn = 0u32;

    for layer_state in &page.layers {
        let row = &layer_state.row;
        let layer_idx = usize::from(row.layer_id);
        let layer_id_u32 = u32::from(row.layer_id);
        if layer_idx >= layers.len() {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MHSP layer_id {} out of bounds for {} model layers",
                row.layer_id,
                layers.len()
            )));
        }
        if !seen_layers.insert(row.layer_id) {
            return Err(MongrelKVError::Validation(format!("duplicate MHSP layer_id {}", row.layer_id)));
        }
        let Some(state_id) = owned_map[layer_idx] else {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "MHSP layer {} targets a KV-sharing layer",
                row.layer_id
            )));
        };
        let mixer = layers[layer_idx].mixer.as_ref();
        let mixer_state = states[state_id].mixer.as_ref();

        match row.layer_type {
            MHSP_LAYER_TYPE_GDN => {
                let Some(gdn) = layer_state.gdn.as_ref() else {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP GDN layer {} is missing GDN state payload",
                        row.layer_id
                    )));
                };
                let (Some(conv_taps_major), Some(ssm_fp32)) = (gdn.conv_state.as_ref(), gdn.state.as_ref()) else {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP GDN layer {} is missing required conv_state or recurrent state (partial GDN state rejected fail-closed)",
                        row.layer_id
                    )));
                };
                let Some(delta_net) = (mixer as &dyn Any).downcast_ref::<DeltaNet<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer {} is GDN but model layer is not DeltaNet",
                        row.layer_id
                    )));
                };
                let Some(delta_state) = (mixer_state as &dyn Any).downcast_ref::<DeltaNetState<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "layer {} state is not DeltaNetState",
                        row.layer_id
                    )));
                };
                if delta_state.has_pending_suffix() {
                    return Err(MongrelKVError::Validation(format!(
                        "DeltaNet layer {} has an unaccepted suffix",
                        row.layer_id
                    )));
                }
                if delta_net.num_groups() != page.header.gdn_nk
                    || delta_net.num_heads() != page.header.gdn_nv
                    || delta_net.head_dim() != page.header.gdn_dk
                    || delta_net.value_head_dim() != page.header.gdn_dv
                    || delta_net.kernel_size() != page.header.gdn_dconv
                    || delta_net.conv_dim() != expected_gdn_c
                {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP GDN layer {} geometry mismatch: model=(nk={},nv={},dk={},dv={},dconv={},c={}), \
                         page=(nk={},nv={},dk={},dv={},dconv={},c={})",
                        row.layer_id,
                        delta_net.num_groups(),
                        delta_net.num_heads(),
                        delta_net.head_dim(),
                        delta_net.value_head_dim(),
                        delta_net.kernel_size(),
                        delta_net.conv_dim(),
                        page.header.gdn_nk,
                        page.header.gdn_nv,
                        page.header.gdn_dk,
                        page.header.gdn_dv,
                        page.header.gdn_dconv,
                        expected_gdn_c,
                    )));
                }
                if std::mem::size_of_val(ssm_fp32.as_slice()) != delta_state.ssm_state_bytes() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "DeltaNet layer {} ssm_state byte size mismatch: page={} bytes, state={} bytes",
                        row.layer_id,
                        std::mem::size_of_val(ssm_fp32.as_slice()),
                        delta_state.ssm_state_bytes(),
                    )));
                }
                deltanet_jobs.push(MhspDeltaNetJob {
                    layer_id: layer_id_u32,
                    state_id,
                    conv_taps_major: conv_taps_major.as_slice(),
                    ssm_fp32: ssm_fp32.as_slice(),
                    expected_conv_bytes: delta_state.conv_state_bytes(),
                    expected_ssm_bytes: delta_state.ssm_state_bytes(),
                });
                seen_gdn += 1;
            },
            MHSP_LAYER_TYPE_QSA => {
                if layer_state.indexer.is_some() {
                    return Err(MongrelKVError::UnsupportedArchitecture(format!(
                        "MHSP QSA layer {} carries indexer state which uzu-engine does not yet hydrate",
                        row.layer_id
                    )));
                }
                let (Some(k_bytes), Some(v_bytes)) = (layer_state.k_bytes.as_ref(), layer_state.v_bytes.as_ref())
                else {
                    return Err(MongrelKVError::Validation(format!(
                        "MHSP QSA layer {} is missing required K/V bytes",
                        row.layer_id
                    )));
                };
                let Some(attention) = (mixer as &dyn Any).downcast_ref::<Attention<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP layer {} is QSA but model layer is not Attention",
                        row.layer_id
                    )));
                };
                let Some(attn_state) = (mixer_state as &dyn Any).downcast_ref::<AttentionState<B>>() else {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "layer {} state is not AttentionState",
                        row.layer_id
                    )));
                };
                if attention.has_indexer() || attn_state.has_indexer() {
                    return Err(MongrelKVError::UnsupportedArchitecture(format!(
                        "model layer {} uses SparseAttention indexer without hydrated indexer state",
                        row.layer_id
                    )));
                }
                if attention.has_stacked() || attn_state.has_stacked_conv() {
                    return Err(MongrelKVError::UnsupportedArchitecture(format!(
                        "model layer {} uses stacked KV convolutions unsupported for MHSP hydration",
                        row.layer_id
                    )));
                }
                if attention.ring_capacity().is_some() {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP QSA layer {} targets a sliding-window layer",
                        row.layer_id
                    )));
                }
                if attention.num_kv_heads() != Some(page.header.n_kv_heads)
                    || attention.head_dim() != page.header.head_dim
                {
                    return Err(MongrelKVError::GeometryMismatch(format!(
                        "MHSP QSA layer {} KV geometry mismatch: model=({:?}, {}), page=({}, {})",
                        row.layer_id,
                        attention.num_kv_heads(),
                        attention.head_dim(),
                        page.header.n_kv_heads,
                        page.header.head_dim,
                    )));
                }
                if let Some(rope) = attention.rope()
                    && n_tokens > rope.max_sequence_length
                {
                    return Err(MongrelKVError::ContextLengthExceeded {
                        required: n_tokens,
                        limit: rope.max_sequence_length,
                    });
                }
                let cache = attn_state.cache();
                if cache.context_length() != 0 || cache.rope_position() != 0 || cache.unpopulated_prefix_len() != 0 {
                    return Err(MongrelKVError::PositionOffsetMismatch {
                        expected_pos_offset: 0,
                        actual_context_length: cache.context_length(),
                    });
                }
                attn_jobs.push(MhspAttnJob {
                    layer_id: layer_id_u32,
                    state_id,
                    layout: attention.kv_layout(),
                    target_dtype: target_prepare_dtype(attention.data_type()),
                    k_bytes: k_bytes.as_slice(),
                    v_bytes: v_bytes.as_slice(),
                });
                seen_qsa += 1;
            },
            other_type => {
                return Err(MongrelKVError::UnsupportedArchitecture(format!(
                    "unsupported MHSP layer type {other_type} at layer {}",
                    row.layer_id
                )));
            },
        }
    }

    if seen_layers.len() != layers.len() || seen_qsa != page.header.n_qsa || seen_gdn != page.header.n_gdn {
        return Err(MongrelKVError::GeometryMismatch(format!(
            "MHSP layer counts (total={}, qsa={seen_qsa}, gdn={seen_gdn}) disagree with model/header (total={}, qsa={}, gdn={})",
            seen_layers.len(),
            layers.len(),
            page.header.n_qsa,
            page.header.n_gdn
        )));
    }

    let is_q8_0 = page.header.kv_type.is_q8_0();
    let n_kv_heads = page.header.n_kv_heads;
    let head_dim = page.header.head_dim;
    let build_attn = |job: MhspAttnJob<'_>| -> Result<StagedAttentionLayer, MongrelKVError> {
        let packed_kv = match job.target_dtype {
            DataType::F32 => StagedPackedKv::F32(fused_dequant_pack_hybrid_kv::<f32>(
                job.k_bytes,
                job.v_bytes,
                is_q8_0,
                n_tokens,
                n_kv_heads,
                head_dim,
            )?),
            _ => StagedPackedKv::Bf16(fused_dequant_pack_hybrid_kv::<bf16>(
                job.k_bytes,
                job.v_bytes,
                is_q8_0,
                n_tokens,
                n_kv_heads,
                head_dim,
            )?),
        };
        Ok(StagedAttentionLayer {
            layer_id: job.layer_id,
            state_id: job.state_id,
            num_kv_heads: n_kv_heads,
            head_dim,
            layout: job.layout,
            packed_kv,
        })
    };
    let build_deltanet = |job: MhspDeltaNetJob<'_>| -> Result<StagedDeltaNetLayer, MongrelKVError> {
        let conv_state_cd = transpose_mhsp_conv_state(job.conv_taps_major, conv_taps, expected_gdn_c as usize)?;
        if std::mem::size_of_val(conv_state_cd.as_slice()) != job.expected_conv_bytes {
            return Err(MongrelKVError::GeometryMismatch(format!(
                "DeltaNet layer {} conv_state byte size mismatch",
                job.layer_id
            )));
        }
        if job.ssm_fp32.iter().any(|x| !x.is_finite()) {
            return Err(MongrelKVError::Validation(format!(
                "MHSP GDN layer {} recurrent state contains non-finite FP32 value",
                job.layer_id
            )));
        }
        debug_assert_eq!(std::mem::size_of_val(job.ssm_fp32), job.expected_ssm_bytes);
        Ok(StagedDeltaNetLayer {
            layer_id: job.layer_id,
            state_id: job.state_id,
            conv_state_cd,
            ssm_state_nv_dv_dk: job.ssm_fp32.to_vec(),
        })
    };

    #[cfg(not(target_arch = "wasm32"))]
    let (staged_attention, staged_deltanet) = rayon::join(
        || attn_jobs.into_par_iter().map(build_attn).collect::<Result<Vec<_>, _>>(),
        || deltanet_jobs.into_par_iter().map(build_deltanet).collect::<Result<Vec<_>, _>>(),
    );
    #[cfg(not(target_arch = "wasm32"))]
    let (staged_attention, staged_deltanet) = (staged_attention?, staged_deltanet?);

    #[cfg(target_arch = "wasm32")]
    let staged_attention = attn_jobs.into_iter().map(build_attn).collect::<Result<Vec<_>, _>>()?;
    #[cfg(target_arch = "wasm32")]
    let staged_deltanet = deltanet_jobs.into_iter().map(build_deltanet).collect::<Result<Vec<_>, _>>()?;

    Ok(StagedHydration {
        write_offset: 0,
        write_len: n_tokens,
        slice_start: 0,
        page_n_tokens: n_tokens,
        delta_pos: 0,
        attention_layers: staged_attention,
        skipped_swa_layers: Vec::new(),
        deltanet_layers: staged_deltanet,
    })
}

struct ScrubAttnTarget {
    state_id: usize,
    layout: KVLayout,
    data_type: DataType,
}

/// Best-effort rollback scrub invoked if Phase-2 hydration fails after buffers
/// may have been touched. Preserves `[0..write_offset)` bit-identically (using
/// the hoisted `AttentionPrepareKernel` for any unaligned head inside a shared
/// alignment block and `encode_fill(0)` for aligned tails) and zeroes touched
/// DeltaNet buffers.
#[allow(clippy::too_many_arguments)]
async fn scrub_partial_hydration_buffers<B: Backend>(
    context: &B::Context,
    state: &mut TransformerState<B>,
    caches: Option<&MongrelKVModelCaches<B>>,
    local_kernels: &mut HashMap<PrepareKernelKey, Arc<<B::Kernels as Kernels<B>>::AttentionPrepareKernel>>,
    attn_targets: &[ScrubAttnTarget],
    deltanet_state_ids: &[usize],
    write_offset: u32,
    write_len: u32,
) {
    let Some(target_prefix_len) = write_offset.checked_add(write_len) else {
        return;
    };
    if (write_len == 0 || attn_targets.is_empty()) && deltanet_state_ids.is_empty() {
        return;
    }
    let Ok(mut scrub_cb) = context.create_command_buffer(Some("mongrelkv_error_scrub"), None) else {
        return;
    };

    if write_len > 0 {
        for target in attn_targets {
            let mixer_state = state.states_mut()[target.state_id].mixer.as_mut();
            let Some(attn_state) = (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>() else {
                continue;
            };
            let align = target.layout.key_alignment.max(1);
            if write_offset == 0 {
                let end_code = target.layout.code_bytes(target_prefix_len).min(attn_state.kv.k_codes.size());
                let end_scale = target.layout.scale_bytes(target_prefix_len).min(attn_state.kv.k_scales.size());
                if end_code > 0 {
                    scrub_cb.encode_fill(attn_state.kv.k_codes.as_mut().subrange_mut(0..end_code), 0);
                    scrub_cb.encode_fill(attn_state.kv.v_codes.as_mut().subrange_mut(0..end_code), 0);
                }
                if end_scale > 0 {
                    scrub_cb.encode_fill(attn_state.kv.k_scales.as_mut().subrange_mut(0..end_scale), 0);
                    scrub_cb.encode_fill(attn_state.kv.v_scales.as_mut().subrange_mut(0..end_scale), 0);
                }
            } else {
                let aligned_start = write_offset.next_multiple_of(align).min(target_prefix_len);
                if aligned_start > write_offset {
                    let head_len = aligned_start - write_offset;
                    let row_stride = 2usize
                        .saturating_mul(target.layout.num_kv_heads as usize)
                        .saturating_mul(target.layout.head_dim as usize);
                    let zero_elems = (head_len as usize).saturating_mul(row_stride);
                    let zero_kv = match target.data_type {
                        DataType::F32 => StagedPackedKv::F32(vec![0.0f32; zero_elems]),
                        _ => StagedPackedKv::Bf16(vec![bf16::ZERO; zero_elems]),
                    };
                    let key = PrepareKernelKey {
                        data_type: zero_kv.data_type(),
                        head_dim: target.layout.head_dim,
                        num_kv_heads: target.layout.num_kv_heads,
                        backend_opaque_layout: target.layout.backend_opaque_layout,
                    };
                    if let Ok(kernel) = get_hoisted_prepare_kernel(context, caches, local_kernels, key) {
                        let _ = encode_passthrough_kv_hydrate_with_kernel(
                            kernel.as_ref(),
                            attn_state,
                            &zero_kv,
                            head_len,
                            write_offset,
                            target.layout.num_kv_heads,
                            target.layout.head_dim,
                            &mut scrub_cb,
                        );
                    }
                }
                if target_prefix_len > aligned_start {
                    let start_code = target.layout.code_bytes(aligned_start);
                    let end_code = target.layout.code_bytes(target_prefix_len).min(attn_state.kv.k_codes.size());
                    if end_code > start_code {
                        scrub_cb.encode_fill(attn_state.kv.k_codes.as_mut().subrange_mut(start_code..end_code), 0);
                        scrub_cb.encode_fill(attn_state.kv.v_codes.as_mut().subrange_mut(start_code..end_code), 0);
                    }
                    let start_scale = target.layout.scale_bytes(aligned_start);
                    let end_scale = target.layout.scale_bytes(target_prefix_len).min(attn_state.kv.k_scales.size());
                    if end_scale > start_scale {
                        scrub_cb.encode_fill(attn_state.kv.k_scales.as_mut().subrange_mut(start_scale..end_scale), 0);
                        scrub_cb.encode_fill(attn_state.kv.v_scales.as_mut().subrange_mut(start_scale..end_scale), 0);
                    }
                }
            }
        }
    }

    for &state_id in deltanet_state_ids {
        let mixer_state = state.states_mut()[state_id].mixer.as_mut();
        if let Some(delta_state) = (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>() {
            delta_state.encode_scrub_zero(&mut scrub_cb);
        }
    }

    let _ = scrub_cb.end_encoding().submit().wait_until_completed().await;
}

#[allow(clippy::too_many_arguments)]
async fn try_hydrate_from_gpu_cache<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
    caches: &MongrelKVModelCaches<B>,
) -> Result<Option<MongrelKVHydrationReport>, MongrelKVError> {
    let key = HydratedGpuCacheKey::from_verified(verified);
    let Some(cached) = caches.lookup_gpu_hit(&key) else {
        return Ok(None);
    };

    // Re-validate model compatibility read-only before touching state.
    validate_verified_against_transformer(transformer, has_per_layer_embedding, max_context_length, verified)?;
    for (idx, stream_ops) in state.stream_ops().iter().enumerate() {
        if stream_ops.has_stateful_ops() {
            return Err(MongrelKVError::UnsupportedArchitecture(format!(
                "layer {idx} has stateful stream ops (e.g. n-gram injection), unsupported for MongrelKV hydration"
            )));
        }
    }

    let pos_offset = verified.pos_offset;
    let n_tokens = cached.n_tokens;
    let final_context = pos_offset
        .checked_add(n_tokens)
        .ok_or_else(|| MongrelKVError::Validation("pos_offset + n_tokens overflow".to_string()))?;
    let existing_ctx = state.context_length();
    let (write_offset, slice_start, write_len, is_partial_overlap) = if existing_ctx == pos_offset {
        (pos_offset, 0u32, n_tokens, false)
    } else if existing_ctx > pos_offset
        && existing_ctx <= final_context
        && cached.skipped_swa_layers.is_empty()
        && cached.deltanet_layers.is_empty()
    {
        let overlap = existing_ctx - pos_offset;
        (existing_ctx, overlap, final_context - existing_ctx, true)
    } else {
        return Err(MongrelKVError::PositionOffsetMismatch {
            expected_pos_offset: pos_offset,
            actual_context_length: existing_ctx,
        });
    };

    // Verify per-layer live cursors and GPU-to-GPU opaque block alignment.
    {
        let states = state.states();
        for layer in &cached.attention_layers {
            let Some(attn_state) = (states[layer.state_id].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<B>>()
            else {
                return Ok(None);
            };
            let cache = attn_state.cache();
            if cache.context_length() != existing_ctx
                || cache.rope_position() != existing_ctx
                || cache.unpopulated_prefix_len() != 0
                || attn_state.has_indexer()
                || attn_state.has_stacked_conv()
            {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: cache.context_length(),
                });
            }
            if is_partial_overlap && cache.ring_capacity().is_some() {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: existing_ctx,
                });
            }
            if write_len > 0 {
                let align = layer.layout.key_alignment.max(1);
                let aligned = write_offset.is_multiple_of(align)
                    && slice_start.is_multiple_of(align)
                    && (slice_start + write_len == n_tokens || write_len.is_multiple_of(align));
                if !aligned {
                    // Fall back to sliced CPU staging + hoisted AttentionPrepareKernel.
                    return Ok(None);
                }
            }
        }
        for &(_, state_id) in &cached.skipped_swa_layers {
            let Some(attn_state) = (states[state_id].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<B>>()
            else {
                return Ok(None);
            };
            let cache = attn_state.cache();
            if cache.context_length() != pos_offset
                || cache.rope_position() != pos_offset
                || cache.unpopulated_prefix_len() != 0
            {
                return Err(MongrelKVError::PositionOffsetMismatch {
                    expected_pos_offset: pos_offset,
                    actual_context_length: cache.context_length(),
                });
            }
        }
        for layer in &cached.deltanet_layers {
            let Some(delta_state) = (states[layer.state_id].mixer.as_ref() as &dyn Any).downcast_ref::<DeltaNetState<B>>()
            else {
                return Ok(None);
            };
            if delta_state.has_pending_suffix()
                || delta_state.conv_state_bytes() != layer.conv_state.size()
                || delta_state.ssm_state_bytes() != layer.ssm_state.size()
            {
                return Ok(None);
            }
        }
    }

    let scrub_targets: Vec<ScrubAttnTarget> = cached
        .attention_layers
        .iter()
        .map(|l| ScrubAttnTarget {
            state_id: l.state_id,
            layout: l.layout,
            data_type: l.target_dtype,
        })
        .collect();
    let deltanet_ids: Vec<usize> = cached.deltanet_layers.iter().map(|l| l.state_id).collect();
    let mut local_kernels = HashMap::new();

    if write_len > 0 || !cached.deltanet_layers.is_empty() {
        for (prepared_count, layer) in cached.attention_layers.iter().enumerate() {
            let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
            let attn_state =
                (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
            if let Err(err) = attn_state.prepare(final_context, 0) {
                scrub_partial_hydration_buffers(
                    context,
                    state,
                    Some(caches),
                    &mut local_kernels,
                    &scrub_targets[..prepared_count],
                    &[],
                    write_offset,
                    write_len,
                )
                .await;
                return Err(MongrelKVError::Backend(format!(
                    "failed to prepare AttentionState sparse buffers on GPU cache hit: {err:?}"
                )));
            }
        }

        let mut command_buffer = match context.create_command_buffer(Some("mongrelkv_gpu_cache_hydrate"), None) {
            Ok(cb) => cb,
            Err(err) => {
                return Err(MongrelKVError::Backend(format!(
                    "failed to create GPU cache command buffer: {err:?}"
                )));
            },
        };

        if write_len > 0 {
            for layer in &cached.attention_layers {
                let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
                let attn_state = (mixer_state as &mut dyn Any)
                    .downcast_mut::<AttentionState<B>>()
                    .expect("validated AttentionState");
                let src_code_start = layer.layout.code_bytes(slice_start);
                let src_code_end = layer.layout.code_bytes(slice_start + write_len);
                let dst_code_start = layer.layout.code_bytes(write_offset);
                let dst_code_end = dst_code_start + (src_code_end - src_code_start);
                let src_scale_start = layer.layout.scale_bytes(slice_start);
                let src_scale_end = layer.layout.scale_bytes(slice_start + write_len);
                let dst_scale_start = layer.layout.scale_bytes(write_offset);
                let dst_scale_end = dst_scale_start + (src_scale_end - src_scale_start);

                command_buffer.encode_copy(
                    (&layer.k_codes).subrange(src_code_start..src_code_end),
                    attn_state.kv.k_codes.as_mut().subrange_mut(dst_code_start..dst_code_end),
                );
                command_buffer.encode_copy(
                    (&layer.v_codes).subrange(src_code_start..src_code_end),
                    attn_state.kv.v_codes.as_mut().subrange_mut(dst_code_start..dst_code_end),
                );
                command_buffer.encode_copy(
                    (&layer.k_scales).subrange(src_scale_start..src_scale_end),
                    attn_state.kv.k_scales.as_mut().subrange_mut(dst_scale_start..dst_scale_end),
                );
                command_buffer.encode_copy(
                    (&layer.v_scales).subrange(src_scale_start..src_scale_end),
                    attn_state.kv.v_scales.as_mut().subrange_mut(dst_scale_start..dst_scale_end),
                );
            }
        }
        for layer in &cached.deltanet_layers {
            let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
            let delta_state =
                (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>().expect("validated DeltaNetState");
            delta_state.encode_copy_from_gpu_cache(&layer.conv_state, &layer.ssm_state, &mut command_buffer);
        }

        if let Err(err) = command_buffer.end_encoding().submit().wait_until_completed().await {
            scrub_partial_hydration_buffers(
                context,
                state,
                Some(caches),
                &mut local_kernels,
                &scrub_targets,
                &deltanet_ids,
                write_offset,
                write_len,
            )
            .await;
            return Err(MongrelKVError::Backend(format!(
                "MongrelKV GPU cache hydration command buffer failed: {err:?}"
            )));
        }
    }

    let mut populated_attention_layers = Vec::with_capacity(cached.attention_layers.len());
    for layer in &cached.attention_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        if write_len > 0 {
            attn_state
                .advance_hydrated(write_len)
                .ok_or_else(|| MongrelKVError::Validation("AttentionState context_length overflow".to_string()))?;
        }
        populated_attention_layers.push(layer.layer_id);
    }
    let mut skipped_swa_layers = Vec::with_capacity(cached.skipped_swa_layers.len());
    for &(layer_id, state_id) in &cached.skipped_swa_layers {
        let mixer_state = state.states_mut()[state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated SWA AttentionState");
        attn_state
            .clear_expired_and_advance_unpopulated(write_len)
            .ok_or_else(|| MongrelKVError::Validation("SWA unpopulated prefix overflow".to_string()))?;
        skipped_swa_layers.push(layer_id);
    }
    let mut populated_deltanet_layers = Vec::with_capacity(cached.deltanet_layers.len());
    for layer in &cached.deltanet_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let delta_state =
            (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>().expect("validated DeltaNetState");
        delta_state.mark_hydrated();
        populated_deltanet_layers.push(layer.layer_id);
    }
    if write_len > 0 {
        state
            .advance_context_length(write_len)
            .ok_or_else(|| MongrelKVError::Validation("TransformerState context_length overflow".to_string()))?;
    }

    Ok(Some(MongrelKVHydrationReport {
        format: verified.format,
        page_sha256: verified.page_sha256.clone(),
        isolation_salt: verified.isolation_salt.clone(),
        pos_offset: write_offset,
        n_tokens: write_len,
        delta_pos: cached.delta_pos,
        populated_attention_layers,
        skipped_swa_layers,
        populated_deltanet_layers,
    }))
}

async fn commit_staged_hydration_inner<B: Backend>(
    context: &B::Context,
    state: &mut TransformerState<B>,
    staged: StagedHydration,
    verified: &VerifiedMongrelKVPage,
    caches: Option<&MongrelKVModelCaches<B>>,
    #[cfg(test)] fail_after_encode_for_test: bool,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    // Phase 2a: ensure sparse KV backing pages are mapped for all populated attention layers
    // before encoding commands. Pass `suffix_length = 0` so pages with `n_tokens > 4096`
    // (`ATTENTION_SUFFIX_CAPACITY`) map the full prefix without tripping the suffix-capacity assert.
    let target_prefix_len = staged
        .write_offset
        .checked_add(staged.write_len)
        .ok_or_else(|| MongrelKVError::Validation("write_offset + write_len overflow".to_string()))?;
    let scrub_targets: Vec<ScrubAttnTarget> = staged
        .attention_layers
        .iter()
        .map(|l| ScrubAttnTarget {
            state_id: l.state_id,
            layout: l.layout,
            data_type: l.packed_kv.data_type(),
        })
        .collect();
    let deltanet_ids: Vec<usize> = staged.deltanet_layers.iter().map(|l| l.state_id).collect();
    let mut local_kernels: HashMap<PrepareKernelKey, Arc<<B::Kernels as Kernels<B>>::AttentionPrepareKernel>> =
        HashMap::new();

    // Exact already-covered pure-GQA no-op (0 tokens to write).
    if staged.write_len == 0 && staged.deltanet_layers.is_empty() && staged.skipped_swa_layers.is_empty() {
        return Ok(MongrelKVHydrationReport {
            format: verified.format,
            page_sha256: verified.page_sha256.clone(),
            isolation_salt: verified.isolation_salt.clone(),
            pos_offset: staged.write_offset,
            n_tokens: 0,
            delta_pos: staged.delta_pos,
            populated_attention_layers: staged.attention_layers.iter().map(|l| l.layer_id).collect(),
            skipped_swa_layers: Vec::new(),
            populated_deltanet_layers: Vec::new(),
        });
    }

    for layer in &staged.attention_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        attn_state.prepare(target_prefix_len, 0).map_err(|err| {
            MongrelKVError::Backend(format!("failed to prepare AttentionState sparse buffers: {err:?}"))
        })?;
    }

    // Phase 2b: encode all KV + DeltaNet uploads in one backend command buffer and wait.
    let mut command_buffer = context
        .create_command_buffer(Some("mongrelkv_hydrate"), None)
        .map_err(|err| MongrelKVError::Backend(format!("failed to create command buffer: {err:?}")))?;

    for layer in &staged.attention_layers {
        let key = PrepareKernelKey {
            data_type: layer.packed_kv.data_type(),
            head_dim: layer.head_dim,
            num_kv_heads: layer.num_kv_heads,
            backend_opaque_layout: layer.layout.backend_opaque_layout,
        };
        let prepare_kernel = match get_hoisted_prepare_kernel(context, caches, &mut local_kernels, key) {
            Ok(k) => k,
            Err(err) => {
                drop(command_buffer);
                scrub_partial_hydration_buffers(
                    context,
                    state,
                    caches,
                    &mut local_kernels,
                    &scrub_targets,
                    &deltanet_ids,
                    staged.write_offset,
                    staged.write_len,
                )
                .await;
                return Err(err);
            },
        };
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        if let Err(err) = encode_passthrough_kv_hydrate_with_kernel(
            prepare_kernel.as_ref(),
            attn_state,
            &layer.packed_kv,
            staged.write_len,
            staged.write_offset,
            layer.num_kv_heads,
            layer.head_dim,
            &mut command_buffer,
        ) {
            drop(command_buffer);
            scrub_partial_hydration_buffers(
                context,
                state,
                caches,
                &mut local_kernels,
                &scrub_targets,
                &deltanet_ids,
                staged.write_offset,
                staged.write_len,
            )
            .await;
            return Err(err);
        }
    }

    for layer in &staged.deltanet_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let delta_state =
            (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>().expect("validated DeltaNetState");
        if let Err(err) = delta_state.encode_hydrate(&layer.conv_state_cd, &layer.ssm_state_nv_dv_dk, &mut command_buffer) {
            drop(command_buffer);
            scrub_partial_hydration_buffers(
                context,
                state,
                caches,
                &mut local_kernels,
                &scrub_targets,
                &deltanet_ids,
                staged.write_offset,
                staged.write_len,
            )
            .await;
            return Err(MongrelKVError::Backend(format!("failed to encode DeltaNet hydration: {err:?}")));
        }
    }

    // Best-effort: capture hydrated GPU buffers in the SAME command buffer on aligned full misses.
    let mut pending_gpu_cache: Option<(HydratedGpuCacheKey, CachedGpuHydration<B>)> = None;
    if let Some(model_caches) = caches
        && staged.slice_start == 0
        && staged.write_len == staged.page_n_tokens
        && staged.attention_layers.iter().all(|l| staged.write_offset.is_multiple_of(l.layout.key_alignment.max(1)))
    {
        let mut total_bytes = 0usize;
        let mut fits = true;
        for layer in &staged.attention_layers {
            let layer_bytes = layer
                .layout
                .code_bytes(staged.page_n_tokens)
                .saturating_mul(2)
                .saturating_add(layer.layout.scale_bytes(staged.page_n_tokens).saturating_mul(2));
            total_bytes = total_bytes.saturating_add(layer_bytes);
        }
        for layer in &staged.deltanet_layers {
            total_bytes = total_bytes
                .saturating_add(std::mem::size_of_val(layer.conv_state_cd.as_slice()))
                .saturating_add(std::mem::size_of_val(layer.ssm_state_nv_dv_dk.as_slice()));
        }
        if total_bytes > 0 && total_bytes <= model_caches.max_gpu_cache_bytes() {
            let mut cached_attn = Vec::with_capacity(staged.attention_layers.len());
            for layer in &staged.attention_layers {
                let code_len = layer.layout.code_bytes(staged.page_n_tokens);
                let scale_len = layer.layout.scale_bytes(staged.page_n_tokens);
                let dst_code_start = layer.layout.code_bytes(staged.write_offset);
                let dst_scale_start = layer.layout.scale_bytes(staged.write_offset);
                let alloc = (
                    context.create_buffer_gpu(code_len),
                    context.create_buffer_gpu(code_len),
                    context.create_buffer_gpu(scale_len),
                    context.create_buffer_gpu(scale_len),
                );
                if let (Ok(mut k_codes), Ok(mut v_codes), Ok(mut k_scales), Ok(mut v_scales)) = alloc {
                    let mixer_state = state.states()[layer.state_id].mixer.as_ref();
                    let attn_state = (mixer_state as &dyn Any)
                        .downcast_ref::<AttentionState<B>>()
                        .expect("validated AttentionState");
                    command_buffer.encode_copy(
                        attn_state.kv.k_codes.as_ref().subrange(dst_code_start..dst_code_start + code_len),
                        &mut k_codes,
                    );
                    command_buffer.encode_copy(
                        attn_state.kv.v_codes.as_ref().subrange(dst_code_start..dst_code_start + code_len),
                        &mut v_codes,
                    );
                    command_buffer.encode_copy(
                        attn_state.kv.k_scales.as_ref().subrange(dst_scale_start..dst_scale_start + scale_len),
                        &mut k_scales,
                    );
                    command_buffer.encode_copy(
                        attn_state.kv.v_scales.as_ref().subrange(dst_scale_start..dst_scale_start + scale_len),
                        &mut v_scales,
                    );
                    cached_attn.push(CachedGpuAttentionLayer {
                        layer_id: layer.layer_id,
                        state_id: layer.state_id,
                        layout: layer.layout,
                        target_dtype: layer.packed_kv.data_type(),
                        k_codes,
                        v_codes,
                        k_scales,
                        v_scales,
                    });
                } else {
                    fits = false;
                    break;
                }
            }
            let mut cached_dn = Vec::with_capacity(staged.deltanet_layers.len());
            if fits {
                for layer in &staged.deltanet_layers {
                    let conv_bytes = std::mem::size_of_val(layer.conv_state_cd.as_slice());
                    let ssm_bytes = std::mem::size_of_val(layer.ssm_state_nv_dv_dk.as_slice());
                    if let (Ok(mut conv_buf), Ok(mut ssm_buf)) =
                        (context.create_buffer_gpu(conv_bytes), context.create_buffer_gpu(ssm_bytes))
                    {
                        let mixer_state = state.states()[layer.state_id].mixer.as_ref();
                        let delta_state = (mixer_state as &dyn Any)
                            .downcast_ref::<DeltaNetState<B>>()
                            .expect("validated DeltaNetState");
                        delta_state.encode_copy_to_gpu_cache(&mut conv_buf, &mut ssm_buf, &mut command_buffer);
                        cached_dn.push(CachedGpuDeltaNetLayer {
                            layer_id: layer.layer_id,
                            state_id: layer.state_id,
                            conv_state: conv_buf,
                            ssm_state: ssm_buf,
                        });
                    } else {
                        fits = false;
                        break;
                    }
                }
            }
            if fits {
                pending_gpu_cache = Some((
                    HydratedGpuCacheKey::from_verified(verified),
                    CachedGpuHydration {
                        n_tokens: staged.page_n_tokens,
                        delta_pos: staged.delta_pos,
                        attention_layers: cached_attn,
                        skipped_swa_layers: staged.skipped_swa_layers.clone(),
                        deltanet_layers: cached_dn,
                        total_bytes,
                    },
                ));
            }
        }
    }

    if let Err(err) = command_buffer.end_encoding().submit().wait_until_completed().await {
        scrub_partial_hydration_buffers(
            context,
            state,
            caches,
            &mut local_kernels,
            &scrub_targets,
            &deltanet_ids,
            staged.write_offset,
            staged.write_len,
        )
        .await;
        return Err(MongrelKVError::Backend(format!("MongrelKV hydration command buffer failed: {err:?}")));
    }

    #[cfg(test)]
    if fail_after_encode_for_test {
        scrub_partial_hydration_buffers(
            context,
            state,
            caches,
            &mut local_kernels,
            &scrub_targets,
            &deltanet_ids,
            staged.write_offset,
            staged.write_len,
        )
        .await;
        return Err(MongrelKVError::Backend("injected test failure after hydration upload".to_string()));
    }

    if let (Some(model_caches), Some((cache_key, gpu_entry))) = (caches, pending_gpu_cache) {
        model_caches.insert_gpu_entry(cache_key, Arc::new(gpu_entry));
    }

    // Phase 2c: commit state cursors only AFTER backend execution completes cleanly.
    let mut populated_attention_layers = Vec::with_capacity(staged.attention_layers.len());
    for layer in &staged.attention_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        if staged.write_len > 0 {
            attn_state
                .advance_hydrated(staged.write_len)
                .ok_or_else(|| MongrelKVError::Validation("AttentionState context_length overflow".to_string()))?;
        }
        populated_attention_layers.push(layer.layer_id);
    }

    let mut skipped_swa_layers = Vec::with_capacity(staged.skipped_swa_layers.len());
    for &(layer_id, state_id) in &staged.skipped_swa_layers {
        let mixer_state = state.states_mut()[state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated SWA AttentionState");
        attn_state
            .clear_expired_and_advance_unpopulated(staged.write_len)
            .ok_or_else(|| MongrelKVError::Validation("SWA unpopulated prefix overflow".to_string()))?;
        skipped_swa_layers.push(layer_id);
    }

    let mut populated_deltanet_layers = Vec::with_capacity(staged.deltanet_layers.len());
    for layer in &staged.deltanet_layers {
        let mixer_state = state.states_mut()[layer.state_id].mixer.as_mut();
        let delta_state =
            (mixer_state as &mut dyn Any).downcast_mut::<DeltaNetState<B>>().expect("validated DeltaNetState");
        delta_state.mark_hydrated();
        populated_deltanet_layers.push(layer.layer_id);
    }
    if staged.write_len > 0 {
        state
            .advance_context_length(staged.write_len)
            .ok_or_else(|| MongrelKVError::Validation("TransformerState context_length overflow".to_string()))?;
    }

    Ok(MongrelKVHydrationReport {
        format: verified.format,
        page_sha256: verified.page_sha256.clone(),
        isolation_salt: verified.isolation_salt.clone(),
        pos_offset: staged.write_offset,
        n_tokens: staged.write_len,
        delta_pos: staged.delta_pos,
        populated_attention_layers,
        skipped_swa_layers,
        populated_deltanet_layers,
    })
}

#[allow(clippy::too_many_arguments)]
async fn hydrate_verified_into_transformer_with_caches<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
    caches: Option<&MongrelKVModelCaches<B>>,
    #[cfg(test)] fail_after_encode_for_test: bool,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    #[cfg(test)]
    let allow_gpu_hit = !fail_after_encode_for_test;
    #[cfg(not(test))]
    let allow_gpu_hit = true;

    if allow_gpu_hit
        && let Some(model_caches) = caches
        && let Some(report) = try_hydrate_from_gpu_cache(
            transformer,
            state,
            context,
            has_per_layer_embedding,
            max_context_length,
            verified,
            model_caches,
        )
        .await?
    {
        return Ok(report);
    }

    let staged = match &verified.payload {
        VerifiedMongrelKVPayload::Mkkv(page) | VerifiedMongrelKVPayload::MkkvGenericGlobal(page) => {
            stage_mkkv_hydration(transformer, state, max_context_length, verified, page)?
        },
        VerifiedMongrelKVPayload::Mhsp(page) => {
            stage_mhsp_hydration(transformer, state, has_per_layer_embedding, max_context_length, page)?
        },
    };
    commit_staged_hydration_inner(
        context,
        state,
        staged,
        verified,
        caches,
        #[cfg(test)]
        fail_after_encode_for_test,
    )
    .await
}

/// Atomically hydrate a pre-verified [`VerifiedMongrelKVPage`] into a
/// [`TransformerState`]. If any validation or geometry check fails, `state` is
/// left completely unmodified.
pub async fn hydrate_verified_into_transformer<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    hydrate_verified_into_transformer_with_caches(
        transformer,
        state,
        context,
        has_per_layer_embedding,
        max_context_length,
        verified,
        None,
        #[cfg(test)]
        false,
    )
    .await
}

#[cfg(test)]
pub(crate) async fn hydrate_verified_into_transformer_with_caches_for_test<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
    caches: &MongrelKVModelCaches<B>,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    hydrate_verified_into_transformer_with_caches(
        transformer,
        state,
        context,
        has_per_layer_embedding,
        max_context_length,
        verified,
        Some(caches),
        false,
    )
    .await
}

#[cfg(test)]
pub(crate) async fn hydrate_verified_into_transformer_with_fault_for_test<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    context: &B::Context,
    has_per_layer_embedding: bool,
    max_context_length: Option<u32>,
    verified: &VerifiedMongrelKVPage,
) -> Result<MongrelKVHydrationReport, MongrelKVError> {
    hydrate_verified_into_transformer_with_caches(
        transformer,
        state,
        context,
        has_per_layer_embedding,
        max_context_length,
        verified,
        None,
        true,
    )
    .await
}

/// Rewind a pure-GQA (all owned layers global non-SWA `Attention`, no indexer,
/// no stacked conv, no output conv, no stateful stream ops, no per-layer
/// embedding) [`TransformerState`] back to `target_len <= context_length()`
/// without touching `[0..target_len)` KV contents.
///
/// Returns `Ok(true)` if rewound cleanly, or `Ok(false)` (leaving `state`
/// untouched) if the model is not pure-GQA or `target_len` cannot be rewound.
pub fn rewind_pure_gqa_transformer_state<B: Backend>(
    transformer: &Transformer<B>,
    state: &mut TransformerState<B>,
    has_per_layer_embedding: bool,
    target_len: u32,
) -> Result<bool, MongrelKVError> {
    if has_per_layer_embedding {
        return Ok(false);
    }
    let Some(owned_map) = transformer.owned_layer_state_map() else {
        return Ok(false);
    };
    if target_len > state.context_length() {
        return Ok(false);
    }
    for layer in transformer.layers() {
        if layer.has_output_conv() || layer.has_stateful_stream_ops() {
            return Ok(false);
        }
    }
    for stream_ops in state.stream_ops() {
        if stream_ops.has_stateful_ops() {
            return Ok(false);
        }
    }

    let layers = transformer.layers();
    let states = state.states();
    let mut owned_state_ids = Vec::new();
    for (layer_idx, state_id_opt) in owned_map.iter().enumerate() {
        let Some(state_id) = *state_id_opt else {
            continue;
        };
        let Some(attention) = (layers[layer_idx].mixer.as_ref() as &dyn Any).downcast_ref::<Attention<B>>() else {
            return Ok(false);
        };
        let Some(attn_state) = (states[state_id].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<B>>() else {
            return Ok(false);
        };
        if attention.ring_capacity().is_some()
            || attention.has_indexer()
            || attention.has_stacked()
            || attn_state.has_indexer()
            || attn_state.has_stacked_conv()
        {
            return Ok(false);
        }
        let cache = attn_state.cache();
        if cache.ring_capacity().is_some()
            || cache.unpopulated_prefix_len() != 0
            || cache.context_length() != cache.rope_position()
            || cache.context_length() != state.context_length()
            || target_len > cache.context_length()
        {
            return Ok(false);
        }
        owned_state_ids.push(state_id);
    }
    if owned_state_ids.is_empty() {
        return Ok(false);
    }

    for state_id in owned_state_ids {
        let mixer_state = state.states_mut()[state_id].mixer.as_mut();
        let attn_state =
            (mixer_state as &mut dyn Any).downcast_mut::<AttentionState<B>>().expect("validated AttentionState");
        debug_assert!(attn_state.rewind_pure_gqa_to(target_len));
    }
    state.set_context_length(target_len);
    Ok(true)
}

impl<B: Backend> LanguageModel<B> {
    /// Validate that an already-verified [`VerifiedMongrelKVPage`] matches this
    /// model's layer layout, geometry, RoPE, and context limits without mutating state.
    pub fn validate_verified_mongrelkv(
        &self,
        verified: &VerifiedMongrelKVPage,
        max_context_length_override: Option<u32>,
    ) -> Result<(), MongrelKVError> {
        let max_context_length = max_context_length_override.or_else(|| self.max_context_length());
        validate_verified_against_transformer(
            self.decoder.transformer(),
            self.decoder.has_per_layer_embedding(),
            max_context_length,
            verified,
        )
    }

    /// Load, cryptographically verify, and atomically hydrate a MongrelKV page
    /// into `state`.
    pub async fn hydrate_mongrelkv(
        &self,
        state: &mut LanguageModelState<B>,
        request: &MongrelKVRequest,
        config: &MongrelKVConfig,
    ) -> Result<MongrelKVHydrationReport, MongrelKVError> {
        let verified = load_and_verify_page(request, config)?;
        self.hydrate_verified_mongrelkv(state, &verified).await
    }

    /// Atomically hydrate an already-verified [`VerifiedMongrelKVPage`] into
    /// `state` (zero TOCTOU re-open), reusing hoisted `AttentionPrepareKernel`
    /// instances and bounded GPU hydrated buffers owned by `self`.
    pub async fn hydrate_verified_mongrelkv(
        &self,
        state: &mut LanguageModelState<B>,
        verified: &VerifiedMongrelKVPage,
    ) -> Result<MongrelKVHydrationReport, MongrelKVError> {
        let max_context_length = state.max_context_length().or_else(|| self.max_context_length());
        let report = hydrate_verified_into_transformer_with_caches(
            self.decoder.transformer(),
            state.transformer_state_mut(),
            &self.engine.context,
            self.decoder.has_per_layer_embedding(),
            max_context_length,
            verified,
            Some(&self.mongrelkv_caches),
            #[cfg(test)]
            false,
        )
        .await?;
        state.mark_mongrelkv_hydrated(report.isolation_salt.clone(), report.n_tokens);
        Ok(report)
    }

    /// Rewind a pure-GQA [`LanguageModelState`] back to `target_len` tokens so an
    /// independent query sharing the same hydrated page prefix reuses `[0..target_len)`
    /// KV buffers without resetting or re-hydrating.
    pub fn rewind_pure_gqa_state(
        &self,
        state: &mut LanguageModelState<B>,
        target_len: u32,
    ) -> Result<bool, MongrelKVError> {
        let rewound = rewind_pure_gqa_transformer_state(
            self.decoder.transformer(),
            state.transformer_state_mut(),
            self.decoder.has_per_layer_embedding(),
            target_len,
        )?;
        if rewound {
            state.apply_pure_gqa_rewind(target_len);
        }
        Ok(rewound)
    }
}

#[cfg(test)]
#[path = "../unit/mongrelkv_test.rs"]
mod tests;
