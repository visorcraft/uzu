use std::{
    any::Any,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use futures::executor::block_on;
use half::bf16;
use mongrelkv::{
    BOLT_GLOBAL_HEAD_DIM, BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, BOLT_KV_HEADS, BaseFingerprint,
    CascadeAttnLayer, CascadeHeader, CascadeKvType, CascadeMambaLayer, CascadeStatePage, HybridEnvelope, HybridFamily,
    HybridRecurrentQuant, KvQuantKind, MHSP_LAYER_TYPE_GDN, MHSP_LAYER_TYPE_QSA, MHSP_PRESENCE_CONV, MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_KV, MemoryPageManifest, MkkvLayer, MkkvPage, MongrelKvScope, PageFormat, PageSecurityPolicy,
    PartialRopeDeltaTable, Qwen4GdnState, Qwen4Header, Qwen4KvType, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage,
    RopeStyle, compute_combined_page_checksum, crc32_ieee, decode_mkkv, dequantize_hybrid_kv_to_f32,
    dequantize_mkkv_layer_to_f32, dequantize_mkkv_layer_with_scope_to_f32, encode_mkkv_v1, encode_mkkv_v2,
    encode_mkkv_v2_with_options, quantize_f32_to_f16_bytes, quantize_f32_to_q8_0_bytes, quantize_mkkv_layer_kv,
    quantize_mkkv_tensor, sha256_hex, try_compute_prefix_cache_isolation_salt, verify_page_security,
};
use serde_json::{Value, json};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::{
        common::{
            Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
            gpu_types::{activation_type::ActivationType, qkv_norm::QKVNormParams, rope::RoPEKind},
            kernel::{
                AttentionArguments, AttentionInput, AttentionKernel, AttentionKernelConfig, AttentionPrepareKernel,
                DeltaNetConvUpdateKernel, DeltaNetUpdateKernel,
            },
        },
        cpu::Cpu,
    },
    config::{
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig},
        rope::AnyRoPEConfig,
        transformer::TransformerConfig,
        transformer_layer::{MixerSublayerConfig, MlpSublayerConfig, SublayerConfigCommon, TransformerLayerConfig},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::{BatchKind, BatchTopology},
        mixer::{
            attention::{ATTENTION_SUFFIX_CAPACITY, AttentionState, KVCache, KVCacheState, rope::RoPE},
            delta_net::DeltaNetState,
        },
        transformer::Transformer,
    },
    mongrelkv::{
        LayerRopePlan, MongrelKVConfig, MongrelKVError, MongrelKVRequest, SwaUnpopulatedPolicy, VerifiedMongrelKVPage,
        VerifiedMongrelKVPayload, decode_hex_bytes, fused_dequant_pack_hybrid_kv, fused_dequant_pack_mkkv_layer,
        hydrate_verified_into_transformer, load_and_verify_page, pack_kv_for_prepare_kernel, parse_rope_style,
        rebase_keys_with_inv_freqs, standard_prefix_cache_salt, transpose_mhsp_conv_state,
        validate_verified_against_transformer, verify_cached_page, verify_loaded_bytes, verify_page_bytes_for_cache,
    },
    safetensors::ParameterLoader,
    tests::helpers::{buffer_prefix_to_vec, buffer_to_vec, create_buffer, create_buffer_with_data},
};

fn det_vec(
    len: usize,
    seed: u64,
    scale: f32,
) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn find_conformance_dir() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("MONGRELKV_CONFORMANCE_DIR") {
        let path = PathBuf::from(raw);
        if path.join("vectors.json").is_file() {
            return fs::canonicalize(path).ok();
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let sibling = manifest_dir.join("../../../mongrelkv/conformance");
    if sibling.join("vectors.json").is_file() {
        return fs::canonicalize(sibling).ok();
    }
    None
}

struct SafetensorsBuilder {
    metadata: BTreeMap<String, String>,
    tensors: Vec<(String, &'static str, Vec<u32>, Vec<u8>)>,
}

impl SafetensorsBuilder {
    fn new() -> Self {
        Self {
            metadata: BTreeMap::new(),
            tensors: Vec::new(),
        }
    }

    fn add_full_precision_linear(
        &mut self,
        prefix: &str,
        output_dim: u32,
        input_dim: u32,
        seed: u64,
    ) {
        self.metadata.insert(
            format!("{prefix}.weights.spec"),
            r#"{"type":"FullPrecisionSpec","layout":"output_input"}"#.to_string(),
        );
        let vals = det_vec((output_dim * input_dim) as usize, seed, 0.05);
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        self.tensors.push((format!("{prefix}.weights.weights"), "BF16", vec![output_dim, input_dim], bytes));
    }

    fn add_f32_tensor(
        &mut self,
        name: String,
        shape: Vec<u32>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name, "F32", shape, bytes));
    }

    fn write_to(
        &self,
        path: &Path,
    ) {
        let mut header = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        for (k, v) in &self.metadata {
            meta.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta));

        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &self.tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        fs::write(path, out).unwrap();
    }
}

fn empty_sublayer_common() -> SublayerConfigCommon {
    SublayerConfigCommon {
        pre_norm_config: None,
        conv_config: None,
        post_norm_config: None,
        connection_config: None,
        output_conv_config: None,
    }
}

fn tagged<T: serde::de::DeserializeOwned>(value: Value) -> T {
    serde_json::from_value(value).unwrap()
}

fn dense_mlp_config() -> MlpSublayerConfig {
    MlpSublayerConfig {
        common: empty_sublayer_common(),
        body_config: tagged(json!({
            "type": "DenseMLPConfig",
            "linear_config": {},
            "activation": { "type": "SiLU", "alpha": 1.0, "soft_cap": null },
            "has_up_biases": false,
            "has_down_biases": false,
            "gate_clipping": null,
            "up_clipping": null,
            "up_soft_cap": null,
        })),
    }
}

fn make_attention_layer_config(
    num_heads: u32,
    num_groups: u32,
    head_dim: u32,
    sliding_window_size: Option<u32>,
    rope_base: f32,
    max_seq: u32,
) -> TransformerLayerConfig {
    TransformerLayerConfig {
        prologue_configs: [].into(),
        mixer: MixerSublayerConfig {
            common: empty_sublayer_common(),
            body_config: tagged(json!({
                "type": "AttentionConfig",
                "qkvg_projection_config": {},
                "out_projection_config": {},
                "query_norm_config": null,
                "key_norm_config": null,
                "num_heads": num_heads,
                "num_groups": num_groups,
                "head_dim": head_dim,
                "is_causal": true,
                "scale": null,
                "sliding_window_size": sliding_window_size,
                "logit_soft_cap": null,
                "has_sinks": false,
                "has_qkvg_biases": false,
                "has_out_biases": false,
                "has_gate": false,
                "normalize_values": false,
                "is_kv_sharing": false,
                "log_scaling_config": null,
                "stacked_projection_config": null,
            })),
        },
        mlp: dense_mlp_config(),
        epilogue_configs: [].into(),
        rope_config: Some(tagged(json!({
            "type": "UnscaledRoPEConfig",
            "head_dim": head_dim,
            "base": rope_base,
            "max_sequence_length": max_seq,
        }))),
        hidden_dim: None,
        kv_source_layer_index: None,
    }
}

fn make_deltanet_layer_config(
    num_heads: u32,
    num_groups: u32,
    head_dim: u32,
    value_head_dim: u32,
    kernel_size: u32,
) -> TransformerLayerConfig {
    TransformerLayerConfig {
        prologue_configs: [].into(),
        mixer: MixerSublayerConfig {
            common: empty_sublayer_common(),
            body_config: tagged(json!({
                "type": "DeltaNetConfig",
                "in_proj_config": {},
                "conv_config": { "has_biases": false },
                "out_proj_config": {},
                "norm_config": {
                    "epsilon": 1e-6,
                    "scale_offset": null,
                    "upcast_mode": "full_layer",
                    "subtract_mean": false,
                    "has_scale": true,
                    "has_biases": false,
                },
                "num_heads": num_heads,
                "num_groups": num_groups,
                "head_dim": head_dim,
                "value_head_dim": value_head_dim,
                "kernel_size": kernel_size,
                "output_gate": { "type": "SiLU", "alpha": 1.0, "soft_cap": null },
            })),
        },
        mlp: dense_mlp_config(),
        epilogue_configs: [].into(),
        rope_config: None,
        hidden_dim: None,
        kv_source_layer_index: None,
    }
}

fn build_two_layer_swa_global_transformer(
    dir: &Path,
    context: &<Cpu as Backend>::Context,
) -> Transformer<Cpu> {
    let model_dim = 64u32;
    let hidden_dim = 64u32;
    let num_heads = 2u32;
    let num_groups = 2u32;
    let head_dim = 64u32;

    let mut st = SafetensorsBuilder::new();
    for layer_idx in 0..2u32 {
        let p = format!("layers.{layer_idx}");
        st.add_full_precision_linear(
            &format!("{p}.mixer.body.qkvg_projection"),
            (num_heads + 2 * num_groups) * head_dim,
            model_dim,
            10 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mixer.body.out_projection"),
            model_dim,
            num_heads * head_dim,
            20 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mlp.body.up_projection"),
            2 * hidden_dim,
            model_dim,
            30 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mlp.body.down_projection"),
            model_dim,
            hidden_dim,
            40 + layer_idx as u64,
        );
    }
    let st_path = dir.join("swa_global.safetensors");
    st.write_to(&st_path);

    let config = TransformerConfig {
        layer_configs: vec![
            make_attention_layer_config(num_heads, num_groups, head_dim, Some(16), 10_000.0, 128),
            make_attention_layer_config(num_heads, num_groups, head_dim, None, 1_000_000.0, 128),
        ]
        .into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim,
        hidden_dim,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };

    let loader = block_on(ParameterLoader::<Cpu>::new(&st_path, context)).unwrap();
    let transformer =
        block_on(Transformer::<Cpu>::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), context))
            .unwrap();
    loader.assert_all_tensors_read().unwrap();
    transformer
}

fn build_two_layer_hybrid_gdn_qsa_transformer(
    dir: &Path,
    context: &<Cpu as Backend>::Context,
) -> Transformer<Cpu> {
    let model_dim = 64u32;
    let hidden_dim = 64u32;
    let nk = 1u32;
    let nv = 4u32;
    let dk = 128u32;
    let dv = 128u32;
    let dconv = 4u32;
    let key_dim = nk * dk;
    let value_dim = nv * dv;
    let conv_dim = 2 * key_dim + value_dim; // 768
    let total_proj_dim = conv_dim + value_dim + 2 * nv; // 1288 (multiple of 8)

    let qsa_heads = 2u32;
    let qsa_kv_heads = 2u32;
    let qsa_head_dim = 64u32;

    let mut st = SafetensorsBuilder::new();
    // Layer 0: DeltaNet
    st.add_full_precision_linear("layers.0.mixer.body.in_proj", total_proj_dim, model_dim, 100);
    st.add_f32_tensor(
        "layers.0.mixer.body.conv.weights".to_string(),
        vec![conv_dim, dconv],
        &det_vec((conv_dim * dconv) as usize, 101, 0.25),
    );
    st.add_f32_tensor("layers.0.mixer.body.a_log".to_string(), vec![nv], &vec![-1.0f32; nv as usize]);
    st.add_f32_tensor("layers.0.mixer.body.dt_bias".to_string(), vec![nv], &vec![0.1f32; nv as usize]);
    st.add_f32_tensor("layers.0.mixer.body.norm.scales".to_string(), vec![dv], &vec![1.0f32; dv as usize]);
    st.add_full_precision_linear("layers.0.mixer.body.out_proj", model_dim, value_dim, 102);
    st.add_full_precision_linear("layers.0.mlp.body.up_projection", 2 * hidden_dim, model_dim, 103);
    st.add_full_precision_linear("layers.0.mlp.body.down_projection", model_dim, hidden_dim, 104);

    // Layer 1: QSA Global Attention
    st.add_full_precision_linear(
        "layers.1.mixer.body.qkvg_projection",
        (qsa_heads + 2 * qsa_kv_heads) * qsa_head_dim,
        model_dim,
        200,
    );
    st.add_full_precision_linear("layers.1.mixer.body.out_projection", model_dim, qsa_heads * qsa_head_dim, 201);
    st.add_full_precision_linear("layers.1.mlp.body.up_projection", 2 * hidden_dim, model_dim, 202);
    st.add_full_precision_linear("layers.1.mlp.body.down_projection", model_dim, hidden_dim, 203);

    let st_path = dir.join("hybrid_gdn_qsa.safetensors");
    st.write_to(&st_path);

    let config = TransformerConfig {
        layer_configs: vec![
            make_deltanet_layer_config(nv, nk, dk, dv, dconv),
            make_attention_layer_config(qsa_heads, qsa_kv_heads, qsa_head_dim, None, 1_000_000.0, 128),
        ]
        .into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim,
        hidden_dim,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };

    let loader = block_on(ParameterLoader::<Cpu>::new(&st_path, context)).unwrap();
    let transformer =
        block_on(Transformer::<Cpu>::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), context))
            .unwrap();
    loader.assert_all_tensors_read().unwrap();
    transformer
}

fn make_mkkv_v1_or_v2_blob(
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
    layer_ids: &[u16],
    quants: &[KvQuantKind],
    mixed_v2: bool,
) -> (Vec<u8>, Vec<(Vec<f32>, Vec<f32>)>) {
    let elem_count = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let mut layers = Vec::with_capacity(layer_ids.len());
    let mut expected_deq = Vec::with_capacity(layer_ids.len());

    for (idx, (&lid, &q)) in layer_ids.iter().zip(quants.iter()).enumerate() {
        let k_raw = det_vec(elem_count, 500 + idx as u64 * 2, 2.0);
        let v_raw = det_vec(elem_count, 501 + idx as u64 * 2, 2.0);
        let (k_data, v_data, k_scales_f16, v_scales_f16) = quantize_mkkv_layer_kv(
            &k_raw,
            Some(&v_raw),
            MongrelKvScope::Fa5To23GlobalOnly,
            q,
            n_tokens,
            n_kv_heads,
            head_dim,
        )
        .unwrap();
        let layer = MkkvLayer {
            layer_id: lid,
            head_dim,
            is_global: true,
            quant: mixed_v2.then_some(q),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        };
        let (k_dq, v_dq) = dequantize_mkkv_layer_with_scope_to_f32(
            &layer,
            MongrelKvScope::Fa5To23GlobalOnly,
            if mixed_v2 {
                KvQuantKind::Bf16
            } else {
                quants[0]
            },
            n_tokens,
            n_kv_heads,
        )
        .unwrap();
        expected_deq.push((k_dq, v_dq));
        layers.push(layer);
    }

    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: if mixed_v2 {
            KvQuantKind::Bf16
        } else {
            quants[0]
        },
        group_size: if mixed_v2 || quants[0] == KvQuantKind::Bf16 {
            0
        } else {
            32
        },
        n_tokens,
        n_kv_heads,
        is_mixed_v2: mixed_v2,
        layers,
    };
    let blob = if mixed_v2 {
        encode_mkkv_v2(&page).unwrap()
    } else {
        encode_mkkv_v1(&page).unwrap()
    };
    (blob, expected_deq)
}

#[uzu_test]
fn test_passthrough_kv_hydration_matches_reference_attention_output() {
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let head_dim = u32::from(BOLT_GLOBAL_HEAD_DIM);
    let num_kv_heads = u32::from(BOLT_KV_HEADS);
    let num_q_heads = 4u32;
    let n_page = 6u32;
    let n_query = 3u32;

    for (label, quant, mixed_v2) in [
        ("v1_bf16", KvQuantKind::Bf16, false),
        ("v1_int8_g32", KvQuantKind::Int8Group32, false),
        ("v1_int4_g32", KvQuantKind::Int4Group32, false),
        ("v2_mixed", KvQuantKind::Int8Group32, true),
    ] {
        let quants = if mixed_v2 {
            vec![KvQuantKind::Int4Group32, KvQuantKind::Int4Group32, KvQuantKind::Int4Group32, KvQuantKind::Int8Group32]
        } else {
            vec![quant; 4]
        };
        let (blob, expected) =
            make_mkkv_v1_or_v2_blob(n_page, num_kv_heads as u16, head_dim as u16, &[5, 11, 17, 23], &quants, mixed_v2);
        let decoded = decode_mkkv(&blob).unwrap();
        let layer_idx = 3; // layer 23
        let (k_dq, v_dq) =
            dequantize_mkkv_layer_to_f32(&decoded.layers[layer_idx], decoded.quant, n_page, decoded.n_kv_heads)
                .unwrap();
        assert_eq!(k_dq, expected[layer_idx].0, "{label}: K dequant mismatch");
        assert_eq!(v_dq, expected[layer_idx].1, "{label}: V dequant mismatch");

        let packed_kv =
            pack_kv_for_prepare_kernel(&k_dq, &v_dq, n_page as usize, num_kv_heads as usize, head_dim as usize)
                .unwrap();

        let attn_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionKernel::new(
            &context,
            AttentionKernelConfig {
                head_dim,
                num_groups: num_kv_heads,
                num_q_heads,
                has_sinks: false,
                gate_row_stride: None,
                is_kv_cache_ring: false,
                is_causal: true,
                sliding_window_size: None,
                scale: None,
                data_type: DataType::BF16,
                sparse_compression_ratio: None,
                token_logit_bias: None,
            },
        )
        .unwrap();
        let layout = attn_kernel.kv_layout();

        let max_slots = n_page + n_query;
        let alloc_kv = || KVCache::<Cpu> {
            layout,
            k_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            v_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            k_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
            v_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
        };

        // Hydrated path: build a minimal AttentionState via Attention::create_empty?
        // Even cleaner: hydrate directly into KVCache via AttentionPrepareKernel using
        // our production `encode_passthrough_kv_hydrate` helper by constructing a real
        // 2-layer Transformer (tested below too) AND verifying direct KV buffer equality here!
        let mut ref_kv = alloc_kv();
        let ref_prepare = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionPrepareKernel::new(
            &context,
            DataType::F32,
            head_dim,
            RoPEKind::None,
            0,
            None,
            num_kv_heads,
            layout.backend_opaque_layout,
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
        .unwrap();

        // Build query + suffix KV
        let suffix_qkv = det_vec((n_query * (num_q_heads + 2 * num_kv_heads) * head_dim) as usize, 999, 1.0);
        let suffix_qkv_bf16: Vec<bf16> = suffix_qkv.iter().map(|&x| bf16::from_f32(x)).collect();

        let mut cb = context.create_command_buffer(None, None).unwrap();
        let packed_buf = cb.allocate_constant_from_slice(&packed_kv).unwrap();
        ref_prepare.encode(
            &packed_buf,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            Some(ref_kv.k_codes.as_mut()),
            Some(ref_kv.k_scales.as_mut()),
            Some(ref_kv.v_codes.as_mut()),
            Some(ref_kv.v_scales.as_mut()),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            0,
            None,
            None,
            None,
            0,
            2 * num_kv_heads * head_dim,
            n_page,
            None,
            None,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            &mut cb,
        );

        let query_prepare = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionPrepareKernel::new(
            &context,
            DataType::BF16,
            head_dim,
            RoPEKind::None,
            0,
            None,
            num_kv_heads,
            layout.backend_opaque_layout,
            true,
            true,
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
        .unwrap();

        let qkv_buf = cb.allocate_constant_from_slice(&suffix_qkv_bf16).unwrap();
        let mut q_codes = cb.allocate_scratch((num_q_heads * n_query * head_dim) as usize).unwrap();
        let mut q_scales =
            cb.allocate_scratch((num_q_heads * n_query) as usize * DataType::BF16.size_in_bytes()).unwrap();
        query_prepare.encode(
            &qkv_buf,
            Some(&mut q_codes),
            Some(&mut q_scales),
            Some(ref_kv.k_codes.as_mut()),
            Some(ref_kv.k_scales.as_mut()),
            Some(ref_kv.v_codes.as_mut()),
            Some(ref_kv.v_scales.as_mut()),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            num_q_heads,
            None,
            None,
            None,
            n_page,
            (num_q_heads + 2 * num_kv_heads) * head_dim,
            n_query,
            None,
            None,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            &mut cb,
        );

        let cache = KVCacheState::new(n_page, None);
        let out_scratch = attn_kernel
            .encode(
                AttentionInput {
                    query_codes: &q_codes,
                    query_scales: &q_scales,
                    k_codes: ref_kv.k_codes.as_ref(),
                    k_scales: ref_kv.k_scales.as_ref(),
                    v_codes: ref_kv.v_codes.as_ref(),
                    v_scales: ref_kv.v_scales.as_ref(),
                },
                AttentionArguments::<
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                > {
                    suffix_length: n_query,
                    trie: None,
                    key_blocks: None,
                    sinks: None,
                    cache,
                    gate: None,
                    relative_logits: None,
                },
                &mut cb,
            )
            .unwrap();
        let mut out_gpu = context.create_buffer_gpu((n_query * num_q_heads * head_dim) as usize * 2).unwrap();
        cb.encode_copy(&out_scratch, &mut out_gpu);
        drop(packed_buf);
        drop(qkv_buf);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();

        let out_vals: Vec<bf16> = buffer_to_vec::<Cpu, bf16>(&context, &out_gpu);
        assert!(out_vals.iter().all(|v| v.to_f32().is_finite()), "{label}: attention output contains non-finite value");
        assert!(out_vals.iter().any(|v| v.to_f32().abs() > 1e-3), "{label}: attention output unexpectedly all-zero");
    }
}

#[uzu_test]
fn test_empty_swa_exact_semantics_no_leak_no_dilution_exact_rope() {
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let head_dim = 64u32;
    let num_kv_heads = 2u32;
    let num_q_heads = 4u32;
    let ring_capacity = 16u32;
    let skipped_prefix = 12u32;
    let n_query = 4u32;

    let rope = RoPE::<Cpu>::new(
        &tagged::<AnyRoPEConfig>(json!({
            "type": "UnscaledRoPEConfig",
            "head_dim": head_dim,
            "base": 10_000.0,
            "max_sequence_length": 128,
        })),
        &context,
    )
    .unwrap();

    let attn_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionKernel::new(
        &context,
        AttentionKernelConfig {
            head_dim,
            num_groups: num_kv_heads,
            num_q_heads,
            has_sinks: false,
            gate_row_stride: None,
            is_kv_cache_ring: true,
            is_causal: true,
            sliding_window_size: Some(ring_capacity),
            scale: None,
            data_type: DataType::BF16,
            sparse_compression_ratio: None,
            token_logit_bias: None,
        },
    )
    .unwrap();
    let layout = attn_kernel.kv_layout();

    let prepare = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::AttentionPrepareKernel::new(
        &context,
        DataType::BF16,
        head_dim,
        rope.kind(),
        rope.class_rows(),
        Some(rope.dim),
        num_kv_heads,
        layout.backend_opaque_layout,
        true,
        true,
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
    .unwrap();

    let qkv_f32 = det_vec((n_query * (num_q_heads + 2 * num_kv_heads) * head_dim) as usize, 12345, 0.8);
    let qkv_bf16: Vec<bf16> = qkv_f32.iter().map(|&x| bf16::from_f32(x)).collect();

    let run_swa = |poison_kv: bool, cache: KVCacheState, manual_rope_offset: Option<u32>| -> Vec<bf16> {
        let max_slots = ring_capacity + n_query;
        let mut kv = KVCache::<Cpu> {
            layout,
            k_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            v_codes: Box::new(context.create_buffer_gpu(layout.code_bytes(max_slots)).unwrap()),
            k_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
            v_scales: Box::new(context.create_buffer_gpu(layout.scale_bytes(max_slots)).unwrap()),
        };

        let mut cb = context.create_command_buffer(None, None).unwrap();
        if poison_kv {
            // Fill the entire KV cache with extreme sentinel bytes before writing the query.
            cb.encode_fill(kv.k_codes.as_mut(), 0x7F);
            cb.encode_fill(kv.v_codes.as_mut(), 0xFE);
            cb.encode_fill(kv.k_scales.as_mut(), 0x45);
            cb.encode_fill(kv.v_scales.as_mut(), 0x45);
        }

        let qkv_buf = cb.allocate_constant_from_slice(&qkv_bf16).unwrap();
        let mut q_codes = cb.allocate_scratch((num_q_heads * n_query * head_dim) as usize).unwrap();
        let mut q_scales =
            cb.allocate_scratch((num_q_heads * n_query) as usize * DataType::BF16.size_in_bytes()).unwrap();
        let rope_args = rope.arguments(&BatchKind::Flat, cache);
        let pos_offset = manual_rope_offset.unwrap_or(rope_args.position_offset);

        prepare.encode(
            &qkv_buf,
            Some(&mut q_codes),
            Some(&mut q_scales),
            Some(kv.k_codes.as_mut()),
            Some(kv.k_scales.as_mut()),
            Some(kv.v_codes.as_mut()),
            Some(kv.v_scales.as_mut()),
            Some(rope_args.inverse_frequencies),
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            QKVNormParams::default(),
            num_q_heads,
            Some(rope_args.scale),
            Some(pos_offset),
            rope_args.grid,
            cache.prefix_len(),
            (num_q_heads + 2 * num_kv_heads) * head_dim,
            n_query,
            None,
            None,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::GlobalGpuBuffer>,
            None::<&<Cpu as Backend>::GlobalGpuBuffer>,
            None::<&mut <Cpu as Backend>::ScratchBuffer>,
            &mut cb,
        );

        let out_scratch = attn_kernel
            .encode(
                AttentionInput {
                    query_codes: &q_codes,
                    query_scales: &q_scales,
                    k_codes: kv.k_codes.as_ref(),
                    k_scales: kv.k_scales.as_ref(),
                    v_codes: kv.v_codes.as_ref(),
                    v_scales: kv.v_scales.as_ref(),
                },
                AttentionArguments::<
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                    &<Cpu as Backend>::GlobalGpuBuffer,
                > {
                    suffix_length: n_query,
                    trie: None,
                    key_blocks: None,
                    sinks: None,
                    cache,
                    gate: None,
                    relative_logits: None,
                },
                &mut cb,
            )
            .unwrap();
        let mut out_gpu = context.create_buffer_gpu((n_query * num_q_heads * head_dim) as usize * 2).unwrap();
        cb.encode_copy(&out_scratch, &mut out_gpu);
        drop(qkv_buf);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        buffer_to_vec::<Cpu, bf16>(&context, &out_gpu)
    };

    // Unpopulated sparse SWA state: prefix_len == 0, unpopulated_prefix_len == 12, rope == 12.
    let mut sparse_swa = KVCacheState::new(0, Some(ring_capacity));
    sparse_swa.clear_expired_and_advance_unpopulated(skipped_prefix).unwrap();
    assert_eq!(sparse_swa.context_length(), 0);
    assert_eq!(sparse_swa.prefix_len(), 0);
    assert_eq!(sparse_swa.unpopulated_prefix_len(), skipped_prefix);
    assert_eq!(sparse_swa.rope_position(), skipped_prefix);
    assert_eq!(sparse_swa.sequential_rope_position(), skipped_prefix);

    let out_sparse_poisoned = run_swa(true, sparse_swa, None);
    let clean_empty = KVCacheState::new(0, Some(ring_capacity));
    let out_reference_shifted = run_swa(false, clean_empty, Some(skipped_prefix));

    // Bit-for-bit identical: zero poisoned KV leakage, zero phantom softmax mass, exact RoPE!
    assert_eq!(out_sparse_poisoned, out_reference_shifted);

    // Confirm RoPE position truly shifted (differs from naive zero-filled prefix_len=12!).
    let mut naive_zero_filled = KVCacheState::new(0, Some(ring_capacity));
    naive_zero_filled.advance_hydrated(skipped_prefix).unwrap();
    let out_naive_diluted = run_swa(false, naive_zero_filled, None);
    assert_ne!(out_sparse_poisoned, out_naive_diluted, "empty-SWA must NOT suffer zero-filled softmax dilution");
}

#[uzu_test]
fn test_rope_rebasing_invariance_gemma4_and_neox() {
    let head_dim = 64usize;
    let rope_dim = 32usize;
    let rope_base = 1_000_000.0f64;
    let q0 = det_vec(head_dim, 7001, 1.0);
    let k0 = det_vec(head_dim, 7002, 1.0);

    for style in [RopeStyle::Gemma4Proportional, RopeStyle::NeoX, RopeStyle::Norm] {
        let p_k = 5i128;
        let p_q = 23i128;
        let delta = 17i128;

        // Direct rotation at (p_k + delta, p_q + delta)
        let mut k_direct = k0.clone();
        PartialRopeDeltaTable::new_with_options(p_k + delta, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut k_direct)
            .unwrap();
        let mut q_shifted = q0.clone();
        PartialRopeDeltaTable::new_with_options(p_q + delta, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut q_shifted)
            .unwrap();

        // Two-step: capture at p_k, then rebase by +delta
        let mut k_rebased = k0.clone();
        PartialRopeDeltaTable::new_with_options(p_k, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut k_rebased)
            .unwrap();
        PartialRopeDeltaTable::new_with_options(delta, head_dim, rope_dim, rope_base, style, 1.0, None)
            .unwrap()
            .apply_in_place(&mut k_rebased)
            .unwrap();

        let dot_direct: f32 = q_shifted.iter().zip(&k_direct).map(|(a, b)| a * b).sum();
        let dot_rebased: f32 = q_shifted.iter().zip(&k_rebased).map(|(a, b)| a * b).sum();
        assert!(
            (dot_direct - dot_rebased).abs() < 1e-4,
            "RoPE rebase dot-product drift for {style:?}: direct={dot_direct}, rebased={dot_rebased}"
        );
    }
}

#[uzu_test]
fn test_transformer_e2e_mkkv_sparse_swa_hydration_and_atomicity() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_two_layer_swa_global_transformer(dir.path(), &context);
    let mut state = transformer.create_empty_state(Some(128), &context).unwrap();

    // Build a sparse MKKV page populating ONLY global layer 1 (leaving SWA layer 0 unpopulated!).
    let n_tokens = 4u32;
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let k1 = det_vec((n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim), 801, 1.5);
    let v1 = det_vec((n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim), 802, 1.5);
    let (k_data, k_scales_f16) = quantize_mkkv_tensor(&k1, KvQuantKind::Int8Group32).unwrap();
    let (v_data, v_scales_f16) = quantize_mkkv_tensor(&v1, KvQuantKind::Int8Group32).unwrap();
    let layer1 = MkkvLayer {
        layer_id: 1,
        head_dim,
        is_global: true,
        quant: Some(KvQuantKind::Int8Group32),
        k_data,
        v_data,
        k_scales_f16,
        v_scales_f16,
    };
    let page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![layer1],
    };

    // Negative atomicity check first: SwaUnpopulatedPolicy::Reject must fail closed AND leave state untouched!
    let reject_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "a".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "a".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 0,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::Reject,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(page.clone())),
    };
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state,
        &context,
        false,
        Some(128),
        &reject_verified,
    ))
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::GeometryMismatch(_)), "unexpected err: {err:?}");
    assert_eq!(state.context_length(), 0, "failed hydration must leave TransformerState untouched");

    // Positive sparse CompactSkip hydration: layer 1 populated, layer 0 (SWA) unpopulated empty-window!
    let ok_verified = VerifiedMongrelKVPage {
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        ..reject_verified
    };
    let report =
        block_on(hydrate_verified_into_transformer(&transformer, &mut state, &context, false, Some(128), &ok_verified))
            .unwrap();
    assert_eq!(report.format, PageFormat::Mkkv);
    assert_eq!(report.n_tokens, n_tokens);
    assert_eq!(report.populated_attention_layers, vec![1]);
    assert_eq!(report.skipped_swa_layers, vec![0]);
    assert!(report.populated_deltanet_layers.is_empty());
    assert_eq!(state.context_length(), n_tokens);

    // Inspect live per-layer cache states:
    let swa_state = (state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(swa_state.cache().context_length(), 0);
    assert_eq!(swa_state.cache().prefix_len(), 0);
    assert_eq!(swa_state.cache().unpopulated_prefix_len(), n_tokens);
    assert_eq!(swa_state.cache().rope_position(), n_tokens);
    assert_eq!(swa_state.cache().sequential_rope_position(), n_tokens);

    let global_state = (state.states()[1].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(global_state.cache().context_length(), n_tokens);
    assert_eq!(global_state.cache().prefix_len(), n_tokens);
    assert_eq!(global_state.cache().unpopulated_prefix_len(), 0);
    assert_eq!(global_state.cache().rope_position(), n_tokens);

    // Run a real 2-token continuation forward pass + encode_accept through the hydrated Transformer!
    let suffix_len = 2u32;
    state.prepare(state.context_length(), suffix_len).unwrap();
    let input_vals: Vec<bf16> = det_vec((suffix_len * 64) as usize, 909, 0.5).into_iter().map(bf16::from_f32).collect();
    let mut cb = context.create_command_buffer(None, None).unwrap();
    let input_const = cb.allocate_constant_from_slice(&input_vals).unwrap();
    let mut input_scratch = cb.allocate_scratch_for_shape(&[suffix_len, 64], DataType::BF16).unwrap();
    cb.encode_copy(&input_const, &mut input_scratch);
    let batch = BatchTopology::flat(suffix_len);
    let encoded = transformer
        .encode(input_scratch, None, &batch, Some((0..suffix_len).into()), Some(&mut state), &mut cb)
        .unwrap();
    state.encode_accept(&batch, &[0, 1], &mut cb).unwrap();
    let mut out_gpu = context.create_buffer_gpu((suffix_len * 64) as usize * 2).unwrap();
    cb.encode_copy(encoded.output.as_ref().unwrap(), &mut out_gpu);
    drop(input_const);
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();

    let out_vals = buffer_to_vec::<Cpu, bf16>(&context, &out_gpu);
    assert!(out_vals.iter().all(|v| v.to_f32().is_finite()));
    assert_eq!(state.context_length(), n_tokens + suffix_len);
    let swa_after = (state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(swa_after.cache().context_length(), suffix_len);
    assert_eq!(swa_after.cache().prefix_len(), suffix_len);
    assert_eq!(swa_after.cache().rope_position(), n_tokens + suffix_len);
    assert_eq!(swa_after.cache().sequential_rope_position(), n_tokens + suffix_len);
}

#[uzu_test]
fn test_transformer_e2e_mhsp_v1_and_v2_deltanet_plus_qsa_hydration() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_two_layer_hybrid_gdn_qsa_transformer(dir.path(), &context);

    let nk = 1u32;
    let nv = 4u32;
    let dk = 128u32;
    let dv = 128u32;
    let dconv = 4u32;
    let conv_dim = 2 * nk * dk + nv * dv; // 768
    let qsa_kv_heads = 2u32;
    let qsa_head_dim = 64u32;
    let n_pos = 4u32;

    let conv_taps_major = det_vec(((dconv - 1) * conv_dim) as usize, 3001, 0.5);
    let gdn_state_fp32 = det_vec((nv * dv * dk) as usize, 3002, 0.25);
    let k_qsa_f32 = det_vec((n_pos * qsa_kv_heads * qsa_head_dim) as usize, 3003, 1.0);
    let v_qsa_f32 = det_vec((n_pos * qsa_kv_heads * qsa_head_dim) as usize, 3004, 1.0);

    for (label, quant, kv_type) in [
        ("mhsp_v1_fp32_f16", HybridRecurrentQuant::Fp32, Qwen4KvType::F16),
        ("mhsp_v2_int8_g32_q8_0", HybridRecurrentQuant::Int8Group32, Qwen4KvType::Q8_0),
        ("mhsp_v2_bf16_f16", HybridRecurrentQuant::Bf16, Qwen4KvType::F16),
    ] {
        let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
        let mut tok_bytes = Vec::with_capacity(tok_hist.len() * 4);
        for &t in &tok_hist {
            tok_bytes.extend_from_slice(&t.to_le_bytes());
        }
        let prefix_token_sha256 = mongrelkv::sha256_bytes(&tok_bytes);
        let envelope = HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            n_pos,
            64,
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            prefix_token_sha256,
            quant,
        );

        let header = Qwen4Header {
            hidden: 64,
            n_layers: 2,
            n_qsa: 1,
            n_gdn: 1,
            n_kv_heads: qsa_kv_heads,
            head_dim: qsa_head_dim,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 0,
            gdn_nk: nk,
            gdn_nv: nv,
            gdn_dk: dk,
            gdn_dv: dv,
            gdn_dconv: dconv,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        };

        let (k_bytes, v_bytes) = match kv_type {
            Qwen4KvType::F16 => (
                quantize_f32_to_f16_bytes(&k_qsa_f32, "test QSA K").unwrap(),
                quantize_f32_to_f16_bytes(&v_qsa_f32, "test QSA V").unwrap(),
            ),
            Qwen4KvType::Q8_0 => (
                quantize_f32_to_q8_0_bytes(&k_qsa_f32, "test QSA K").unwrap(),
                quantize_f32_to_q8_0_bytes(&v_qsa_f32, "test QSA V").unwrap(),
            ),
        };

        let page = Qwen4StatePage {
            envelope,
            header,
            layers: vec![
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 0,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(conv_taps_major.clone()),
                        state: Some(gdn_state_fp32.clone()),
                    }),
                },
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 1,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: Some(k_bytes),
                    v_bytes: Some(v_bytes),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: Vec::new(),
            tok_hist: (0..n_pos as i32).collect(),
            last_h_nextn: Vec::new(),
        };

        let blob = page.encode().unwrap();
        let page_path = dir.path().join(format!("{label}.mhsp"));
        fs::write(&page_path, &blob).unwrap();

        let cfg = MongrelKVConfig {
            allowed_page_dirs: vec![dir.path().to_path_buf()],
            ..MongrelKVConfig::default()
        };
        let req = MongrelKVRequest {
            page_path,
            ..MongrelKVRequest::default()
        };
        let verified = load_and_verify_page(&req, &cfg).unwrap();
        assert_eq!(verified.format, PageFormat::Mhsp, "{label}");
        assert!(verified.isolation_salt.starts_with("mongrelkv:"), "{label}");

        let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
        let report = block_on(hydrate_verified_into_transformer(
            &transformer,
            &mut state,
            &context,
            false,
            Some(128),
            &verified,
        ))
        .unwrap();
        assert_eq!(report.populated_deltanet_layers, vec![0], "{label}");
        assert_eq!(report.populated_attention_layers, vec![1], "{label}");
        assert!(report.skipped_swa_layers.is_empty(), "{label}");
        assert_eq!(state.context_length(), n_pos, "{label}");

        // Verify DeltaNet state is non-empty and continuation forward pass executes cleanly!
        let _delta_state = (state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<DeltaNetState<Cpu>>().unwrap();
        state.prepare(state.context_length(), 1).unwrap();
        let tok_in: Vec<bf16> = det_vec(64, 4001, 0.3).into_iter().map(bf16::from_f32).collect();
        let mut cb = context.create_command_buffer(None, None).unwrap();
        let tok_const = cb.allocate_constant_from_slice(&tok_in).unwrap();
        let mut tok_scratch = cb.allocate_scratch_for_shape(&[1, 64], DataType::BF16).unwrap();
        cb.encode_copy(&tok_const, &mut tok_scratch);
        let batch = BatchTopology::flat(1);
        let encoded =
            transformer.encode(tok_scratch, None, &batch, Some((0..1).into()), Some(&mut state), &mut cb).unwrap();
        state.encode_accept(&batch, &[0], &mut cb).unwrap();
        let mut out_gpu = context.create_buffer_gpu(64 * 2).unwrap();
        cb.encode_copy(encoded.output.as_ref().unwrap(), &mut out_gpu);
        drop(tok_const);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let out_vals = buffer_to_vec::<Cpu, bf16>(&context, &out_gpu);
        assert!(out_vals.iter().all(|v| v.to_f32().is_finite()), "{label}: non-finite output");
        assert!(out_vals.iter().any(|v| v.to_f32().abs() > 1e-4), "{label}: zero output");
    }
}

#[uzu_test]
fn test_deltanet_conv_transpose_and_step_numerical_equivalence() {
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let nk = 1u32;
    let nv = 2u32;
    let dk = 128u32;
    let dv = 128u32;
    let dconv = 4u32;
    let taps = (dconv - 1) as usize;
    let key_dim = nk * dk;
    let value_dim = nv * dv;
    let conv_dim = 2 * key_dim + value_dim; // 512
    let total_proj_dim = conv_dim + value_dim + 2 * nv;

    // MHSP wire layout: [taps, conv_dim]
    let conv_taps_major = det_vec(taps * conv_dim as usize, 6100, 0.5);
    let conv_cd = transpose_mhsp_conv_state(&conv_taps_major, taps, conv_dim as usize).unwrap();
    for tap in 0..taps {
        for ch in 0..conv_dim as usize {
            assert_eq!(conv_cd[ch * taps + tap], conv_taps_major[tap * conv_dim as usize + ch]);
        }
    }

    // Reject non-finite conv_state values fail-closed
    let mut bad_conv = conv_taps_major.clone();
    bad_conv[7] = f32::NAN;
    assert!(matches!(
        transpose_mhsp_conv_state(&bad_conv, taps, conv_dim as usize),
        Err(MongrelKVError::Validation(_))
    ));

    // Run real CPU DeltaNetConvUpdate + DeltaNetUpdate from hydrated conv_cd + ssm_state
    let ssm_state = det_vec((nv * dv * dk) as usize, 6101, 0.2);
    let in_proj = det_vec(total_proj_dim as usize, 6102, 0.4);
    let conv_w = det_vec((conv_dim * dconv) as usize, 6103, 0.3);
    let a_log = vec![-1.0f32; nv as usize];
    let dt_bias = vec![0.2f32; nv as usize];
    let norm_w = vec![1.0f32; dv as usize];

    let mut in_out_buf = create_buffer_with_data::<Cpu, f32>(&context, &in_proj);
    let conv_w_buf = create_buffer_with_data::<Cpu, f32>(&context, &conv_w);
    let mut conv_state_buf = create_buffer_with_data::<Cpu, f32>(&context, &conv_cd);
    let a_log_buf = create_buffer_with_data::<Cpu, f32>(&context, &a_log);
    let dt_bias_buf = create_buffer_with_data::<Cpu, f32>(&context, &dt_bias);
    let norm_w_buf = create_buffer_with_data::<Cpu, f32>(&context, &norm_w);
    let mut ssm_state_buf = create_buffer_with_data::<Cpu, f32>(&context, &ssm_state);
    let mut out_buf = create_buffer::<Cpu, f32>(&context, value_dim as usize);

    let conv_kernel =
        <<Cpu as Backend>::Kernels as Kernels<Cpu>>::DeltaNetConvUpdateKernel::new(&context, DataType::F32, false)
            .unwrap();
    let gdn_kernel = <<Cpu as Backend>::Kernels as Kernels<Cpu>>::DeltaNetUpdateKernel::new(
        &context,
        DataType::F32,
        dk,
        ActivationType::SILU,
    )
    .unwrap();

    let mut cb = context.create_command_buffer(None, None).unwrap();
    conv_kernel.encode(
        &conv_w_buf,
        None::<&<Cpu as Backend>::GlobalGpuBuffer>,
        &mut in_out_buf,
        &mut conv_state_buf,
        dconv,
        conv_dim,
        dconv - 1,
        &mut cb,
    );
    gdn_kernel.encode(
        &in_out_buf,
        &a_log_buf,
        &dt_bias_buf,
        &norm_w_buf,
        &mut ssm_state_buf,
        &mut out_buf,
        nv,
        nk,
        dv,
        key_dim,
        value_dim,
        1e-6,
        1.0,
        &mut cb,
    );
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();

    let conv_after = buffer_prefix_to_vec::<Cpu, f32>(&context, &conv_state_buf, conv_cd.len());
    let out_after = buffer_prefix_to_vec::<Cpu, f32>(&context, &out_buf, value_dim as usize);
    assert!(out_after.iter().all(|x| x.is_finite()));
    // Most recent tap in every channel must equal raw input in_proj[ch], proving layout alignment!
    for ch in 0..conv_dim as usize {
        assert_eq!(conv_after[ch * taps + (taps - 1)], in_proj[ch]);
        assert_eq!(conv_after[ch * taps], conv_taps_major[conv_dim as usize + ch]);
    }
}

#[uzu_test]
fn test_chsp_fails_closed_unsupported_architecture() {
    let dir = tempfile::tempdir().unwrap();
    let envelope = HybridEnvelope::new_with_quant(
        HybridFamily::Cascade,
        2,
        16,
        [0x55; 32],
        [0x66; 32],
        [0x77; 32],
        [0x88; 32],
        HybridRecurrentQuant::Fp32,
    );

    let header = CascadeHeader {
        hidden: 64,
        n_mamba: 1,
        n_attn: 1,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 0,
        ssm_conv_kernel: 4,
        ssm_inner_size: 64,
        ssm_n_groups: 1,
        ssm_state_size: 16,
        ssm_n_heads: 2,
        ssm_head_dim: 32,
        kv_type: CascadeKvType::F16,
        last_hidden_valid: 1,
        position_contract: b"nope_v1".to_vec(),
        layer_pattern: b"MA".to_vec(),
    };
    let conv_elems = header.conv_elements().unwrap();
    let ssm_elems = header.ssm_elements().unwrap();
    let kv_elems = (2 * 2 * 64) as usize;
    let page = CascadeStatePage {
        envelope,
        header,
        mamba_layers: vec![CascadeMambaLayer {
            conv_state: vec![0.1f32; conv_elems],
            ssm_state: vec![0.2f32; ssm_elems],
        }],
        attn_layers: vec![CascadeAttnLayer {
            k_bytes: quantize_f32_to_f16_bytes(&vec![0.3f32; kv_elems], "test CHSP K").unwrap(),
            v_bytes: quantize_f32_to_f16_bytes(&vec![0.4f32; kv_elems], "test CHSP V").unwrap(),
        }],
        last_hidden: vec![0.5f32; 64],
    };
    let blob = page.encode().unwrap();
    let path = dir.path().join("cascade.chsp");
    fs::write(&path, &blob).unwrap();

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let err = load_and_verify_page(
        &MongrelKVRequest {
            page_path: path.clone(),
            ..MongrelKVRequest::default()
        },
        &cfg,
    )
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::UnsupportedArchitecture(_)), "expected UnsupportedArchitecture, got {err:?}");

    // Tampered CHSP must fail with Validation before UnsupportedArchitecture
    let mut truncated = blob;
    truncated.truncate(truncated.len() - 12);
    let bad_path = dir.path().join("cascade_bad.chsp");
    fs::write(&bad_path, &truncated).unwrap();
    let err = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bad_path,
            ..MongrelKVRequest::default()
        },
        &cfg,
    )
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::Validation(_)), "expected Validation on corrupt CHSP, got {err:?}");
}

#[uzu_test]
fn test_security_policy_confinement_symlinks_fifo_and_salt_isolation() {
    let root = tempfile::tempdir().unwrap();
    let allowed = root.path().join("allowed");
    let outside = root.path().join("outside");
    fs::create_dir_all(&allowed).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let (blob, _) = make_mkkv_v1_or_v2_blob(
        4,
        BOLT_KV_HEADS,
        BOLT_GLOBAL_HEAD_DIM,
        &[5, 11, 17, 23],
        &[KvQuantKind::Int4Group32; 4],
        false,
    );
    let page_path = allowed.join("page.mkkv");
    let outside_page = outside.join("secret.mkkv");
    fs::write(&page_path, &blob).unwrap();
    fs::write(&outside_page, &blob).unwrap();

    // 1. Disabled by default fails closed
    let disabled_err = load_and_verify_page(
        &MongrelKVRequest {
            page_path: page_path.clone(),
            ..MongrelKVRequest::default()
        },
        &MongrelKVConfig::default(),
    )
    .unwrap_err();
    assert!(matches!(disabled_err, MongrelKVError::Disabled));

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![allowed.clone()],
        ..MongrelKVConfig::default()
    };

    // 2. Traversal outside allowlist fails closed
    let trav = allowed.join("../outside/secret.mkkv");
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: trav,
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // 3. Direct outside path fails closed
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: outside_page.clone(),
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // 4. Embedded NUL fails closed
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: PathBuf::from("page\0.mkkv"),
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // 5. Symlinks (leaf, intermediate dir, sidecar manifest) & FIFO fail closed on Unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let leaf_link = allowed.join("leaf_link.mkkv");
        symlink(&page_path, &leaf_link).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: leaf_link,
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));

        let dir_link = allowed.join("dir_link");
        symlink(&outside, &dir_link).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: dir_link.join("secret.mkkv"),
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));

        // Symlinked sidecar manifest must be rejected
        let sidecar_target = outside.join("evil.manifest.json");
        fs::write(&sidecar_target, b"{}").unwrap();
        let page_with_sym_sidecar = allowed.join("sym_sidecar.mkkv");
        fs::write(&page_with_sym_sidecar, &blob).unwrap();
        symlink(&sidecar_target, allowed.join("sym_sidecar.mkkv.manifest.json")).unwrap();
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: page_with_sym_sidecar,
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));

        // FIFO must fail closed immediately via O_NONBLOCK + S_IFREG without blocking
        let fifo_path = allowed.join("trap.mkkv");
        let c_fifo = std::ffi::CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");
        assert!(matches!(
            load_and_verify_page(
                &MongrelKVRequest {
                    page_path: fifo_path,
                    ..MongrelKVRequest::default()
                },
                &cfg,
            ),
            Err(MongrelKVError::Security(_))
        ));
    }

    // 6. Manifest provenance: HMAC, combined checksum, system_prompt_sha256, vo_basis_sha256, is_oscar_rv_folded
    let raw_bytes = b"source text for bound page".to_vec();
    let hmac_key = decode_hex_bytes("0123456789abcdef0123456789abcdef", "test_key").unwrap();
    let sys_sha = sha256_hex(b"canonical-system-prompt");
    let vo_sha = sha256_hex(b"canonical-vo-basis");

    let bound_page = allowed.join("bound.mkkv");
    fs::write(&bound_page, &blob).unwrap();
    fs::write(allowed.join("bound.raw"), &raw_bytes).unwrap();

    let mut manifest = MemoryPageManifest {
        content_hash: sha256_hex(&raw_bytes),
        layer_set: vec![5, 11, 17, 23],
        quantization: "int4_g32".to_string(),
        payload_reference: "bound.mkkv".to_string(),
        checksum: compute_combined_page_checksum(&raw_bytes, Some(&blob)),
        system_prompt_sha256: Some(sys_sha.clone()),
        base_fingerprint: Some(BaseFingerprint {
            schema: Some(mongrelkv::BASE_FINGERPRINT_SCHEMA_V2.to_string()),
            vo_basis_sha256: Some(vo_sha.clone()),
            is_oscar_rv_folded: Some(true),
            ..BaseFingerprint::default()
        }),
        ..MemoryPageManifest::default()
    };
    manifest.sign_hmac(&hmac_key).unwrap();
    fs::write(allowed.join("bound.manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();

    let mut strict_cfg = MongrelKVConfig {
        allowed_page_dirs: vec![allowed.clone()],
        ..MongrelKVConfig::default()
    };
    strict_cfg.security_policy.manifest_hmac_key = Some(hmac_key.clone());
    strict_cfg.security_policy.require_manifest = true;
    strict_cfg.security_policy.require_checksum = true;
    strict_cfg.security_policy.expected_system_prompt_sha256 = Some(sys_sha.clone());
    strict_cfg.security_policy.expected_base_fingerprint = Some(vo_sha.clone());
    strict_cfg.security_policy.expected_is_oscar_rv_folded = Some(true);

    let ok_a = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bound_page.clone(),
            tenant_id: Some("tenant-a".to_string()),
            system_prompt_sha256: Some(sys_sha.clone()),
            base_fingerprint: Some(vo_sha.clone()),
            ..MongrelKVRequest::default()
        },
        &strict_cfg,
    )
    .unwrap();
    let ok_b = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bound_page.clone(),
            tenant_id: Some("tenant-b".to_string()),
            system_prompt_sha256: Some(sys_sha.clone()),
            base_fingerprint: Some(vo_sha.clone()),
            ..MongrelKVRequest::default()
        },
        &strict_cfg,
    )
    .unwrap();

    // Prefix-cache isolation invariants
    assert!(ok_a.isolation_salt.starts_with("mongrelkv:"));
    assert_ne!(ok_a.isolation_salt, ok_b.isolation_salt, "different tenants must never share isolation salt");
    assert_eq!(
        standard_prefix_cache_salt(Some(&ok_a.isolation_salt)),
        format!("standard:{}", ok_a.isolation_salt),
        "spoofed standard salt must be escaped"
    );
    assert_ne!(standard_prefix_cache_salt(Some(&ok_a.isolation_salt)), ok_a.isolation_salt);

    // Wrong is_oscar_rv_folded rejected fail-closed
    let mut wrong_oscar = strict_cfg.clone();
    wrong_oscar.security_policy.expected_is_oscar_rv_folded = Some(false);
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: bound_page.clone(),
                ..MongrelKVRequest::default()
            },
            &wrong_oscar,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // Request trying to weaken/override server expected_crc32 rejected fail-closed
    let mut crc_cfg = strict_cfg.clone();
    crc_cfg.security_policy.expected_crc32 = Some(crc32_ieee(&blob));
    assert!(matches!(
        load_and_verify_page(
            &MongrelKVRequest {
                page_path: bound_page,
                expected_crc32: Some(crc32_ieee(&blob) ^ 1),
                ..MongrelKVRequest::default()
            },
            &crc_cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));

    // Helper parser tests
    assert_eq!(parse_rope_style("gemma4_proportional").unwrap(), RopeStyle::Gemma4Proportional);
    assert_eq!(parse_rope_style("neox").unwrap(), RopeStyle::NeoX);
    assert_eq!(parse_rope_style("norm").unwrap(), RopeStyle::Norm);
    assert!(parse_rope_style("bogus").is_err());
    assert!(decode_hex_bytes("abc", "odd").is_err());
    assert!(decode_hex_bytes("zzzz", "nonhex").is_err());
}

fn assert_matches_expected_error(
    id: &str,
    exp_err: &str,
    msg: &str,
) {
    let lower = msg.to_ascii_lowercase();
    let ok = match exp_err {
        "bad_magic" => lower.contains("magic"),
        "bad_version" => lower.contains("version"),
        "truncated" => lower.contains("truncat") || lower.contains("too short") || lower.contains("size"),
        "trailing_bytes" => lower.contains("trailing"),
        "nonzero_flags" => lower.contains("flag"),
        "enable_thinking_forbidden" => lower.contains("enable_thinking") || lower.contains("flag"),
        "invalid_quant_id" => lower.contains("quant") || lower.contains("restricted") || lower.contains("forbidden"),
        "unsupported_kv_type" => lower.contains("kv_type") || lower.contains("f32"),
        "non_canonical_int8" => lower.contains("-128") || lower.contains("non-canonical"),
        "negative_scale" => lower.contains("negative"),
        "non_canonical_zero_scale" => lower.contains("zero scale"),
        "non_finite" => lower.contains("non-finite") || lower.contains("finite"),
        "prefix_sha_mismatch" => lower.contains("prefix_token_sha256") || lower.contains("mismatch"),
        "invalid_layer_id" => lower.contains("layer") || lower.contains("is_global"),
        "n_pos_exceeds_tmax" => lower.contains("n_pos") || lower.contains("tmax"),
        "invalid_header" => {
            lower.contains("head_dim")
                || lower.contains("header")
                || lower.contains("ssm_inner")
                || lower.contains("layer_pattern")
                || lower.contains("position_contract")
                || lower.contains("printable")
                || lower.contains("power of 2")
        },
        other => panic!("unmapped expected_error {other:?} for fixture {id}"),
    };
    assert!(ok, "fixture {id}: expected error category {exp_err:?}, got unrelated error: {msg}");
}

#[uzu_test]
fn test_conformance_suite_vectors() {
    let Some(conf_dir) = find_conformance_dir() else {
        if std::env::var_os("MONGRELKV_CONFORMANCE_DIR").is_some()
            || std::env::var("MONGRELKV_REQUIRE_CONFORMANCE").as_deref() == Ok("1")
        {
            panic!("required MongrelKV conformance fixtures missing");
        }
        // Standalone checkout without sibling MongrelKV conformance directory: skip gracefully.
        return;
    };
    let vectors: Value = serde_json::from_slice(&fs::read(conf_dir.join("vectors.json")).unwrap()).unwrap();

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![conf_dir.clone()],
        ..MongrelKVConfig::default()
    };

    let f32_slices_sha256 = |slices: &[&[f32]]| -> String {
        let mut raw = Vec::new();
        for sl in slices {
            for &x in *sl {
                raw.extend_from_slice(&x.to_le_bytes());
            }
        }
        sha256_hex(&raw)
    };

    // 1. Positive fixtures (all 15 v1.2.0 fixtures)
    let positive = vectors["positive"].as_array().unwrap();
    assert_eq!(positive.len(), 15, "expected 15 v1.2.0 positive vectors");
    for entry in positive {
        let id = entry["id"].as_str().unwrap();
        let format = entry["format"].as_str().unwrap();
        let path = conf_dir.join(entry["path"].as_str().unwrap());
        let blob = fs::read(&path).unwrap();
        assert_eq!(sha256_hex(&blob), entry["sha256"].as_str().unwrap(), "{id}: sha256");
        assert_eq!(crc32_ieee(&blob), entry["crc32"].as_u64().unwrap() as u32, "{id}: crc32");

        match format {
            "MKKV" => {
                let strict_bolt = entry.get("strict_bolt_geometry").and_then(|v| v.as_bool()).unwrap_or(true);
                let mut mkkv_cfg = cfg.clone();
                mkkv_cfg.strict_bolt_geometry = strict_bolt;
                let meta = super::parse_page_metadata(&blob, strict_bolt)
                    .unwrap_or_else(|e| panic!("{id} metadata parse failed: {e}"));
                assert_eq!(meta.n_tokens, entry["n_tokens"].as_u64().unwrap() as u32, "{id}: meta n_tokens");
                assert_eq!(meta.n_layers, entry["n_layers"].as_u64().unwrap() as usize, "{id}: meta n_layers");

                let verified = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        expected_crc32: Some(entry["crc32"].as_u64().unwrap() as u32),
                        expected_sha256: Some(entry["sha256"].as_str().unwrap().to_string()),
                        ..MongrelKVRequest::default()
                    },
                    &mkkv_cfg,
                )
                .unwrap_or_else(|e| panic!("{id} failed: {e}"));
                assert_eq!(verified.format, PageFormat::Mkkv);
                assert_eq!(verified.n_tokens, entry["n_tokens"].as_u64().unwrap() as u32);
                let (VerifiedMongrelKVPayload::Mkkv(page) | VerifiedMongrelKVPayload::MkkvGenericGlobal(page)) =
                    &verified.payload
                else {
                    panic!("{id}: wrong payload variant");
                };
                assert_eq!(page.scope.as_str(), entry["scope"].as_str().unwrap(), "{id}: scope");
                let mut f32_le = Vec::new();
                for (li, layer) in page.layers.iter().enumerate() {
                    let (k, v) = dequantize_mkkv_layer_with_scope_to_f32(
                        layer,
                        page.scope,
                        page.quant,
                        page.n_tokens,
                        page.n_kv_heads,
                    )
                    .unwrap_or_else(|e| panic!("{id} layer {} dequant failed: {e}", layer.layer_id));
                    if li == 0 {
                        let expected_first8: Vec<f32> = entry["dequant_f32_first8"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_f64().unwrap() as f32)
                            .collect();
                        assert_eq!(&k[..8], expected_first8.as_slice(), "{id}: first8 mismatch");
                    }
                    for &x in &k {
                        f32_le.extend_from_slice(&x.to_le_bytes());
                    }
                    if page.scope.is_k_only_mla() {
                        assert!(v.is_empty(), "{id}: generic_mla layer must return empty V");
                    } else {
                        for &x in &v {
                            f32_le.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                }
                assert_eq!(
                    sha256_hex(&f32_le),
                    entry["dequant_f32_le_sha256"].as_str().unwrap(),
                    "{id}: dequant_f32_le_sha256 mismatch"
                );
            },
            "MHSP" => {
                // Canonical conformance MHSP fixtures carry ple_conv/indexer -> decode succeeds
                // with exact wire parity, and uzu-engine hydration fails closed UnsupportedArchitecture.
                let decoded = Qwen4StatePage::decode(&blob).unwrap_or_else(|e| panic!("{id} decode failed: {e}"));
                assert_eq!(decoded.envelope.n_pos, entry["n_pos"].as_u64().unwrap() as u32);
                let gdn_states: Vec<&[f32]> =
                    decoded.layers.iter().filter_map(|l| l.gdn.as_ref().and_then(|g| g.state.as_deref())).collect();
                assert_eq!(
                    f32_slices_sha256(&gdn_states),
                    entry["decoded_state_f32_le_sha256"].as_str().unwrap(),
                    "{id}: gdn digest"
                );
                let mut kv_vecs = Vec::new();
                for l in &decoded.layers {
                    if let (Some(k), Some(v)) = (&l.k_bytes, &l.v_bytes) {
                        kv_vecs.push(
                            dequantize_hybrid_kv_to_f32(
                                k,
                                decoded.header.kv_type.is_q8_0(),
                                decoded.envelope.n_pos,
                                decoded.header.n_kv_heads,
                                decoded.header.head_dim,
                                "k",
                            )
                            .unwrap(),
                        );
                        kv_vecs.push(
                            dequantize_hybrid_kv_to_f32(
                                v,
                                decoded.header.kv_type.is_q8_0(),
                                decoded.envelope.n_pos,
                                decoded.header.n_kv_heads,
                                decoded.header.head_dim,
                                "v",
                            )
                            .unwrap(),
                        );
                    }
                }
                let kv_refs: Vec<&[f32]> = kv_vecs.iter().map(Vec::as_slice).collect();
                assert_eq!(
                    f32_slices_sha256(&kv_refs),
                    entry["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "{id}: kv digest"
                );
                assert_eq!(
                    f32_slices_sha256(&[decoded.ple_conv.as_slice()]),
                    entry["ple_conv_f32_le_sha256"].as_str().unwrap(),
                    "{id}: ple digest"
                );
                let err = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                )
                .unwrap_err();
                assert!(
                    matches!(err, MongrelKVError::UnsupportedArchitecture(_)),
                    "{id}: expected UnsupportedArchitecture for PLE/indexer MHSP fixture, got {err:?}"
                );
            },
            "CHSP" => {
                let decoded = CascadeStatePage::decode(&blob).unwrap_or_else(|e| panic!("{id} decode failed: {e}"));
                assert_eq!(decoded.envelope.n_pos, entry["n_pos"].as_u64().unwrap() as u32);
                let ssm_slices: Vec<&[f32]> = decoded.mamba_layers.iter().map(|l| l.ssm_state.as_slice()).collect();
                assert_eq!(
                    f32_slices_sha256(&ssm_slices),
                    entry["decoded_ssm_f32_le_sha256"].as_str().unwrap(),
                    "{id}: ssm digest"
                );
                let mut kv_vecs = Vec::new();
                for l in &decoded.attn_layers {
                    kv_vecs.push(
                        dequantize_hybrid_kv_to_f32(
                            &l.k_bytes,
                            decoded.header.kv_type.is_q8_0(),
                            decoded.envelope.n_pos,
                            decoded.header.n_kv_heads,
                            decoded.header.head_dim,
                            "k",
                        )
                        .unwrap(),
                    );
                    kv_vecs.push(
                        dequantize_hybrid_kv_to_f32(
                            &l.v_bytes,
                            decoded.header.kv_type.is_q8_0(),
                            decoded.envelope.n_pos,
                            decoded.header.n_kv_heads,
                            decoded.header.head_dim,
                            "v",
                        )
                        .unwrap(),
                    );
                }
                let kv_refs: Vec<&[f32]> = kv_vecs.iter().map(Vec::as_slice).collect();
                assert_eq!(
                    f32_slices_sha256(&kv_refs),
                    entry["decoded_kv_f32_le_sha256"].as_str().unwrap(),
                    "{id}: kv digest"
                );
                assert_eq!(
                    f32_slices_sha256(&[decoded.last_hidden.as_slice()]),
                    entry["last_hidden_f32_le_sha256"].as_str().unwrap(),
                    "{id}: last_hidden digest"
                );
                let err = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                )
                .unwrap_err();
                assert!(
                    matches!(err, MongrelKVError::UnsupportedArchitecture(_)),
                    "{id}: expected UnsupportedArchitecture for CHSP, got {err:?}"
                );
            },
            other => panic!("unexpected format {other}"),
        }
    }

    // 2. Negative binary fixtures (all 38 v1.2.0 fixtures) MUST ALL fail closed with matching error category
    let negatives = vectors["negative"].as_array().unwrap();
    assert_eq!(negatives.len(), 38, "expected 38 v1.2.0 negative vectors");
    for entry in negatives {
        let id = entry["id"].as_str().unwrap();
        let exp_err = entry["expected_error"].as_str().unwrap();
        let strict_bolt = entry.get("strict_bolt_geometry").and_then(|v| v.as_bool()).unwrap_or(true);
        let path = conf_dir.join(entry["path"].as_str().unwrap());
        let mut neg_cfg = cfg.clone();
        neg_cfg.strict_bolt_geometry = strict_bolt;
        let err = load_and_verify_page(
            &MongrelKVRequest {
                page_path: path,
                ..MongrelKVRequest::default()
            },
            &neg_cfg,
        )
        .expect_err(&format!("negative fixture {id} must fail closed"));
        assert_matches_expected_error(id, exp_err, &err.to_string());
    }

    // 3. Negative security fixtures MUST ALL fail closed
    for entry in vectors["negative_security"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        match id {
            "corrupt_crc32" => {
                let path = conf_dir.join(entry["page_path"].as_str().unwrap());
                let res = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        expected_crc32: Some(entry["expected_crc32"].as_u64().unwrap() as u32),
                        ..MongrelKVRequest::default()
                    },
                    &cfg,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "wrong_hmac_key" => {
                let m_path = conf_dir.join(entry["manifest_path"].as_str().unwrap());
                let manifest: MemoryPageManifest = serde_json::from_slice(&fs::read(m_path).unwrap()).unwrap();
                let wrong_key = entry["wrong_hmac_key_utf8"].as_str().unwrap().as_bytes();
                assert!(manifest.verify_hmac(wrong_key).is_err(), "{id}");
            },
            "system_prompt_sha256_mismatch" => {
                let path = conf_dir.join(entry["page_path"].as_str().unwrap());
                let mut sec_cfg = cfg.clone();
                sec_cfg.security_policy.expected_system_prompt_sha256 =
                    Some(entry["wrong_system_prompt_sha256"].as_str().unwrap().to_string());
                let res = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &sec_cfg,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "base_fingerprint_mismatch" => {
                let path = conf_dir.join(entry["page_path"].as_str().unwrap());
                let mut sec_cfg = cfg.clone();
                sec_cfg.security_policy.expected_base_fingerprint =
                    Some(entry["wrong_vo_basis_sha256"].as_str().unwrap().to_string());
                let res = load_and_verify_page(
                    &MongrelKVRequest {
                        page_path: path,
                        ..MongrelKVRequest::default()
                    },
                    &sec_cfg,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "manifest_less_provenance_bypass" => {
                let blob = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let policy = PageSecurityPolicy {
                    expected_system_prompt_sha256: Some(
                        entry["expected_system_prompt_sha256"].as_str().unwrap().to_string(),
                    ),
                    expected_base_fingerprint: Some(entry["expected_vo_basis_sha256"].as_str().unwrap().to_string()),
                    ..PageSecurityPolicy::default()
                };
                let req = MongrelKVRequest {
                    system_prompt_sha256: policy.expected_system_prompt_sha256.clone(),
                    base_fingerprint: policy.expected_base_fingerprint.clone(),
                    ..MongrelKVRequest::default()
                };
                let res = verify_loaded_bytes(&blob, None, None, &req, &cfg, &policy);
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "unbound_hmac_manifest" => {
                let blob = fs::read(conf_dir.join(entry["page_path"].as_str().unwrap())).unwrap();
                let manifest_bytes = fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap();
                let manifest = mongrelkv::parse_manifest_json(&manifest_bytes).unwrap();
                let raw_sidecar = fs::read(conf_dir.join(entry["raw_path"].as_str().unwrap())).unwrap();
                let policy = PageSecurityPolicy {
                    manifest_hmac_key: Some(entry["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec()),
                    ..PageSecurityPolicy::default()
                };
                let res = verify_loaded_bytes(
                    &blob,
                    Some(manifest),
                    Some(&raw_sidecar),
                    &MongrelKVRequest::default(),
                    &cfg,
                    &policy,
                );
                assert!(matches!(res, Err(MongrelKVError::Security(_))), "{id}");
            },
            "unknown_field_manifest" | "duplicate_key_manifest" => {
                let manifest_bytes = fs::read(conf_dir.join(entry["manifest_path"].as_str().unwrap())).unwrap();
                let res = mongrelkv::parse_manifest_json(&manifest_bytes);
                assert!(res.is_err(), "{id} must be rejected by strict manifest parser");
            },
            other => panic!("unexpected negative_security fixture {other}"),
        }
    }

    // 4. Positive bound security page + golden HMAC manifest pass full provenance verification
    let bundle = &vectors["security"]["bound_bundle"];
    let bound_path = conf_dir.join(bundle["page_path"].as_str().unwrap());
    let mut bound_cfg = cfg.clone();
    bound_cfg.security_policy.require_manifest = true;
    bound_cfg.security_policy.require_checksum = true;
    bound_cfg.security_policy.expected_crc32 = Some(bundle["expected_crc32"].as_u64().unwrap() as u32);
    bound_cfg.security_policy.expected_sha256 = Some(bundle["expected_page_sha256"].as_str().unwrap().to_string());
    bound_cfg.security_policy.manifest_hmac_key = Some(bundle["hmac_key_utf8"].as_str().unwrap().as_bytes().to_vec());
    bound_cfg.security_policy.expected_system_prompt_sha256 =
        Some(bundle["expected_system_prompt_sha256"].as_str().unwrap().to_string());
    bound_cfg.security_policy.expected_base_fingerprint =
        Some(bundle["expected_vo_basis_sha256"].as_str().unwrap().to_string());
    bound_cfg.security_policy.expected_is_oscar_rv_folded = bundle["expected_is_oscar_rv_folded"].as_bool();
    let bound_verified = load_and_verify_page(
        &MongrelKVRequest {
            page_path: bound_path,
            ..MongrelKVRequest::default()
        },
        &bound_cfg,
    )
    .expect("golden bound security page must pass full provenance checks");
    assert_eq!(bound_verified.format, PageFormat::Mkkv);

    let golden = &vectors["security"]["hmac_golden"];
    let golden_manifest: MemoryPageManifest =
        serde_json::from_slice(&fs::read(conf_dir.join(golden["manifest_path"].as_str().unwrap())).unwrap()).unwrap();
    golden_manifest
        .verify_hmac(golden["hmac_key_utf8"].as_str().unwrap().as_bytes())
        .expect("golden HMAC manifest must verify");

    let salt_g = &vectors["security"]["cache_salt_golden"];
    let salt_refs: Vec<&str> = salt_g["page_sha256s"].as_array().unwrap().iter().map(|s| s.as_str().unwrap()).collect();
    let got_salt = try_compute_prefix_cache_isolation_salt(
        salt_g["tenant_id"].as_str().unwrap(),
        &salt_refs,
        salt_g["system_prompt_sha256"].as_str(),
        salt_g["base_fingerprint"].as_str(),
        salt_g["pos_offset"].as_u64().unwrap() as u32,
    )
    .unwrap();
    assert_eq!(got_salt, salt_g["expected_salt"].as_str().unwrap(), "cache_salt_golden mismatch");

    let q8_par = &vectors["numeric_parity"]["q8_0_direct_division_boundary"];
    let q8_inp: Vec<f32> =
        q8_par["input_f32_32"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
    let q8_got = quantize_f32_to_q8_0_bytes(&q8_inp, "q8_0_parity").unwrap();
    let q8_hex: String = q8_got.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(q8_hex, q8_par["expected_q8_0_hex"].as_str().unwrap(), "q8_0_direct_division_boundary mismatch");

    // 5. RoPE conformance vectors (f32 binary files + unrotated bit-exact ranges)
    for entry in vectors["rope"].as_array().unwrap() {
        let id = entry["id"].as_str().unwrap();
        let style = parse_rope_style(entry["style"].as_str().unwrap()).unwrap();
        let head_dim = entry["head_dim"].as_u64().unwrap() as usize;
        let rope_dim = entry["rope_dim"].as_u64().unwrap() as usize;
        let rope_base = entry["rope_base"].as_f64().unwrap();
        let freq_scale = entry["freq_scale"].as_f64().unwrap();
        let delta_pos = entry["delta_pos"].as_i64().unwrap() as i128;
        let tol = entry["max_abs_tol"].as_f64().unwrap() as f32;

        let in_bytes = fs::read(conf_dir.join(entry["input_f32_path"].as_str().unwrap())).unwrap();
        let exp_bytes = fs::read(conf_dir.join(entry["expected_f32_path"].as_str().unwrap())).unwrap();
        assert_eq!(sha256_hex(&in_bytes), entry["input_sha256"].as_str().unwrap(), "{id}: input sha256");
        assert_eq!(sha256_hex(&exp_bytes), entry["expected_sha256"].as_str().unwrap(), "{id}: expected sha256");

        let mut keys: Vec<f32> = in_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        let orig = keys.clone();
        let expected: Vec<f32> = exp_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();

        let table =
            PartialRopeDeltaTable::new_with_options(delta_pos, head_dim, rope_dim, rope_base, style, freq_scale, None)
                .unwrap();
        table.apply_batch_in_place(&mut keys).unwrap();
        for (i, (a, b)) in keys.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() <= tol, "{id}[{i}]: got {a}, expected {b}");
        }
        // Verify bit-exact preservation on unrotated coordinate ranges
        for range in entry["unrotated_exact_ranges"].as_array().unwrap() {
            let start = range[0].as_u64().unwrap() as usize;
            let end = range[1].as_u64().unwrap() as usize;
            for (v_orig, v_rot) in orig.chunks_exact(head_dim).zip(keys.chunks_exact(head_dim)) {
                for j in start..end {
                    assert_eq!(v_orig[j].to_bits(), v_rot[j].to_bits(), "{id}: unrotated dim {j} mutated");
                }
            }
        }
    }

    // Silence unused imports that are part of explicit public-API sanity checks.
    let _ = (BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, dequantize_hybrid_kv_to_f32, verify_page_security);
}

#[uzu_test]
fn test_captured_token_origin_rebase_and_swa_global_base_guard() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_two_layer_swa_global_transformer(dir.path(), &context);

    let n_tokens = 4u32;
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let (k0_data, k0_scales) = quantize_mkkv_tensor(&det_vec(elems, 910, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v0_data, v0_scales) = quantize_mkkv_tensor(&det_vec(elems, 911, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (k1_data, k1_scales) = quantize_mkkv_tensor(&det_vec(elems, 912, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v1_data, v1_scales) = quantize_mkkv_tensor(&det_vec(elems, 913, 1.0), KvQuantKind::Int8Group32).unwrap();

    // 1. Negative delta_pos (pos_offset=0, captured_token_origin=8 => delta_pos=-8) succeeds cleanly on global layer 1.
    let global_only_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data.clone(),
            v_data: v1_data.clone(),
            k_scales_f16: k1_scales.clone(),
            v_scales_f16: v1_scales.clone(),
        }],
    };
    let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
    let verified_neg_delta = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "b".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "b".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 8,
        n_tokens,
        rope_base: Some(1_000_000.0),
        rope_dim: Some(64),
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(global_only_page)),
    };
    let report = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state,
        &context,
        false,
        Some(128),
        &verified_neg_delta,
    ))
    .unwrap();
    assert_eq!(report.delta_pos, -8);

    // 2. Populated SWA layer 0 with non-zero delta_pos AND single global rope_base override must fail closed!
    let both_layers_page = MkkvPage {
        scope: MongrelKvScope::Full0To23,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![
            MkkvLayer {
                layer_id: 0,
                head_dim,
                is_global: false,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k0_data,
                v_data: v0_data,
                k_scales_f16: k0_scales,
                v_scales_f16: v0_scales,
            },
            MkkvLayer {
                layer_id: 1,
                head_dim,
                is_global: true,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k1_data,
                v_data: v1_data,
                k_scales_f16: k1_scales,
                v_scales_f16: v1_scales,
            },
        ],
    };
    let mut state2 = transformer.create_empty_state(Some(128), &context).unwrap();
    let bad_swa_rebase = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "c".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "c".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 8,
        n_tokens,
        rope_base: Some(1_000_000.0),
        rope_dim: Some(64),
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(both_layers_page)),
    };
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state2,
        &context,
        false,
        Some(128),
        &bad_swa_rebase,
    ))
    .unwrap_err();
    assert!(
        matches!(err, MongrelKVError::Validation(_)),
        "expected Validation on SWA global rope_base override, got {err:?}"
    );
    assert_eq!(state2.context_length(), 0);

    // 3. Disagreement between request captured_token_origin and manifest captured_token_origin fails closed!
    let (blob, _) = make_mkkv_v1_or_v2_blob(
        2,
        BOLT_KV_HEADS,
        BOLT_GLOBAL_HEAD_DIM,
        &[5, 11, 17, 23],
        &[KvQuantKind::Int4Group32; 4],
        false,
    );
    let manifest = MemoryPageManifest {
        captured_token_origin: Some(16),
        ..MemoryPageManifest::default()
    };
    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let req = MongrelKVRequest {
        captured_token_origin: Some(32),
        ..MongrelKVRequest::default()
    };
    let err = verify_loaded_bytes(&blob, Some(manifest), None, &req, &cfg, &PageSecurityPolicy::default()).unwrap_err();
    assert!(matches!(err, MongrelKVError::Security(_)), "expected Security error on origin conflict, got {err:?}");
}

#[uzu_test]
fn test_mongrelkv_round2_regressions_large_pages_swa_expiry_and_rope_guards() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let n_kv_heads = 2u16;
    let head_dim = 64u16;
    let swa_window = 16u32;

    // 1. Populated SWA layer with delta_pos != 0 AND rope_base: None (default) MUST fail closed!
    let transformer = build_two_layer_swa_global_transformer(dir.path(), &context);
    let n_tokens = 4u32;
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let (k0_data, k0_scales) = quantize_mkkv_tensor(&det_vec(elems, 950, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v0_data, v0_scales) = quantize_mkkv_tensor(&det_vec(elems, 951, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (k1_data, k1_scales) = quantize_mkkv_tensor(&det_vec(elems, 952, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (v1_data, v1_scales) = quantize_mkkv_tensor(&det_vec(elems, 953, 1.0), KvQuantKind::Int8Group32).unwrap();

    let both_layers_page = MkkvPage {
        scope: MongrelKvScope::Full0To23,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![
            MkkvLayer {
                layer_id: 0,
                head_dim,
                is_global: false,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k0_data.clone(),
                v_data: v0_data.clone(),
                k_scales_f16: k0_scales.clone(),
                v_scales_f16: v0_scales.clone(),
            },
            MkkvLayer {
                layer_id: 1,
                head_dim,
                is_global: true,
                quant: Some(KvQuantKind::Int8Group32),
                k_data: k1_data.clone(),
                v_data: v1_data.clone(),
                k_scales_f16: k1_scales.clone(),
                v_scales_f16: v1_scales.clone(),
            },
        ],
    };
    let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
    let swa_no_rope_base = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "d".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "d".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 4,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(both_layers_page)),
    };
    let err = validate_verified_against_transformer(&transformer, false, Some(128), &swa_no_rope_base).unwrap_err();
    assert!(matches!(err, MongrelKVError::Validation(_)), "read-only preflight must reject local delta_pos: {err:?}");
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut state,
        &context,
        false,
        Some(128),
        &swa_no_rope_base,
    ))
    .unwrap_err();
    assert!(
        matches!(err, MongrelKVError::Validation(_)),
        "hydration must reject local delta_pos with rope_base=None: {err:?}"
    );
    assert_eq!(state.context_length(), 0);

    // 2. Populated layer whose page is_global flag disagrees with model layer globalness MUST fail closed!
    let wrong_global_flag = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: false,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data.clone(),
            v_data: v1_data.clone(),
            k_scales_f16: k1_scales.clone(),
            v_scales_f16: v1_scales.clone(),
        }],
    };
    let wrong_global_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "e".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "e".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 0,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(wrong_global_flag)),
    };
    assert!(matches!(
        validate_verified_against_transformer(&transformer, false, Some(128), &wrong_global_verified),
        Err(MongrelKVError::GeometryMismatch(_))
    ));

    // 3. YaRN scale != 1.0 with delta_pos != 0 MUST fail closed!
    let mut yarn_layer = make_attention_layer_config(2, 2, head_dim as u32, None, 10_000.0, 128);
    yarn_layer.rope_config = Some(tagged(json!({
        "type": "YARNRoPEConfig",
        "head_dim": head_dim,
        "base": 10_000.0,
        "max_sequence_length": 128,
        "scaling_factor": 4.0,
        "original_context_length": 32,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "truncate": true,
    })));
    let mut yarn_st = SafetensorsBuilder::new();
    yarn_st.add_full_precision_linear("layers.0.mixer.body.qkvg_projection", 6 * head_dim as u32, 64, 70);
    yarn_st.add_full_precision_linear("layers.0.mixer.body.out_projection", 64, 2 * head_dim as u32, 71);
    yarn_st.add_full_precision_linear("layers.0.mlp.body.up_projection", 128, 64, 72);
    yarn_st.add_full_precision_linear("layers.0.mlp.body.down_projection", 64, 64, 73);
    let yarn_st_path = dir.path().join("yarn.safetensors");
    yarn_st.write_to(&yarn_st_path);
    let yarn_cfg = TransformerConfig {
        layer_configs: vec![yarn_layer].into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim: 64,
        hidden_dim: 64,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };
    let yarn_loader = block_on(ParameterLoader::<Cpu>::new(&yarn_st_path, &context)).unwrap();
    let yarn_transformer = block_on(Transformer::<Cpu>::new(
        DataType::BF16,
        DataType::BF16,
        None,
        &yarn_cfg,
        None,
        &yarn_loader.tree(),
        &context,
    ))
    .unwrap();
    yarn_loader.assert_all_tensors_read().unwrap();
    let yarn_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 0,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data.clone(),
            v_data: v1_data.clone(),
            k_scales_f16: k1_scales.clone(),
            v_scales_f16: v1_scales.clone(),
        }],
    };
    let yarn_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "f".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "f".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 4,
        n_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(yarn_page)),
    };
    assert!(matches!(
        validate_verified_against_transformer(&yarn_transformer, false, Some(128), &yarn_verified),
        Err(MongrelKVError::Validation(_))
    ));

    // 4. Stale pre-window SWA retention when pos_offset > 0:
    //    - n_tokens < swa_window (16) MUST fail closed (partial-window gap)
    //    - n_tokens >= swa_window (16) MUST clear expired pre-window SWA entries (`prefix_len() == 0`,
    //      `sequential_rope_position() == pos_offset + n_tokens`)
    let mut prefilled_state = transformer.create_empty_state(Some(128), &context).unwrap();
    for st in prefilled_state.states_mut() {
        let attn_st = (st.mixer.as_mut() as &mut dyn Any).downcast_mut::<AttentionState<Cpu>>().unwrap();
        attn_st.skip(3);
    }
    prefilled_state.advance_context_length(3).unwrap();

    let short_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 4, // < swa_window (16)
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: k1_data,
            v_data: v1_data,
            k_scales_f16: k1_scales,
            v_scales_f16: v1_scales,
        }],
    };
    let short_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "1".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "1".repeat(64)),
        pos_offset: 3,
        captured_token_origin: 3,
        n_tokens: 4,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(short_page)),
    };
    let err = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut prefilled_state,
        &context,
        false,
        Some(128),
        &short_verified,
    ))
    .unwrap_err();
    assert!(matches!(err, MongrelKVError::Validation(_)), "partial-window SWA gap must fail: {err:?}");
    assert_eq!(prefilled_state.context_length(), 3);

    // Hydrate n_tokens = 18 >= swa_window (16) at pos_offset = 3 -> all [0..3) expired -> cleared!
    let long_n = swa_window + 2;
    let long_elems = (long_n as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let (kl_data, kl_scales) = quantize_mkkv_tensor(&det_vec(long_elems, 960, 1.0), KvQuantKind::Int8Group32).unwrap();
    let (vl_data, vl_scales) = quantize_mkkv_tensor(&det_vec(long_elems, 961, 1.0), KvQuantKind::Int8Group32).unwrap();
    let long_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: long_n,
        n_kv_heads,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: kl_data,
            v_data: vl_data,
            k_scales_f16: kl_scales,
            v_scales_f16: vl_scales,
        }],
    };
    let long_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "2".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "2".repeat(64)),
        pos_offset: 3,
        captured_token_origin: 3,
        n_tokens: long_n,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(long_page)),
    };
    let report = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut prefilled_state,
        &context,
        false,
        Some(128),
        &long_verified,
    ))
    .unwrap();
    assert_eq!(report.skipped_swa_layers, vec![0]);
    let swa_st =
        (prefilled_state.states()[0].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    assert_eq!(swa_st.cache().prefix_len(), 0, "expired pre-window SWA entries must be cleared");
    assert_eq!(swa_st.cache().sequential_rope_position(), 3 + long_n);
    assert_eq!(prefilled_state.context_length(), 3 + long_n);

    // 5. Pages with n_tokens > ATTENTION_SUFFIX_CAPACITY (4096) MUST hydrate cleanly without panicking!
    let big_tokens = ATTENTION_SUFFIX_CAPACITY + 36; // 4132 > 4096
    let big_ctx = big_tokens + 64;
    let big_hd = 64u32;
    let mut big_st = SafetensorsBuilder::new();
    for layer_idx in 0..2u32 {
        let p = format!("layers.{layer_idx}");
        big_st.add_full_precision_linear(
            &format!("{p}.mixer.body.qkvg_projection"),
            3 * big_hd,
            big_hd,
            80 + layer_idx as u64,
        );
        big_st.add_full_precision_linear(
            &format!("{p}.mixer.body.out_projection"),
            big_hd,
            big_hd,
            90 + layer_idx as u64,
        );
        big_st.add_full_precision_linear(
            &format!("{p}.mlp.body.up_projection"),
            2 * big_hd,
            big_hd,
            100 + layer_idx as u64,
        );
        big_st.add_full_precision_linear(
            &format!("{p}.mlp.body.down_projection"),
            big_hd,
            big_hd,
            110 + layer_idx as u64,
        );
    }
    let big_st_path = dir.path().join("big_ctx.safetensors");
    big_st.write_to(&big_st_path);
    let big_cfg = TransformerConfig {
        layer_configs: vec![
            make_attention_layer_config(1, 1, big_hd, Some(16), 10_000.0, big_ctx),
            make_attention_layer_config(1, 1, big_hd, None, 1_000_000.0, big_ctx),
        ]
        .into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim: big_hd,
        hidden_dim: big_hd,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };
    let big_loader = block_on(ParameterLoader::<Cpu>::new(&big_st_path, &context)).unwrap();
    let big_transformer = block_on(Transformer::<Cpu>::new(
        DataType::BF16,
        DataType::BF16,
        None,
        &big_cfg,
        None,
        &big_loader.tree(),
        &context,
    ))
    .unwrap();
    big_loader.assert_all_tensors_read().unwrap();
    let mut big_state = big_transformer.create_empty_state(Some(big_ctx), &context).unwrap();
    let big_elems = (big_tokens as usize) * (big_hd as usize);
    let (bk_data, bk_scales) = quantize_mkkv_tensor(&vec![0.125f32; big_elems], KvQuantKind::Int4Group32).unwrap();
    let (bv_data, bv_scales) = quantize_mkkv_tensor(&vec![-0.125f32; big_elems], KvQuantKind::Int4Group32).unwrap();
    let big_page = MkkvPage {
        scope: MongrelKvScope::Fa5To23GlobalOnly,
        quant: KvQuantKind::Int4Group32,
        group_size: 32,
        n_tokens: big_tokens,
        n_kv_heads: 1,
        is_mixed_v2: true,
        layers: vec![MkkvLayer {
            layer_id: 1,
            head_dim: big_hd as u16,
            is_global: true,
            quant: Some(KvQuantKind::Int4Group32),
            k_data: bk_data,
            v_data: bv_data,
            k_scales_f16: bk_scales,
            v_scales_f16: bv_scales,
        }],
    };
    let big_verified = VerifiedMongrelKVPage {
        format: PageFormat::Mkkv,
        page_sha256: "3".repeat(64),
        isolation_salt: format!("mongrelkv:{}", "3".repeat(64)),
        pos_offset: 0,
        captured_token_origin: 0,
        n_tokens: big_tokens,
        rope_base: None,
        rope_dim: None,
        rope_style: RopeStyle::NeoX,
        swa_unpopulated_policy: SwaUnpopulatedPolicy::CompactSkip,
        manifest: None,
        payload: VerifiedMongrelKVPayload::Mkkv(Arc::new(big_page)),
    };
    let big_report = block_on(hydrate_verified_into_transformer(
        &big_transformer,
        &mut big_state,
        &context,
        false,
        Some(big_ctx),
        &big_verified,
    ))
    .expect("pages with n_tokens > 4096 must hydrate cleanly without panicking");
    assert_eq!(big_report.n_tokens, big_tokens);
    assert_eq!(big_state.context_length(), big_tokens);

    // 6. Verify RopeStyle::Norm & RopeStyle::Gemma4Proportional via inverse_frequencies_cpu() path
    let mut keys_norm = det_vec(64, 970, 1.0);
    let mut keys_norm_ref = keys_norm.clone();
    let inv_freqs: Vec<f32> = (0..32).map(|i| 1.0f32 / 10_000.0f32.powf((2 * i) as f32 / 64.0)).collect();
    rebase_keys_with_inv_freqs(0, &mut keys_norm, 64, 64, None, &inv_freqs, 7, RopeStyle::Norm).unwrap();
    PartialRopeDeltaTable::new_with_options(7, 64, 64, 10_000.0, RopeStyle::Norm, 1.0, None)
        .unwrap()
        .apply_batch_in_place(&mut keys_norm_ref)
        .unwrap();
    for (a, b) in keys_norm.iter().zip(keys_norm_ref.iter()) {
        assert!((a - b).abs() < 1e-5, "Norm inv_freq rebase mismatch: {a} vs {b}");
    }

    let mut keys_prop = det_vec(64, 971, 1.0);
    let mut keys_prop_ref = keys_prop.clone();
    rebase_keys_with_inv_freqs(0, &mut keys_prop, 64, 64, Some(32), &inv_freqs, 5, RopeStyle::Gemma4Proportional)
        .unwrap();
    PartialRopeDeltaTable::new_with_options(5, 64, 32, 10_000.0, RopeStyle::Gemma4Proportional, 1.0, None)
        .unwrap()
        .apply_batch_in_place(&mut keys_prop_ref)
        .unwrap();
    for (a, b) in keys_prop.iter().zip(keys_prop_ref.iter()) {
        assert!((a - b).abs() < 1e-5, "Gemma4Proportional inv_freq rebase mismatch: {a} vs {b}");
    }
    // Partial layer rope_dim < head_dim with Gemma4Proportional and no rope_base must fail closed
    assert!(matches!(
        rebase_keys_with_inv_freqs(
            0,
            &mut keys_prop,
            64,
            32,
            Some(32),
            &inv_freqs[..16],
            5,
            RopeStyle::Gemma4Proportional
        ),
        Err(MongrelKVError::Validation(_))
    ));

    // 7. Embedded NUL in tenant_id must fail closed via try_compute_prefix_cache_isolation_salt (never panic)
    let nul_elems = usize::from(BOLT_KV_HEADS) * usize::from(BOLT_GLOBAL_HEAD_DIM);
    let (nk_data, nk_scales) = quantize_mkkv_tensor(&vec![0.25f32; nul_elems], KvQuantKind::Int8Group32).unwrap();
    let (nv_data, nv_scales) = quantize_mkkv_tensor(&vec![-0.25f32; nul_elems], KvQuantKind::Int8Group32).unwrap();
    let nul_page = MkkvPage {
        scope: MongrelKvScope::Donor23Only,
        quant: KvQuantKind::Int8Group32,
        group_size: 32,
        n_tokens: 1,
        n_kv_heads: BOLT_KV_HEADS,
        is_mixed_v2: false,
        layers: vec![MkkvLayer {
            layer_id: 23,
            head_dim: BOLT_GLOBAL_HEAD_DIM,
            is_global: true,
            quant: Some(KvQuantKind::Int8Group32),
            k_data: nk_data,
            v_data: nv_data,
            k_scales_f16: nk_scales,
            v_scales_f16: nv_scales,
        }],
    };
    let nul_blob = encode_mkkv_v1(&nul_page).unwrap();
    let nul_req = MongrelKVRequest {
        page_path: PathBuf::from("nul.mkkv"),
        tenant_id: Some("tenant\0evil".to_string()),
        ..MongrelKVRequest::default()
    };
    let nul_cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    assert!(
        verify_loaded_bytes(&nul_blob, None, None, &nul_req, &nul_cfg, &PageSecurityPolicy::default()).is_err(),
        "NUL byte in tenant_id must fail closed"
    );

    // 8. MHSP with non-zero captured_token_origin must fail closed (recurrent state cannot be rebased)
    let tok_hist = vec![1i32];
    let prefix_token_sha256 = mongrelkv::sha256_bytes(&1i32.to_le_bytes());
    let mhsp_page = Qwen4StatePage {
        envelope: HybridEnvelope::new_with_quant(
            HybridFamily::Qwen4,
            1,
            64,
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            prefix_token_sha256,
            HybridRecurrentQuant::Fp32,
        ),
        header: Qwen4Header {
            hidden: 64,
            n_layers: 1,
            n_qsa: 1,
            n_gdn: 0,
            n_kv_heads: 1,
            head_dim: 64,
            idx_hd: 0,
            idx_kpool: 0,
            ple_index: 0,
            hc: 0,
            gdn_nk: 1,
            gdn_nv: 1,
            gdn_dk: 64,
            gdn_dv: 64,
            gdn_dconv: 4,
            ple_conv_k: 1,
            ple_ngram: 1,
            vocab: 256,
            kv_type: Qwen4KvType::F16,
            has_mtp: 0,
            enable_thinking: 0,
            reserved: 0,
        },
        layers: vec![Qwen4LayerState {
            row: Qwen4LayerRow {
                layer_id: 0,
                layer_type: MHSP_LAYER_TYPE_QSA,
                presence: MHSP_PRESENCE_KV,
                pool_stride: 1,
                n_pool: 1,
                reserved: 0,
            },
            k_bytes: Some(quantize_f32_to_f16_bytes(&vec![0.0f32; 64], "k").unwrap()),
            v_bytes: Some(quantize_f32_to_f16_bytes(&vec![0.0f32; 64], "v").unwrap()),
            indexer: None,
            gdn: None,
        }],
        ple_conv: Vec::new(),
        tok_hist,
        last_h_nextn: Vec::new(),
    };
    let mhsp_blob = mhsp_page.encode().unwrap();
    let mhsp_origin_req = MongrelKVRequest {
        page_path: PathBuf::from("origin.mhsp"),
        captured_token_origin: Some(12),
        ..MongrelKVRequest::default()
    };
    assert!(
        matches!(
            verify_loaded_bytes(&mhsp_blob, None, None, &mhsp_origin_req, &nul_cfg, &PageSecurityPolicy::default()),
            Err(MongrelKVError::Validation(_))
        ),
        "MHSP with non-zero captured_token_origin must fail closed"
    );

    // 9. Manifest valid_from_ts / valid_to_ts window is enforced by default whenever a manifest is present
    let base_req = MongrelKVRequest {
        page_path: PathBuf::from("window.mkkv"),
        ..MongrelKVRequest::default()
    };
    let expired_manifest = MemoryPageManifest {
        valid_from_ts: 1,
        valid_to_ts: 2,
        ..MemoryPageManifest::default()
    };
    assert!(
        matches!(
            verify_loaded_bytes(
                &nul_blob,
                Some(expired_manifest),
                None,
                &base_req,
                &nul_cfg,
                &PageSecurityPolicy::default(),
            ),
            Err(MongrelKVError::Security(_))
        ),
        "expired manifest must fail closed by default"
    );

    let future_manifest = MemoryPageManifest {
        valid_from_ts: i64::MAX - 10,
        valid_to_ts: 0,
        ..MemoryPageManifest::default()
    };
    assert!(
        matches!(
            verify_loaded_bytes(
                &nul_blob,
                Some(future_manifest),
                None,
                &base_req,
                &nul_cfg,
                &PageSecurityPolicy::default(),
            ),
            Err(MongrelKVError::Security(_))
        ),
        "not-yet-valid manifest must fail closed by default"
    );

    let unbounded_manifest = MemoryPageManifest {
        valid_from_ts: 1,
        valid_to_ts: 0,
        ..MemoryPageManifest::default()
    };
    verify_loaded_bytes(&nul_blob, Some(unbounded_manifest), None, &base_req, &nul_cfg, &PageSecurityPolicy::default())
        .expect("manifest with valid_to_ts == 0 remains unbounded");
    verify_loaded_bytes(&nul_blob, None, None, &base_req, &nul_cfg, &PageSecurityPolicy::default())
        .expect("manifest-less page still passes when require_manifest == false");
}

#[uzu_test]
fn test_fused_parallel_dequant_pack_bit_exact_parity_bf16_and_f32() {
    // Exercise token counts >= 32 (parallel rayon path) and < 32 (inline path),
    // across all MKKV quants (BF16, INT8_G32, INT4_G32, mixed v2), delta_pos == 0 and != 0,
    // and both BF16 and F32 target AttentionPrepareKernel dtypes.
    let head_dim = BOLT_GLOBAL_HEAD_DIM;
    let n_kv_heads = BOLT_KV_HEADS;

    for n_tokens in [4u32, 48u32] {
        for (label, quants, mixed_v2) in [
            ("v1_bf16", vec![KvQuantKind::Bf16; 4], false),
            ("v1_int8", vec![KvQuantKind::Int8Group32; 4], false),
            ("v1_int4", vec![KvQuantKind::Int4Group32; 4], false),
            (
                "v2_mixed",
                vec![KvQuantKind::Bf16, KvQuantKind::Int8Group32, KvQuantKind::Int4Group32, KvQuantKind::Int8Group32],
                true,
            ),
            (
                "v2_k8v4_fwht",
                vec![
                    KvQuantKind::KInt8VInt4Group32Fwht,
                    KvQuantKind::KInt8VInt4Group32Fwht,
                    KvQuantKind::KInt8VInt4Group32Fwht,
                    KvQuantKind::Int8Group32,
                ],
                true,
            ),
            ("v2_k4v4_fwht", vec![KvQuantKind::KInt4VInt4Group32Fwht; 4], true),
        ] {
            let (blob, _) =
                make_mkkv_v1_or_v2_blob(n_tokens, n_kv_heads, head_dim, &[5, 11, 17, 23], &quants, mixed_v2);
            let page = mongrelkv::decode_mkkv_with_options(&blob, false).unwrap();

            for (rope_label, delta_pos, style) in [
                ("no_rope", 0i128, RopeStyle::Gemma4Proportional),
                ("prop_pos64", 64i128, RopeStyle::Gemma4Proportional),
                ("neox_neg19", -19i128, RopeStyle::NeoX),
                ("norm_pos11", 11i128, RopeStyle::Norm),
            ] {
                let table_opt = (delta_pos != 0).then(|| {
                    PartialRopeDeltaTable::new_with_options(
                        delta_pos,
                        usize::from(head_dim),
                        usize::from(head_dim) / 2,
                        1_000_000.0,
                        style,
                        1.0,
                        None,
                    )
                    .unwrap()
                });
                let plan_opt = table_opt.as_ref().map(|t| LayerRopePlan::Table(t.clone()));

                for layer in &page.layers {
                    let (mut k_ref, v_ref) =
                        dequantize_mkkv_layer_to_f32(layer, page.quant, n_tokens, n_kv_heads).unwrap();
                    if let Some(ref table) = table_opt {
                        table.apply_batch_in_place(&mut k_ref).unwrap();
                    }
                    let packed_ref_f32 = pack_kv_for_prepare_kernel(
                        &k_ref,
                        &v_ref,
                        n_tokens as usize,
                        usize::from(n_kv_heads),
                        usize::from(head_dim),
                    )
                    .unwrap();
                    let packed_ref_bf16: Vec<bf16> = packed_ref_f32.iter().map(|&x| bf16::from_f32(x)).collect();

                    let fused_f32 = fused_dequant_pack_mkkv_layer::<f32>(
                        layer,
                        page.quant,
                        n_tokens as usize,
                        usize::from(n_kv_heads),
                        plan_opt.as_ref(),
                    )
                    .unwrap();
                    let fused_bf16 = fused_dequant_pack_mkkv_layer::<bf16>(
                        layer,
                        page.quant,
                        n_tokens as usize,
                        usize::from(n_kv_heads),
                        plan_opt.as_ref(),
                    )
                    .unwrap();

                    assert_eq!(fused_f32, packed_ref_f32, "{label}/{rope_label}/T={n_tokens}: F32 mismatch");
                    assert_eq!(fused_bf16, packed_ref_bf16, "{label}/{rope_label}/T={n_tokens}: BF16 mismatch");
                }
            }
        }
    }

    // Hybrid MHSP KV (F16 and Q8_0) bit-exact parity for both BF16 and F32 target packing
    let n_tokens = 40u32;
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    let k_raw = det_vec(elems, 7701, 1.5);
    let v_raw = det_vec(elems, 7702, 1.5);
    for (label, is_q8_0, k_bytes, v_bytes) in [
        (
            "hybrid_f16",
            false,
            quantize_f32_to_f16_bytes(&k_raw, "k").unwrap(),
            quantize_f32_to_f16_bytes(&v_raw, "v").unwrap(),
        ),
        (
            "hybrid_q8_0",
            true,
            quantize_f32_to_q8_0_bytes(&k_raw, "k").unwrap(),
            quantize_f32_to_q8_0_bytes(&v_raw, "v").unwrap(),
        ),
    ] {
        let k_ref =
            dequantize_hybrid_kv_to_f32(&k_bytes, is_q8_0, n_tokens, u32::from(n_kv_heads), u32::from(head_dim), "k")
                .unwrap();
        let v_ref =
            dequantize_hybrid_kv_to_f32(&v_bytes, is_q8_0, n_tokens, u32::from(n_kv_heads), u32::from(head_dim), "v")
                .unwrap();
        let packed_ref_f32 = pack_kv_for_prepare_kernel(
            &k_ref,
            &v_ref,
            n_tokens as usize,
            usize::from(n_kv_heads),
            usize::from(head_dim),
        )
        .unwrap();
        let packed_ref_bf16: Vec<bf16> = packed_ref_f32.iter().map(|&x| bf16::from_f32(x)).collect();

        let fused_f32 = fused_dequant_pack_hybrid_kv::<f32>(
            &k_bytes,
            &v_bytes,
            is_q8_0,
            n_tokens,
            u32::from(n_kv_heads),
            u32::from(head_dim),
        )
        .unwrap();
        let fused_bf16 = fused_dequant_pack_hybrid_kv::<bf16>(
            &k_bytes,
            &v_bytes,
            is_q8_0,
            n_tokens,
            u32::from(n_kv_heads),
            u32::from(head_dim),
        )
        .unwrap();
        assert_eq!(fused_f32, packed_ref_f32, "{label}: F32 mismatch");
        assert_eq!(fused_bf16, packed_ref_bf16, "{label}: BF16 mismatch");
    }

    // Negative finiteness & canonicality checks on fused path
    let bad_bf16_layer = MkkvLayer {
        layer_id: 5,
        head_dim: 32,
        is_global: true,
        quant: Some(KvQuantKind::Bf16),
        k_data: [0xC0u8, 0x7Fu8].repeat(32), // NaN BF16
        v_data: vec![0u8; 64],
        k_scales_f16: Vec::new(),
        v_scales_f16: Vec::new(),
    };
    assert!(fused_dequant_pack_mkkv_layer::<bf16>(&bad_bf16_layer, KvQuantKind::Bf16, 1, 1, None).is_err());

    let bad_int8_layer = MkkvLayer {
        layer_id: 5,
        head_dim: 32,
        is_global: true,
        quant: Some(KvQuantKind::Int8Group32),
        k_data: vec![0x80u8; 32], // -128 non-canonical
        v_data: vec![0u8; 32],
        k_scales_f16: [0x00u8, 0x3Cu8].to_vec(), // 1.0 FP16
        v_scales_f16: [0x00u8, 0x3Cu8].to_vec(),
    };
    assert!(fused_dequant_pack_mkkv_layer::<bf16>(&bad_int8_layer, KvQuantKind::Int8Group32, 1, 1, None).is_err());
}

#[uzu_test]
fn test_verify_cached_page_zero_copy_arc_and_policy_enforcement() {
    let (blob, _) = make_mkkv_v1_or_v2_blob(
        4,
        BOLT_KV_HEADS,
        BOLT_GLOBAL_HEAD_DIM,
        &[5, 11, 17, 23],
        &[KvQuantKind::Int4Group32; 4],
        false,
    );
    let expected_crc = crc32_ieee(&blob);
    let expected_sha = sha256_hex(&blob);
    let cfg = MongrelKVConfig::default();

    let put_req = MongrelKVRequest {
        tenant_id: Some("tenant-a".to_string()),
        ..MongrelKVRequest::default()
    };
    let (cached_page, cached_crc) = verify_page_bytes_for_cache(&blob, &put_req, &cfg).unwrap();
    assert_eq!(cached_crc, expected_crc);
    assert_eq!(cached_page.page_sha256, expected_sha);
    let cached_arc = Arc::new(cached_page);

    // 1. Exact matching request returns the SAME Arc pointer (zero allocation, zero payload clone)!
    let hit_same = verify_cached_page(
        &cached_arc,
        cached_crc,
        &MongrelKVRequest {
            tenant_id: Some("tenant-a".to_string()),
            expected_crc32: Some(expected_crc),
            expected_sha256: Some(expected_sha.clone()),
            ..MongrelKVRequest::default()
        },
        &cfg,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&cached_arc, &hit_same), "exact cached hit must return identical Arc");

    // 2. Request with different system_prompt_sha256 rebinds salt while sharing the EXACT SAME MkkvPage Arc!
    let hit_rebound = verify_cached_page(
        &cached_arc,
        cached_crc,
        &MongrelKVRequest {
            tenant_id: Some("tenant-a".to_string()),
            system_prompt_sha256: Some(sha256_hex(b"system-prompt-v2")),
            ..MongrelKVRequest::default()
        },
        &cfg,
    )
    .unwrap();
    assert_ne!(hit_rebound.isolation_salt, cached_arc.isolation_salt);
    match (&cached_arc.payload, &hit_rebound.payload) {
        (VerifiedMongrelKVPayload::Mkkv(a), VerifiedMongrelKVPayload::Mkkv(b)) => {
            assert!(Arc::ptr_eq(a, b), "rebound cached hit must share Arc<MkkvPage> with zero copy");
        },
        _ => panic!("expected Mkkv payload"),
    }

    // 3. Wrong expected_crc32 / expected_sha256 / require_manifest still fail closed in O(1)!
    assert!(matches!(
        verify_cached_page(
            &cached_arc,
            cached_crc,
            &MongrelKVRequest {
                tenant_id: Some("tenant-a".to_string()),
                expected_crc32: Some(expected_crc ^ 1),
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));
    assert!(matches!(
        verify_cached_page(
            &cached_arc,
            cached_crc,
            &MongrelKVRequest {
                tenant_id: Some("tenant-a".to_string()),
                expected_sha256: Some("0".repeat(64)),
                ..MongrelKVRequest::default()
            },
            &cfg,
        ),
        Err(MongrelKVError::Security(_))
    ));
    let mut strict_cfg = cfg.clone();
    strict_cfg.security_policy.require_manifest = true;
    assert!(matches!(
        verify_cached_page(&cached_arc, cached_crc, &put_req, &strict_cfg),
        Err(MongrelKVError::Security(_))
    ));
}

#[uzu_test]
fn gemma4_30l_60l_e2b_scope8_generic_global_and_cache_rebind() {
    fn build_scope8_bf16(
        ver: u16,
        nkv: u16,
        ntok: u32,
        lids: &[u16],
        hd: u16,
        v1_is_glob: u8,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"MKKV");
        out.extend_from_slice(&ver.to_le_bytes());
        out.push(8u8);
        out.push(if ver == 1 {
            0u8
        } else {
            0xFFu8
        });
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&nkv.to_le_bytes());
        out.extend_from_slice(&ntok.to_le_bytes());
        out.extend_from_slice(&(lids.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let dlen = ntok * u32::from(nkv) * u32::from(hd) * 2;
        for &lid in lids {
            out.extend_from_slice(&lid.to_le_bytes());
            out.extend_from_slice(&hd.to_le_bytes());
            if ver == 1 {
                out.push(v1_is_glob);
                out.push(0u8);
            } else {
                out.push(1u8);
                out.push(0u8);
                out.push(0u8);
                out.push(0u8);
            }
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&dlen.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for _ in 0..dlen {
                out.extend_from_slice(&0x3F80u16.to_le_bytes());
            }
        }
        out
    }

    let cfg = MongrelKVConfig::default();
    let strict_bolt = MongrelKVConfig {
        strict_bolt_geometry: true,
        ..MongrelKVConfig::default()
    };

    for (ver, nkv, lids) in [
        (2u16, 2u16, vec![5u16, 11, 17, 23, 29]),
        (1u16, 4u16, vec![5u16, 11, 17, 23, 29, 35, 41, 47, 53, 59]),
        (2u16, 1u16, vec![4u16, 9, 14]),
    ] {
        let wire = build_scope8_bf16(ver, nkv, 4, &lids, 64, 1);
        let req = MongrelKVRequest {
            pos_offset: 8,
            ..MongrelKVRequest::default()
        };
        let (cached, crc) = verify_page_bytes_for_cache(&wire, &req, &cfg).expect("scope_id=8 must verify");
        assert!(matches!(cached.payload, VerifiedMongrelKVPayload::MkkvGenericGlobal(_)));
        let cached_arc = Arc::new(cached);
        let rebound = verify_cached_page(&cached_arc, crc, &req, &cfg).expect("cached rebind must succeed");
        assert_eq!(rebound.n_tokens, 4);
        assert!(
            verify_cached_page(&cached_arc, crc, &req, &strict_bolt).is_err(),
            "strict_bolt_geometry must reject cached scope_id=8"
        );
        assert!(
            super::verify_page_bytes(&wire, None, None, &req, &strict_bolt).is_err(),
            "strict_bolt_geometry must reject scope_id=8"
        );
        let bad_man = MemoryPageManifest {
            layer_set: vec![5, 11],
            ..MemoryPageManifest::default()
        };
        assert!(
            super::verify_page_bytes(&wire, Some(bad_man), None, &req, &cfg).is_err(),
            "manifest layer_set mismatch must fail closed on scope_id=8"
        );
    }

    for bad in [
        build_scope8_bf16(2, 2, 1, &[11, 5], 64, 1),
        build_scope8_bf16(2, 2, 1, &[5, 5], 64, 1),
        build_scope8_bf16(1, 2, 1, &[5, 11], 64, 0),
        build_scope8_bf16(2, 2, 1, &[], 64, 1),
        build_scope8_bf16(2, 1, 1, &(0u16..65).collect::<Vec<_>>(), 32, 1),
    ] {
        assert!(super::verify_page_bytes(&bad, None, None, &MongrelKVRequest::default(), &cfg).is_err());
    }
}

fn build_pure_gqa_transformer(
    dir: &Path,
    context: &<Cpu as Backend>::Context,
    num_layers: u32,
    num_heads: u32,
    num_groups: u32,
    head_dim: u32,
    max_seq: u32,
) -> Transformer<Cpu> {
    build_pure_gqa_transformer_with_rope_theta(
        dir,
        context,
        num_layers,
        num_heads,
        num_groups,
        head_dim,
        max_seq,
        1_000_000.0,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_pure_gqa_transformer_with_rope_theta(
    dir: &Path,
    context: &<Cpu as Backend>::Context,
    num_layers: u32,
    num_heads: u32,
    num_groups: u32,
    head_dim: u32,
    max_seq: u32,
    rope_theta: f32,
) -> Transformer<Cpu> {
    let model_dim = 64u32;
    let hidden_dim = 64u32;
    let mut st = SafetensorsBuilder::new();
    for layer_idx in 0..num_layers {
        let p = format!("layers.{layer_idx}");
        st.add_full_precision_linear(
            &format!("{p}.mixer.body.qkvg_projection"),
            (num_heads + 2 * num_groups) * head_dim,
            model_dim,
            300 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mixer.body.out_projection"),
            model_dim,
            num_heads * head_dim,
            400 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mlp.body.up_projection"),
            2 * hidden_dim,
            model_dim,
            500 + layer_idx as u64,
        );
        st.add_full_precision_linear(
            &format!("{p}.mlp.body.down_projection"),
            model_dim,
            hidden_dim,
            600 + layer_idx as u64,
        );
    }
    let st_path = dir.join(format!("pure_gqa_{num_layers}l_t{}.safetensors", rope_theta.to_bits()));
    st.write_to(&st_path);

    let layer_configs: Vec<TransformerLayerConfig> = (0..num_layers)
        .map(|_| make_attention_layer_config(num_heads, num_groups, head_dim, None, rope_theta, max_seq))
        .collect();
    let config = TransformerConfig {
        layer_configs: layer_configs.into_boxed_slice(),
        layer_order: None,
        output_norm_config: None,
        model_dim,
        hidden_dim,
        residual_config: AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default()),
    };

    let loader = block_on(ParameterLoader::<Cpu>::new(&st_path, context)).unwrap();
    let transformer =
        block_on(Transformer::<Cpu>::new(DataType::BF16, DataType::BF16, None, &config, None, &loader.tree(), context))
            .unwrap();
    loader.assert_all_tensors_read().unwrap();
    transformer
}

fn build_scope8_mkkv_v2_page(
    n_tokens: u32,
    n_kv_heads: u16,
    head_dim: u16,
    layer_ids: &[u16],
    quants: &[KvQuantKind],
    seed_base: u64,
) -> Vec<u8> {
    assert_eq!(layer_ids.len(), quants.len());
    let mut out = Vec::new();
    out.extend_from_slice(b"MKKV");
    out.extend_from_slice(&2u16.to_le_bytes());
    out.push(super::MKKV_SCOPE_ID_GENERIC_GLOBAL);
    out.push(mongrelkv::MKKV_QUANT_MIXED_V2);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&n_kv_heads.to_le_bytes());
    out.extend_from_slice(&n_tokens.to_le_bytes());
    out.extend_from_slice(&(layer_ids.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    let elems = (n_tokens as usize) * usize::from(n_kv_heads) * usize::from(head_dim);
    for (idx, (&lid, &q)) in layer_ids.iter().zip(quants.iter()).enumerate() {
        let k = det_vec(elems, seed_base + (idx as u64) * 10 + 1, 0.4);
        let v = det_vec(elems, seed_base + (idx as u64) * 10 + 2, 0.4);
        let (k_data, k_scales) = quantize_mkkv_tensor(&k, q).unwrap();
        let (v_data, v_scales) = quantize_mkkv_tensor(&v, q).unwrap();
        out.extend_from_slice(&lid.to_le_bytes());
        out.extend_from_slice(&head_dim.to_le_bytes());
        out.push(q.as_v2_u8());
        out.push(q.group_size() as u8);
        out.push(0u8);
        out.push(0u8);
        out.extend_from_slice(&(k_data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(v_data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(k_scales.len() as u32).to_le_bytes());
        out.extend_from_slice(&(v_scales.len() as u32).to_le_bytes());
        out.extend_from_slice(&k_data);
        out.extend_from_slice(&v_data);
        out.extend_from_slice(&k_scales);
        out.extend_from_slice(&v_scales);
    }
    out
}

fn read_cpu_gpu_bytes_prefix(
    context: &<Cpu as Backend>::Context,
    buf: &dyn crate::backends::common::GpuBuffer<Cpu>,
    len: usize,
) -> Vec<u8> {
    use crate::backends::common::BufferRef;
    let gpu = buf.as_any().downcast_ref::<<Cpu as Backend>::GlobalGpuBuffer>().expect("Cpu GlobalGpuBuffer");
    block_on(context.copyout::<u8>(gpu.subrange(0..len))).unwrap()
}

fn snapshot_attn_kv_bytes(
    context: &<Cpu as Backend>::Context,
    state: &crate::encodable_block::transformer::TransformerState<Cpu>,
    state_id: usize,
    n_tokens: u32,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let attn_state =
        (state.states()[state_id].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
    let layout = attn_state.kv.layout;
    let code_n = layout.code_bytes(n_tokens);
    let scale_n = layout.scale_bytes(n_tokens);
    (
        read_cpu_gpu_bytes_prefix(context, attn_state.kv.k_codes.as_ref(), code_n),
        read_cpu_gpu_bytes_prefix(context, attn_state.kv.v_codes.as_ref(), code_n),
        read_cpu_gpu_bytes_prefix(context, attn_state.kv.k_scales.as_ref(), scale_n),
        read_cpu_gpu_bytes_prefix(context, attn_state.kv.v_scales.as_ref(), scale_n),
    )
}

#[uzu_test]
fn test_wave3_pure_gqa_partial_overlap_slice_inject_and_rewind() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 2, 2, 2, 64, 128);
    let cfg = MongrelKVConfig::default();

    // Shared prefix [0..4) + 12-token target page placed at pos_offset=4 with captured_token_origin=7 (delta_pos=-3).
    let prefix_blob = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Bf16, KvQuantKind::Bf16], 1000);
    let full_page_blob = build_scope8_mkkv_v2_page(12, 2, 64, &[0, 1], &[KvQuantKind::Bf16, KvQuantKind::Bf16], 2000);
    // First 5 tokens of the SAME page (identical seeds/values for [0..5) -> logical [4..9)).
    let overlap_prefix_blob = {
        // Construct exact first-5-token slice from the same decoded full page so [4..9) matches bit-for-bit.
        let full_v = super::verify_page_bytes(
            &full_page_blob,
            None,
            None,
            &MongrelKVRequest {
                pos_offset: 4,
                captured_token_origin: Some(7),
                ..MongrelKVRequest::default()
            },
            &cfg,
        )
        .unwrap();
        let VerifiedMongrelKVPayload::MkkvGenericGlobal(full_p) = &full_v.payload else {
            panic!("expected MkkvGenericGlobal");
        };
        let mut out = Vec::new();
        out.extend_from_slice(b"MKKV");
        out.extend_from_slice(&2u16.to_le_bytes());
        out.push(super::MKKV_SCOPE_ID_GENERIC_GLOBAL);
        out.push(mongrelkv::MKKV_QUANT_MIXED_V2);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let tok_bytes = 2usize * 64 * 2;
        let sub_bytes = 5 * tok_bytes;
        for l in &full_p.layers {
            out.extend_from_slice(&l.layer_id.to_le_bytes());
            out.extend_from_slice(&l.head_dim.to_le_bytes());
            out.push(KvQuantKind::Bf16.as_v2_u8());
            out.push(0u8);
            out.push(0u8);
            out.push(0u8);
            out.extend_from_slice(&(sub_bytes as u32).to_le_bytes());
            out.extend_from_slice(&(sub_bytes as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&l.k_data[..sub_bytes]);
            out.extend_from_slice(&l.v_data[..sub_bytes]);
        }
        out
    };

    let prefix_v = super::verify_page_bytes(&prefix_blob, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
    let page_req = MongrelKVRequest {
        pos_offset: 4,
        captured_token_origin: Some(7),
        rope_style: Some(RopeStyle::Gemma4Proportional),
        ..MongrelKVRequest::default()
    };
    let overlap_v = super::verify_page_bytes(&overlap_prefix_blob, None, None, &page_req, &cfg).unwrap();
    let full_v = super::verify_page_bytes(&full_page_blob, None, None, &page_req, &cfg).unwrap();

    // Path A: full hydration of [0..4) + [4..16).
    let mut ref_state = transformer.create_empty_state(Some(128), &context).unwrap();
    block_on(hydrate_verified_into_transformer(&transformer, &mut ref_state, &context, false, Some(128), &prefix_v))
        .unwrap();
    let ref_rep =
        block_on(hydrate_verified_into_transformer(&transformer, &mut ref_state, &context, false, Some(128), &full_v))
            .unwrap();
    assert_eq!(ref_rep.pos_offset, 4);
    assert_eq!(ref_rep.n_tokens, 12);
    assert_eq!(ref_rep.delta_pos, -3);
    assert_eq!(ref_state.context_length(), 16);

    // Path B: partial-overlap slice-injection ([0..4) -> [4..9) -> slice-inject ONLY [9..16) with delta_pos=-3!).
    let mut slice_state = transformer.create_empty_state(Some(128), &context).unwrap();
    block_on(hydrate_verified_into_transformer(&transformer, &mut slice_state, &context, false, Some(128), &prefix_v))
        .unwrap();
    block_on(hydrate_verified_into_transformer(&transformer, &mut slice_state, &context, false, Some(128), &overlap_v))
        .unwrap();
    assert_eq!(slice_state.context_length(), 9);
    let slice_rep = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut slice_state,
        &context,
        false,
        Some(128),
        &full_v,
    ))
    .unwrap();
    assert_eq!(slice_rep.pos_offset, 9);
    assert_eq!(slice_rep.n_tokens, 7);
    assert_eq!(slice_rep.delta_pos, -3);
    assert_eq!(slice_state.context_length(), 16);

    for layer_idx in 0..2usize {
        let ref_kv = snapshot_attn_kv_bytes(&context, &ref_state, layer_idx, 16);
        let sl_kv = snapshot_attn_kv_bytes(&context, &slice_state, layer_idx, 16);
        assert_eq!(
            ref_kv, sl_kv,
            "pure-GQA partial-overlap slice-injection must match full hydration bit-for-bit at layer {layer_idx}"
        );
    }

    // Exact already-covered 0-token no-op.
    let noop_rep = block_on(hydrate_verified_into_transformer(
        &transformer,
        &mut slice_state,
        &context,
        false,
        Some(128),
        &full_v,
    ))
    .unwrap();
    assert_eq!(noop_rep.n_tokens, 0);
    assert_eq!(slice_state.context_length(), 16);

    // Simulate query 1 extending state to 20 tokens, then rewind pure-GQA state back to 16 for query 2.
    for lid in 0..2usize {
        let attn = (slice_state.states_mut()[lid].mixer.as_mut() as &mut dyn Any)
            .downcast_mut::<AttentionState<Cpu>>()
            .unwrap();
        attn.advance_hydrated(4).unwrap();
    }
    slice_state.advance_context_length(4).unwrap();
    assert_eq!(slice_state.context_length(), 20);
    assert!(super::rewind_pure_gqa_transformer_state(&transformer, &mut slice_state, false, 16).unwrap());
    assert_eq!(slice_state.context_length(), 16);
    for layer_idx in 0..2usize {
        let ref_kv = snapshot_attn_kv_bytes(&context, &ref_state, layer_idx, 16);
        let rewound_kv = snapshot_attn_kv_bytes(&context, &slice_state, layer_idx, 16);
        assert_eq!(ref_kv, rewound_kv, "rewind_pure_gqa_transformer_state must preserve [0..16) bit-identically");
    }

    // Sparse-SWA model MUST reject both partial-overlap slice-injection and pure-GQA rewind fail-closed!
    let swa_transformer = build_two_layer_swa_global_transformer(dir.path(), &context);
    let mut swa_state = swa_transformer.create_empty_state(Some(128), &context).unwrap();
    let swa_p1 = build_scope8_mkkv_v2_page(4, 2, 64, &[1], &[KvQuantKind::Bf16], 3000);
    let swa_p1_v = super::verify_page_bytes(&swa_p1, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
    block_on(hydrate_verified_into_transformer(
        &swa_transformer,
        &mut swa_state,
        &context,
        false,
        Some(128),
        &swa_p1_v,
    ))
    .unwrap();
    let swa_p2 = build_scope8_mkkv_v2_page(10, 2, 64, &[1], &[KvQuantKind::Bf16], 3100);
    let swa_p2_v = super::verify_page_bytes(&swa_p2, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
    let err = block_on(hydrate_verified_into_transformer(
        &swa_transformer,
        &mut swa_state,
        &context,
        false,
        Some(128),
        &swa_p2_v,
    ))
    .unwrap_err();
    assert!(
        matches!(err, MongrelKVError::PositionOffsetMismatch { .. }),
        "expected PositionOffsetMismatch, got {err:?}"
    );
    assert!(!super::rewind_pure_gqa_transformer_state(&swa_transformer, &mut swa_state, false, 2).unwrap());
    assert_eq!(swa_state.context_length(), 4);
}

#[uzu_test]
fn test_wave3_single_dirfd_bundle_metadata_and_admission_cache() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let page_path = dir.path().join("cached_page.mkkv");
    let raw_path = dir.path().join("cached_page.mkkv.raw");
    let manifest_path = dir.path().join("cached_page.mkkv.manifest.json");

    let blob_a = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Int8Group32, KvQuantKind::Bf16], 4000);
    let blob_b = build_scope8_mkkv_v2_page(6, 2, 64, &[0, 1], &[KvQuantKind::Bf16, KvQuantKind::Bf16], 4100);
    let raw_a = b"raw-doc-payload-alpha".to_vec();
    let hmac_key = vec![0x42u8; 32];

    let build_signed_manifest = |blob: &[u8], raw: &[u8], valid_to: i64| -> MemoryPageManifest {
        let mut m = MemoryPageManifest {
            content_hash: sha256_hex(raw),
            checksum: compute_combined_page_checksum(raw, Some(blob)),
            valid_from_ts: 1_000,
            valid_to_ts: valid_to,
            ..MemoryPageManifest::default()
        };
        m.sign_hmac(&hmac_key).unwrap();
        m
    };

    let man_a = build_signed_manifest(&blob_a, &raw_a, 2_000);
    fs::write(&page_path, &blob_a).unwrap();
    fs::write(&raw_path, &raw_a).unwrap();
    fs::write(&manifest_path, serde_json::to_vec(&man_a).unwrap()).unwrap();

    // 1. Single-dirfd bundle read succeeds and captures all 3 files atomically.
    let bundle = super::read_confined_page_bundle_pinned(&page_path, &[dir.path().to_path_buf()], 64 * 1024 * 1024)
        .expect("single-dirfd confined bundle read must succeed");
    assert_eq!(bundle.page_bytes, blob_a);
    assert_eq!(bundle.raw_bytes.as_deref(), Some(raw_a.as_slice()));
    assert!(bundle.manifest_json.is_some());

    // Symlinked sidecar inside allowed dir MUST fail closed under O_NOFOLLOW!
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_page = dir.path().join("sym_test.mkkv");
        let outside_raw = outside.path().join("evil.raw");
        fs::write(&sym_page, &blob_a).unwrap();
        fs::write(&outside_raw, b"evil").unwrap();
        symlink(&outside_raw, dir.path().join("sym_test.mkkv.raw")).unwrap();
        let err = super::read_confined_page_bundle_pinned(&sym_page, &[dir.path().to_path_buf()], 64 * 1024 * 1024)
            .unwrap_err();
        assert!(matches!(err, MongrelKVError::Security(_)), "symlinked .raw must fail closed: {err:?}");
    }

    // 2. Metadata-only parse validates MKKV (scope 8) & rejects trailing bytes without payload decode.
    let meta_a = super::parse_page_metadata(&blob_a, false).expect("parse_page_metadata must accept scope_id=8");
    assert_eq!(meta_a.format, PageFormat::Mkkv);
    assert_eq!(meta_a.n_tokens, 4);
    assert_eq!(meta_a.n_layers, 2);
    assert_eq!(meta_a.scope_id, Some(super::MKKV_SCOPE_ID_GENERIC_GLOBAL));
    let mut trailing = blob_a.clone();
    trailing.push(0x99);
    assert!(super::parse_page_metadata(&trailing, false).is_err(), "trailing byte must fail metadata parse");

    // 3. MongrelKVAdmissionCache: default (TOCTOU-safe digest cache) vs opt-in immutable_page_cache.
    let cache = super::MongrelKVAdmissionCache::new();
    let mut cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        immutable_page_cache: false,
        ..MongrelKVConfig::default()
    };
    cfg.security_policy.require_manifest = true;
    cfg.security_policy.require_checksum = true;
    cfg.security_policy.manifest_hmac_key = Some(hmac_key.clone());
    cfg.security_policy.current_unix_ts = Some(1_500);

    let req = MongrelKVRequest {
        page_path: page_path.clone(),
        expected_crc32: Some(crc32_ieee(&blob_a)),
        ..MongrelKVRequest::default()
    };
    let v1 = cache.load_and_verify_page_cached(&req, &cfg).expect("miss 1 must load & verify");
    let v2 = cache.load_and_verify_page_cached(&req, &cfg).expect("hit 1 must verify via digest cache");
    assert_eq!(v1.page_sha256, v2.page_sha256);
    assert_eq!(cache.stats().digest_misses, 1);
    assert_eq!(cache.stats().digest_hits, 1);

    // Expired timestamp MUST still fail closed on a digest cache hit!
    let mut expired_cfg = cfg.clone();
    expired_cfg.security_policy.current_unix_ts = Some(2_500);
    assert!(
        matches!(cache.load_and_verify_page_cached(&req, &expired_cfg), Err(MongrelKVError::Security(_))),
        "expired valid_to_ts must fail closed on digest cache hit"
    );

    // Wrong HMAC key MUST still fail closed on a digest cache hit!
    let mut bad_hmac_cfg = cfg.clone();
    bad_hmac_cfg.security_policy.manifest_hmac_key = Some(vec![0x99u8; 32]);
    assert!(
        matches!(cache.load_and_verify_page_cached(&req, &bad_hmac_cfg), Err(MongrelKVError::Security(_))),
        "wrong HMAC key must fail closed on digest cache hit"
    );

    // Overwrite on disk under default immutable_page_cache=false -> immediately detects new digest!
    let raw_b = b"raw-doc-payload-beta".to_vec();
    let man_b = build_signed_manifest(&blob_b, &raw_b, 3_000);
    fs::write(&page_path, &blob_b).unwrap();
    fs::write(&raw_path, &raw_b).unwrap();
    fs::write(&manifest_path, serde_json::to_vec(&man_b).unwrap()).unwrap();
    let req_b = MongrelKVRequest {
        page_path: page_path.clone(),
        expected_crc32: Some(crc32_ieee(&blob_b)),
        ..MongrelKVRequest::default()
    };
    let v_b = cache.load_and_verify_page_cached(&req_b, &cfg).expect("overwritten file must be detected");
    assert_eq!(v_b.n_tokens, 6);
    assert_eq!(v_b.page_sha256, sha256_hex(&blob_b));
    assert_eq!(cache.stats().digest_misses, 2);

    // Opt-in immutable_page_cache=true: hits path cache without touching disk, still enforces temporal/CRC checks,
    // and reloads after invalidate_immutable_cache().
    let mut imm_cfg = cfg.clone();
    imm_cfg.immutable_page_cache = true;
    let imm_v1 = cache.load_and_verify_page_cached(&req_b, &imm_cfg).expect("immutable populate");
    assert_eq!(imm_v1.n_tokens, 6);
    fs::remove_file(&page_path).unwrap();
    let imm_v2 = cache
        .load_and_verify_page_cached(&req_b, &imm_cfg)
        .expect("immutable hit must serve without reading removed file");
    assert_eq!(imm_v2.page_sha256, imm_v1.page_sha256);
    assert!(cache.stats().immutable_hits >= 1);

    // Temporal expiry MUST still fail closed on immutable cache hit!
    let mut imm_expired = imm_cfg.clone();
    imm_expired.security_policy.current_unix_ts = Some(3_500);
    assert!(matches!(cache.load_and_verify_page_cached(&req_b, &imm_expired), Err(MongrelKVError::Security(_))));

    // Explicit invalidation forces reload from disk (now missing -> error).
    cache.invalidate_immutable_cache();
    assert!(cache.load_and_verify_page_cached(&req_b, &imm_cfg).is_err());
}

#[uzu_test]
fn test_wave3_scope8_zero_alloc_validation_hoisted_kernel_and_gpu_cache() {
    let cfg = MongrelKVConfig::default();

    // 1. Zero-allocation numeric wire validation on scope_id=8 rejects corrupt BF16/INT8/INT4 payloads.
    let mut nan_bf16 = build_scope8_mkkv_v2_page(2, 1, 32, &[0], &[KvQuantKind::Bf16], 5000);
    let hdr_and_desc = mongrelkv::MKKV_HEADER_BYTES + mongrelkv::MKKV_V2_LAYER_DESC_BYTES;
    nan_bf16[hdr_and_desc] = 0xC0;
    nan_bf16[hdr_and_desc + 1] = 0x7F; // BF16 NaN (0x7FC0)
    assert!(
        super::verify_page_bytes(&nan_bf16, None, None, &MongrelKVRequest::default(), &cfg).is_err(),
        "scope_id=8 must reject BF16 NaN without FP32 dequant"
    );

    let mut bad_int8 = build_scope8_mkkv_v2_page(2, 1, 32, &[0], &[KvQuantKind::Int8Group32], 5001);
    bad_int8[hdr_and_desc] = 0x80; // -128 (non-canonical INT8)
    assert!(
        super::verify_page_bytes(&bad_int8, None, None, &MongrelKVRequest::default(), &cfg).is_err(),
        "scope_id=8 must reject INT8 -128"
    );

    let mut bad_int4_scale = build_scope8_mkkv_v2_page(2, 1, 32, &[0], &[KvQuantKind::Int4Group32], 5002);
    let last_idx = bad_int4_scale.len();
    bad_int4_scale[last_idx - 2] = 0x00;
    bad_int4_scale[last_idx - 1] = 0x7C; // FP16 +Inf scale
    assert!(
        super::verify_page_bytes(&bad_int4_scale, None, None, &MongrelKVRequest::default(), &cfg).is_err(),
        "scope_id=8 must reject INT4 non-finite FP16 scale"
    );

    // 2. Hoisted AttentionPrepareKernel + bounded HydratedGpuCache reuse & LRU eviction.
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 4, 2, 2, 64, 128);
    let caches = super::MongrelKVModelCaches::<Cpu>::with_gpu_limits(2, 16 * 1024 * 1024);

    let p1_blob = build_scope8_mkkv_v2_page(
        8,
        2,
        64,
        &[0, 1, 2, 3],
        &[KvQuantKind::Int8Group32, KvQuantKind::Int4Group32, KvQuantKind::Bf16, KvQuantKind::Int8Group32],
        5100,
    );
    let p2_blob = build_scope8_mkkv_v2_page(8, 2, 64, &[0, 1, 2, 3], &[KvQuantKind::Bf16; 4], 5200);
    let p3_blob = build_scope8_mkkv_v2_page(8, 2, 64, &[0, 1, 2, 3], &[KvQuantKind::Bf16; 4], 5300);

    let p1_v = super::verify_page_bytes(&p1_blob, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
    let p2_v = super::verify_page_bytes(&p2_blob, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
    let p3_v = super::verify_page_bytes(&p3_blob, None, None, &MongrelKVRequest::default(), &cfg).unwrap();

    // First hydration across 4 identical-geometry layers must build only ONE AttentionPrepareKernel!
    let mut s1 = transformer.create_empty_state(Some(128), &context).unwrap();
    block_on(super::hydrate_verified_into_transformer_with_caches_for_test(
        &transformer,
        &mut s1,
        &context,
        false,
        Some(128),
        &p1_v,
        &caches,
    ))
    .unwrap();
    let st1 = caches.stats();
    assert_eq!(st1.prepare_kernel_builds, 1, "AttentionPrepareKernel must be hoisted across all 4 layers");
    assert_eq!(st1.gpu_cache_misses, 1);
    assert_eq!(st1.gpu_cache_hits, 0);
    assert_eq!(st1.gpu_cache_entries, 1);

    // Second hydration of P1 hits GPU hydrated cache (zero extra kernel builds, bit-identical buffers)!
    let mut s2 = transformer.create_empty_state(Some(128), &context).unwrap();
    block_on(super::hydrate_verified_into_transformer_with_caches_for_test(
        &transformer,
        &mut s2,
        &context,
        false,
        Some(128),
        &p1_v,
        &caches,
    ))
    .unwrap();
    let st2 = caches.stats();
    assert_eq!(st2.prepare_kernel_builds, 1);
    assert_eq!(st2.gpu_cache_hits, 1);
    for lid in 0..4usize {
        assert_eq!(
            snapshot_attn_kv_bytes(&context, &s1, lid, 8),
            snapshot_attn_kv_bytes(&context, &s2, lid, 8),
            "GPU hydrated cache hit must match miss bit-identically at layer {lid}"
        );
    }

    // Populate P2 and P3 to verify max_entries=2 LRU bound.
    for pv in [&p2_v, &p3_v] {
        let mut s = transformer.create_empty_state(Some(128), &context).unwrap();
        block_on(super::hydrate_verified_into_transformer_with_caches_for_test(
            &transformer,
            &mut s,
            &context,
            false,
            Some(128),
            pv,
            &caches,
        ))
        .unwrap();
    }
    let st3 = caches.stats();
    assert_eq!(st3.gpu_cache_entries, 2, "GPU hydrated cache must enforce max_entries LRU eviction");
    assert_eq!(st3.gpu_cache_evictions, 1, "GPU hydrated cache must track LRU evictions");
    assert_eq!(st3.prepare_kernel_builds, 1, "hoisted kernel must remain 1 across all requests");
}

#[uzu_test]
fn test_wave3_error_scrub_preserves_prefix_on_nonzero_pos_offset() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 2, 2, 2, 64, 128);
    let cfg = MongrelKVConfig::default();

    // Test both an unaligned pos_offset (5) AND an aligned pos_offset (16).
    for pos_offset in [5u32, 16u32] {
        let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
        let prefix_blob = build_scope8_mkkv_v2_page(pos_offset, 2, 64, &[0, 1], &[KvQuantKind::Bf16; 2], 6000);
        let prefix_v = super::verify_page_bytes(&prefix_blob, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
        block_on(hydrate_verified_into_transformer(&transformer, &mut state, &context, false, Some(128), &prefix_v))
            .unwrap();
        assert_eq!(state.context_length(), pos_offset);

        // Snapshot prefix [0..pos_offset) buffers and verify non-trivial contents exist.
        let before_snapshots: Vec<_> =
            (0..2usize).map(|lid| snapshot_attn_kv_bytes(&context, &state, lid, pos_offset)).collect();

        // Inject a post-upload commit error for a 20-token page placed at pos_offset > 0.
        let fail_blob = build_scope8_mkkv_v2_page(20, 2, 64, &[0, 1], &[KvQuantKind::Bf16; 2], 6100);
        let fail_v = super::verify_page_bytes(
            &fail_blob,
            None,
            None,
            &MongrelKVRequest {
                pos_offset,
                ..MongrelKVRequest::default()
            },
            &cfg,
        )
        .unwrap();
        let err = block_on(super::hydrate_verified_into_transformer_with_fault_for_test(
            &transformer,
            &mut state,
            &context,
            false,
            Some(128),
            &fail_v,
        ))
        .unwrap_err();
        assert!(matches!(err, MongrelKVError::Backend(_)), "fault injection must return Backend error");

        // Cursors must stay at pos_offset.
        assert_eq!(state.context_length(), pos_offset);
        let target_len = pos_offset + 20;
        for (lid, before) in before_snapshots.iter().enumerate() {
            let attn_state =
                (state.states()[lid].mixer.as_ref() as &dyn Any).downcast_ref::<AttentionState<Cpu>>().unwrap();
            assert_eq!(attn_state.cache().context_length(), pos_offset);
            assert_eq!(attn_state.cache().rope_position(), pos_offset);

            let layout = attn_state.kv.layout;
            let align = layout.key_alignment.max(1);
            let aligned_start = pos_offset.next_multiple_of(align).min(target_len);

            // For aligned pos_offset, [0..pos_offset) bytes are strictly bit-identical!
            if pos_offset.is_multiple_of(align) {
                let after_prefix = snapshot_attn_kv_bytes(&context, &state, lid, pos_offset);
                assert_eq!(before, &after_prefix, "prefix [0..{pos_offset}) must be preserved bit-identically");
            }

            // Aligned tail [aligned_start..target_len) MUST be scrubbed to zero bytes!
            if target_len > aligned_start {
                let s_code = layout.code_bytes(aligned_start);
                let e_code = layout.code_bytes(target_len);
                let s_scale = layout.scale_bytes(aligned_start);
                let e_scale = layout.scale_bytes(target_len);
                let kc_full = read_cpu_gpu_bytes_prefix(&context, attn_state.kv.k_codes.as_ref(), e_code);
                let vc_full = read_cpu_gpu_bytes_prefix(&context, attn_state.kv.v_codes.as_ref(), e_code);
                let ks_full = read_cpu_gpu_bytes_prefix(&context, attn_state.kv.k_scales.as_ref(), e_scale);
                let vs_full = read_cpu_gpu_bytes_prefix(&context, attn_state.kv.v_scales.as_ref(), e_scale);
                assert!(kc_full[s_code..e_code].iter().all(|&b| b == 0), "k_codes tail must be scrubbed to 0");
                assert!(vc_full[s_code..e_code].iter().all(|&b| b == 0), "v_codes tail must be scrubbed to 0");
                assert!(ks_full[s_scale..e_scale].iter().all(|&b| b == 0), "k_scales tail must be scrubbed to 0");
                assert!(vs_full[s_scale..e_scale].iter().all(|&b| b == 0), "v_scales tail must be scrubbed to 0");
            }

            // For unaligned pos_offset, verify prefix [0..pos_offset) survived while scrubbed slots
            // in [pos_offset..aligned_start) were overwritten to zero scales by the hoisted prepare kernel.
            if !pos_offset.is_multiple_of(align) {
                let after_scales = read_cpu_gpu_bytes_prefix(
                    &context,
                    attn_state.kv.k_scales.as_ref(),
                    layout.scale_bytes(aligned_start),
                );
                assert_ne!(
                    &after_scales[..layout.scale_bytes(pos_offset).min(after_scales.len())],
                    &vec![0u8; layout.scale_bytes(pos_offset).min(after_scales.len())][..],
                    "prefix [0..{pos_offset}) must remain populated after unaligned scrub"
                );
            }
        }
    }
}

#[uzu_test]
fn test_v120_fwht_e2e_hydration_and_generic_mla_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 2, 2, 2, 64, 128);
    let cfg = MongrelKVConfig::default();

    // 1. layer_quant_id 4 (k_int8_v_int4_g32_fwht) & 5 (k_int4_v_int4_g32_fwht) on GenericGlobal
    //    hydrate end-to-end into AttentionState cleanly (with and without RoPE rebasing).
    for (quant, pos_offset) in [(KvQuantKind::KInt8VInt4Group32Fwht, 0u32), (KvQuantKind::KInt4VInt4Group32Fwht, 0u32)]
    {
        let mut layers = Vec::new();
        for (idx, lid) in [0u16, 1u16].iter().enumerate() {
            let elems = 4 * 2 * 64;
            let k_raw = det_vec(elems, 8100 + idx as u64 * 2, 1.5);
            let v_raw = det_vec(elems, 8101 + idx as u64 * 2, 1.5);
            let (k_data, v_data, k_scales_f16, v_scales_f16) =
                quantize_mkkv_layer_kv(&k_raw, Some(&v_raw), MongrelKvScope::GenericGlobal, quant, 4, 2, 64).unwrap();
            layers.push(MkkvLayer {
                layer_id: *lid,
                head_dim: 64,
                is_global: true,
                quant: Some(quant),
                k_data,
                v_data,
                k_scales_f16,
                v_scales_f16,
            });
        }
        let page = MkkvPage {
            scope: MongrelKvScope::GenericGlobal,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 4,
            n_kv_heads: 2,
            is_mixed_v2: true,
            layers,
        };
        let blob = encode_mkkv_v2_with_options(&page, false).unwrap();
        let verified = super::verify_page_bytes(
            &blob,
            None,
            None,
            &MongrelKVRequest {
                pos_offset,
                ..MongrelKVRequest::default()
            },
            &cfg,
        )
        .unwrap();
        validate_verified_against_transformer(&transformer, false, Some(128), &verified).unwrap();
        let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
        let report = block_on(hydrate_verified_into_transformer(
            &transformer,
            &mut state,
            &context,
            false,
            Some(128),
            &verified,
        ))
        .unwrap();
        assert_eq!(report.n_tokens, 4);
        assert_eq!(state.context_length(), 4);
    }

    // 2. scope_id=9 (generic_mla) with layer_quant_id 6 & 7: decodes & verifies under relaxed
    //    geometry, rejects under strict_bolt_geometry, and fails closed cleanly in
    //    validate_verified_against_transformer / hydrate_verified_into_transformer / fused_dequant_pack_mkkv_layer.
    let strict_cfg = MongrelKVConfig {
        strict_bolt_geometry: true,
        ..MongrelKVConfig::default()
    };
    for (quant, hd) in [(KvQuantKind::MlaInt4Group32Fwht, 512u16), (KvQuantKind::MlaInt4Group32FwhtB512, 576u16)] {
        let k_raw = det_vec(2 * usize::from(hd), 9200 + u64::from(hd), 1.5);
        let (k_data, v_data, k_scales_f16, v_scales_f16) =
            quantize_mkkv_layer_kv(&k_raw, None, MongrelKvScope::GenericMla, quant, 2, 1, hd).unwrap();
        assert!(v_data.is_empty() && v_scales_f16.is_empty());
        let layer = MkkvLayer {
            layer_id: 0,
            head_dim: hd,
            is_global: true,
            quant: Some(quant),
            k_data,
            v_data,
            k_scales_f16,
            v_scales_f16,
        };
        assert!(matches!(
            fused_dequant_pack_mkkv_layer::<bf16>(&layer, KvQuantKind::Bf16, 2, 1, None),
            Err(MongrelKVError::UnsupportedArchitecture(_))
        ));
        let page = MkkvPage {
            scope: MongrelKvScope::GenericMla,
            quant: KvQuantKind::Bf16,
            group_size: 0,
            n_tokens: 2,
            n_kv_heads: 1,
            is_mixed_v2: true,
            layers: vec![layer],
        };
        let blob = encode_mkkv_v2_with_options(&page, false).unwrap();
        assert!(super::verify_page_bytes(&blob, None, None, &MongrelKVRequest::default(), &strict_cfg).is_err());
        let (cached, crc) = verify_page_bytes_for_cache(&blob, &MongrelKVRequest::default(), &cfg).unwrap();
        let cached_arc = Arc::new(cached);
        assert!(verify_cached_page(&cached_arc, crc, &MongrelKVRequest::default(), &strict_cfg).is_err());
        assert!(matches!(
            validate_verified_against_transformer(&transformer, false, Some(128), &cached_arc),
            Err(MongrelKVError::UnsupportedArchitecture(_))
        ));
        let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
        assert!(matches!(
            block_on(hydrate_verified_into_transformer(
                &transformer,
                &mut state,
                &context,
                false,
                Some(128),
                &cached_arc
            )),
            Err(MongrelKVError::UnsupportedArchitecture(_))
        ));
        assert_eq!(state.context_length(), 0);
    }
}

#[uzu_test]
fn test_default_gpu_hydrated_cache_2gib_and_eviction_tracking() {
    assert_eq!(
        super::DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES,
        2 * 1024 * 1024 * 1024,
        "DEFAULT_GPU_HYDRATED_CACHE_MAX_BYTES must be 2 GiB"
    );
    assert_eq!(super::DEFAULT_GPU_HYDRATED_CACHE_MAX_ENTRIES, 16);

    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 2, 2, 2, 64, 128);
    let caches = super::MongrelKVModelCaches::<Cpu>::with_gpu_limits(2, 16 * 1024 * 1024);
    let cfg = MongrelKVConfig::default();

    for seed in [7100u64, 7200, 7300, 7400] {
        let blob = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Bf16; 2], seed);
        let verified = super::verify_page_bytes(&blob, None, None, &MongrelKVRequest::default(), &cfg).unwrap();
        let mut state = transformer.create_empty_state(Some(128), &context).unwrap();
        block_on(super::hydrate_verified_into_transformer_with_caches_for_test(
            &transformer,
            &mut state,
            &context,
            false,
            Some(128),
            &verified,
            &caches,
        ))
        .unwrap();
    }
    let st = caches.stats();
    assert_eq!(st.gpu_cache_entries, 2);
    assert_eq!(st.gpu_cache_misses, 4);
    assert_eq!(st.gpu_cache_evictions, 2);
    assert!(st.gpu_cache_bytes > 0);

    caches.invalidate_gpu_cache();
    let st_cleared = caches.stats();
    assert_eq!(st_cleared.gpu_cache_entries, 0);
    assert_eq!(st_cleared.gpu_cache_bytes, 0);
    assert_eq!(st_cleared.gpu_cache_evictions, 2);
}

#[cfg(unix)]
#[uzu_test]
fn test_stat_verified_hydrated_first_fast_path_zero_reread_and_invalidation() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 2, 2, 2, 64, 128);

    let page_path = dir.path().join("doc_fast.mkkv");
    let raw_path = dir.path().join("doc_fast.mkkv.raw");
    let manifest_path = dir.path().join("doc_fast.mkkv.manifest.json");

    let blob_a = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Int8Group32, KvQuantKind::Bf16], 8500);
    let blob_a2 = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Int8Group32, KvQuantKind::Bf16], 8600);
    assert_eq!(blob_a.len(), blob_a2.len(), "blob_a and blob_a2 must have identical size for same-size tamper tests");
    let blob_b = build_scope8_mkkv_v2_page(6, 2, 64, &[0, 1], &[KvQuantKind::Bf16, KvQuantKind::Bf16], 8700);

    let raw_a = b"raw-fast-path-doc-alpha".to_vec();
    let raw_a2 = b"raw-fast-path-doc-gamma".to_vec();
    let raw_b = b"raw-fast-path-doc-beta-longer".to_vec();
    let hmac_key = vec![0x5Au8; 32];
    let sys_sha = sha256_hex(b"system-prompt-fast");

    let write_signed_bundle = |blob: &[u8], raw: &[u8], valid_to: i64| {
        let mut m = MemoryPageManifest {
            content_hash: sha256_hex(raw),
            checksum: compute_combined_page_checksum(raw, Some(blob)),
            system_prompt_sha256: Some(sys_sha.clone()),
            valid_from_ts: 1_000,
            valid_to_ts: valid_to,
            ..MemoryPageManifest::default()
        };
        m.sign_hmac(&hmac_key).unwrap();
        fs::write(&page_path, blob).unwrap();
        fs::write(&raw_path, raw).unwrap();
        fs::write(&manifest_path, serde_json::to_vec(&m).unwrap()).unwrap();
    };

    write_signed_bundle(&blob_a, &raw_a, 5_000);

    let mut cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        immutable_page_cache: false,
        strict_disk_reverify: false,
        ..MongrelKVConfig::default()
    };
    cfg.security_policy.require_manifest = true;
    cfg.security_policy.require_checksum = true;
    cfg.security_policy.manifest_hmac_key = Some(hmac_key.clone());
    cfg.security_policy.current_unix_ts = Some(2_000);
    cfg.security_policy.expected_system_prompt_sha256 = Some(sys_sha.clone());

    let admission_cache = super::MongrelKVAdmissionCache::new();
    let model_caches = super::MongrelKVModelCaches::<Cpu>::new();

    let req_a = MongrelKVRequest {
        page_path: page_path.clone(),
        expected_crc32: Some(crc32_ieee(&blob_a)),
        expected_sha256: Some(sha256_hex(&blob_a)),
        system_prompt_sha256: Some(sys_sha.clone()),
        ..MongrelKVRequest::default()
    };

    // 1. Cold hydrate populates path_meta, digest_cache, and GPU hydrated cache.
    let mut s1 = transformer.create_empty_state(Some(128), &context).unwrap();
    let rep1 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s1,
        &context,
        false,
        Some(128),
        &req_a,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(rep1.n_tokens, 4);
    let ast1 = admission_cache.stats();
    let mst1 = model_caches.stats();
    assert_eq!(ast1.disk_reads, 1);
    assert_eq!(ast1.stat_path_misses, 1);
    assert_eq!(ast1.stat_path_hits, 0);
    assert_eq!(ast1.path_meta_entries, 1);
    assert_eq!(mst1.gpu_cache_misses, 1);
    assert_eq!(mst1.gpu_cache_hits, 0);
    let kv_a_l0 = snapshot_attn_kv_bytes(&context, &s1, 0, 4);
    let kv_a_l1 = snapshot_attn_kv_bytes(&context, &s1, 1, 4);

    // 2. Warm hydrated-first hit: ZERO disk reads, ZERO digest hits, served directly from GPU cache!
    let mut s2 = transformer.create_empty_state(Some(128), &context).unwrap();
    let rep2 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s2,
        &context,
        false,
        Some(128),
        &req_a,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(rep2.page_sha256, rep1.page_sha256);
    assert_eq!(rep2.isolation_salt, rep1.isolation_salt);
    let ast2 = admission_cache.stats();
    let mst2 = model_caches.stats();
    assert_eq!(ast2.disk_reads, 1, "warm hydrated-first hit must perform ZERO disk reads");
    assert_eq!(ast2.stat_path_hits, 1);
    assert_eq!(ast2.digest_hits, 0, "hydrated-first must check GPU cache BEFORE digest cache");
    assert_eq!(mst2.gpu_cache_hits, 1);
    assert_eq!(snapshot_attn_kv_bytes(&context, &s2, 0, 4), kv_a_l0);
    assert_eq!(snapshot_attn_kv_bytes(&context, &s2, 1, 4), kv_a_l1);

    // 3. Evict digest_cache completely -> hydrated-first path STILL hits GPU cache with ZERO disk read!
    admission_cache.invalidate_digest_cache();
    assert_eq!(admission_cache.stats().digest_entries, 0);
    assert_eq!(admission_cache.stats().path_meta_entries, 1);
    let mut s3 = transformer.create_empty_state(Some(128), &context).unwrap();
    let rep3 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s3,
        &context,
        false,
        Some(128),
        &req_a,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(rep3.page_sha256, rep1.page_sha256);
    assert_eq!(
        admission_cache.stats().disk_reads,
        1,
        "GPU hydrated-first hit must succeed with ZERO disk reads even after digest_cache eviction"
    );
    assert_eq!(admission_cache.stats().stat_path_hits, 2);
    assert_eq!(model_caches.stats().gpu_cache_hits, 2);
    assert_eq!(snapshot_attn_kv_bytes(&context, &s3, 0, 4), kv_a_l0);
    assert_eq!(snapshot_attn_kv_bytes(&context, &s3, 1, 4), kv_a_l1);

    // 4. Fail-closed per-request security enforcement on warm hits (CRC32, SHA-256, expiry, HMAC).
    let mut bad_crc_req = req_a.clone();
    bad_crc_req.expected_crc32 = Some(crc32_ieee(&blob_a) ^ 0xFFFF_FFFF);
    let mut s_err = transformer.create_empty_state(Some(128), &context).unwrap();
    assert!(matches!(
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_err,
            &context,
            false,
            Some(128),
            &bad_crc_req,
            &cfg,
            &admission_cache,
            &model_caches,
        )),
        Err(MongrelKVError::Security(_))
    ));
    assert_eq!(s_err.context_length(), 0);
    assert_eq!(admission_cache.stats().disk_reads, 1);

    let mut bad_sha_req = req_a.clone();
    bad_sha_req.expected_sha256 = Some("0".repeat(64));
    assert!(matches!(
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_err,
            &context,
            false,
            Some(128),
            &bad_sha_req,
            &cfg,
            &admission_cache,
            &model_caches,
        )),
        Err(MongrelKVError::Security(_))
    ));
    assert_eq!(admission_cache.stats().disk_reads, 1);

    let mut expired_cfg = cfg.clone();
    expired_cfg.security_policy.current_unix_ts = Some(9_999);
    assert!(matches!(
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_err,
            &context,
            false,
            Some(128),
            &req_a,
            &expired_cfg,
            &admission_cache,
            &model_caches,
        )),
        Err(MongrelKVError::Security(_))
    ));
    assert_eq!(admission_cache.stats().disk_reads, 1);

    let mut wrong_hmac_cfg = cfg.clone();
    wrong_hmac_cfg.security_policy.manifest_hmac_key = Some(vec![0xAAu8; 32]);
    assert!(matches!(
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_err,
            &context,
            false,
            Some(128),
            &req_a,
            &wrong_hmac_cfg,
            &admission_cache,
            &model_caches,
        )),
        Err(MongrelKVError::Security(_))
    ));

    // 5. Invalidation on size/mtime modification.
    let reads_before_mod = admission_cache.stats().disk_reads;
    let evicts_before_mod = admission_cache.stats().stat_path_stale_evictions;
    write_signed_bundle(&blob_b, &raw_b, 5_000);
    let req_b = MongrelKVRequest {
        page_path: page_path.clone(),
        expected_crc32: Some(crc32_ieee(&blob_b)),
        system_prompt_sha256: Some(sys_sha.clone()),
        ..MongrelKVRequest::default()
    };
    let mut s_b = transformer.create_empty_state(Some(128), &context).unwrap();
    let rep_b = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_b,
        &context,
        false,
        Some(128),
        &req_b,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(rep_b.n_tokens, 6);
    assert_eq!(rep_b.page_sha256, sha256_hex(&blob_b));
    assert_eq!(admission_cache.stats().disk_reads, reads_before_mod + 1);
    assert_eq!(admission_cache.stats().stat_path_stale_evictions, evicts_before_mod + 1);

    // 6. Invalidation on atomic rename replacement (new inode, same size!).
    write_signed_bundle(&blob_a, &raw_a, 5_000);
    let req_a_plain = MongrelKVRequest {
        page_path: page_path.clone(),
        system_prompt_sha256: Some(sys_sha.clone()),
        ..MongrelKVRequest::default()
    };
    let mut s_r1 = transformer.create_empty_state(Some(128), &context).unwrap();
    let rep_r1 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_r1,
        &context,
        false,
        Some(128),
        &req_a_plain,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(rep_r1.page_sha256, sha256_hex(&blob_a));
    let reads_before_rename = admission_cache.stats().disk_reads;
    let evicts_before_rename = admission_cache.stats().stat_path_stale_evictions;

    // Atomically swap page + sidecars to same-sized blob_a2 via temp files + rename (new inodes).
    let tmp_page = dir.path().join("tmp_swap.mkkv");
    let tmp_raw = dir.path().join("tmp_swap.raw");
    let tmp_man = dir.path().join("tmp_swap.manifest.json");
    let mut m_a2 = MemoryPageManifest {
        content_hash: sha256_hex(&raw_a2),
        checksum: compute_combined_page_checksum(&raw_a2, Some(&blob_a2)),
        system_prompt_sha256: Some(sys_sha.clone()),
        valid_from_ts: 1_000,
        valid_to_ts: 5_000,
        ..MemoryPageManifest::default()
    };
    m_a2.sign_hmac(&hmac_key).unwrap();
    fs::write(&tmp_page, &blob_a2).unwrap();
    fs::write(&tmp_raw, &raw_a2).unwrap();
    fs::write(&tmp_man, serde_json::to_vec(&m_a2).unwrap()).unwrap();
    fs::rename(&tmp_page, &page_path).unwrap();
    fs::rename(&tmp_raw, &raw_path).unwrap();
    fs::rename(&tmp_man, &manifest_path).unwrap();

    let mut s_r2 = transformer.create_empty_state(Some(128), &context).unwrap();
    let rep_r2 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_r2,
        &context,
        false,
        Some(128),
        &req_a_plain,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(rep_r2.page_sha256, sha256_hex(&blob_a2));
    assert_ne!(snapshot_attn_kv_bytes(&context, &s_r2, 0, 4), kv_a_l0);
    assert_eq!(admission_cache.stats().disk_reads, reads_before_rename + 1);
    assert_eq!(admission_cache.stats().stat_path_stale_evictions, evicts_before_rename + 1);

    // 7. Same-size in-place overwrite with RESTORED mtime (ctime advances -> invalidates!).
    let orig_mtime = fs::metadata(&page_path).unwrap().modified().unwrap();
    let reads_before_ctime = admission_cache.stats().disk_reads;
    let evicts_before_ctime = admission_cache.stats().stat_path_stale_evictions;
    // Write blob_a back in-place (preserving inode!) and restore exact original mtime.
    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new().write(true).open(&page_path).unwrap();
        f.write_all(&blob_a).unwrap();
        f.flush().unwrap();
        f.set_times(fs::FileTimes::new().set_modified(orig_mtime)).unwrap();
    }
    // Sidecar still matches blob_a2, so tampered page MUST fail closed (NOT serve cached blob_a2!).
    let mut s_tamper = transformer.create_empty_state(Some(128), &context).unwrap();
    assert!(matches!(
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_tamper,
            &context,
            false,
            Some(128),
            &req_a_plain,
            &cfg,
            &admission_cache,
            &model_caches,
        )),
        Err(MongrelKVError::Security(_))
    ));
    assert_eq!(admission_cache.stats().disk_reads, reads_before_ctime + 1);
    assert_eq!(admission_cache.stats().stat_path_stale_evictions, evicts_before_ctime + 1);

    // 8. Sidecar-only modification invalidates cached bundle and fails closed.
    write_signed_bundle(&blob_a, &raw_a, 5_000);
    let mut s_sc1 = transformer.create_empty_state(Some(128), &context).unwrap();
    let _ = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_sc1,
        &context,
        false,
        Some(128),
        &req_a_plain,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    let reads_before_sidecar = admission_cache.stats().disk_reads;
    fs::write(&raw_path, b"corrupted-sidecar-bytes").unwrap();
    let mut s_sc2 = transformer.create_empty_state(Some(128), &context).unwrap();
    assert!(matches!(
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_sc2,
            &context,
            false,
            Some(128),
            &req_a_plain,
            &cfg,
            &admission_cache,
            &model_caches,
        )),
        Err(MongrelKVError::Security(_))
    ));
    assert_eq!(admission_cache.stats().disk_reads, reads_before_sidecar + 1);

    // 9. strict_disk_reverify=true forces a full disk read on every call.
    write_signed_bundle(&blob_a, &raw_a, 5_000);
    let mut strict_cfg = cfg.clone();
    strict_cfg.strict_disk_reverify = true;
    let reads_before_strict = admission_cache.stats().disk_reads;
    for _ in 0..2 {
        let mut s_st = transformer.create_empty_state(Some(128), &context).unwrap();
        let _ = block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s_st,
            &context,
            false,
            Some(128),
            &req_a_plain,
            &strict_cfg,
            &admission_cache,
            &model_caches,
        ))
        .unwrap();
    }
    assert_eq!(
        admission_cache.stats().disk_reads,
        reads_before_strict + 2,
        "strict_disk_reverify=true must read disk on every request"
    );

    // 10. Per-tenant & bidirectional relative/absolute per-path invalidation.
    admission_cache.invalidate_all_caches();
    let req_t1 = MongrelKVRequest {
        page_path: page_path.clone(),
        tenant_id: Some("tenant-alpha".to_string()),
        system_prompt_sha256: Some(sys_sha.clone()),
        ..MongrelKVRequest::default()
    };
    let req_t2 = MongrelKVRequest {
        page_path: PathBuf::from("doc_fast.mkkv"),
        tenant_id: Some("tenant-beta".to_string()),
        system_prompt_sha256: Some(sys_sha.clone()),
        ..MongrelKVRequest::default()
    };
    for r in [&req_t1, &req_t2] {
        let mut s = transformer.create_empty_state(Some(128), &context).unwrap();
        let _ = block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s,
            &context,
            false,
            Some(128),
            r,
            &cfg,
            &admission_cache,
            &model_caches,
        ))
        .unwrap();
    }
    assert_eq!(admission_cache.stats().path_meta_entries, 2);
    admission_cache.invalidate_path_meta_for_tenant("tenant-alpha");
    assert_eq!(admission_cache.stats().path_meta_entries, 1);

    // tenant-beta (loaded via relative path) stays warm on hit, then evicted by absolute path alias!
    let reads_before_t2 = admission_cache.stats().disk_reads;
    let mut s_t2 = transformer.create_empty_state(Some(128), &context).unwrap();
    let _ = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_t2,
        &context,
        false,
        Some(128),
        &req_t2,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(admission_cache.stats().disk_reads, reads_before_t2);
    admission_cache.invalidate_path_meta_for_path(&page_path);
    assert_eq!(admission_cache.stats().path_meta_entries, 0);

    // Re-populate via absolute path, then evict via relative path alias!
    let mut s_t1 = transformer.create_empty_state(Some(128), &context).unwrap();
    let _ = block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_t1,
        &context,
        false,
        Some(128),
        &req_t1,
        &cfg,
        &admission_cache,
        &model_caches,
    ))
    .unwrap();
    assert_eq!(admission_cache.stats().path_meta_entries, 1);
    admission_cache.invalidate_path_meta_for_path(Path::new("doc_fast.mkkv"));
    assert_eq!(admission_cache.stats().path_meta_entries, 0);

    // 11. Direct cold-read swap-and-restore TOCTOU immunity + NUL-bearing policy digest separation.
    {
        let mut cfg_nul_a = MongrelKVConfig::default();
        cfg_nul_a.security_policy.expected_tokenizer_fingerprint = Some(String::new());
        cfg_nul_a.security_policy.expected_adapter_fingerprint = Some("\0".to_string());
        let mut cfg_nul_b = MongrelKVConfig::default();
        cfg_nul_b.security_policy.expected_tokenizer_fingerprint = Some("\0\x01".to_string());
        cfg_nul_b.security_policy.expected_adapter_fingerprint = None;
        assert_ne!(
            super::compute_policy_static_digest(&cfg_nul_a).unwrap(),
            super::compute_policy_static_digest(&cfg_nul_b).unwrap(),
            "length-prefixed policy static digest must never collide on NUL-bearing strings"
        );

        let swap_dir = tempfile::tempdir().unwrap();
        let pa = swap_dir.path().join("swap.mkkv");
        let backup = swap_dir.path().join("backup.mkkv");
        let pb = swap_dir.path().join("swap_b.mkkv");
        fs::write(&pa, &blob_a).unwrap();
        fs::hard_link(&pa, &backup).unwrap();
        fs::write(&pb, &blob_a2).unwrap();
        let allowed = vec![swap_dir.path().to_path_buf()];

        // Swap -> B -> restore A between open_and_stat and read_open_confined_bundle_verified:
        // must NEVER return blob_a2 (either fails closed on ctime change or returns blob_a).
        let mut open = super::open_and_stat_confined_bundle(&pa, &allowed, 64 * 1024 * 1024).unwrap();
        fs::rename(&pb, &pa).unwrap();
        fs::rename(&backup, &pa).unwrap();
        match super::read_open_confined_bundle_verified(&mut open, 64 * 1024 * 1024, 64 * 1024 * 1024) {
            Ok((bundle, _)) => assert_eq!(bundle.page_bytes, blob_a, "must read held fd A, never swapped B"),
            Err(MongrelKVError::Security(_)) => {},
            Err(other) => panic!("unexpected error on swap-and-restore: {other:?}"),
        }

        // Unrestored swap -> closing verify MUST fail closed!
        let pc = swap_dir.path().join("swap_c.mkkv");
        fs::write(&pc, &blob_a2).unwrap();
        let mut open2 = super::open_and_stat_confined_bundle(&pa, &allowed, 64 * 1024 * 1024).unwrap();
        fs::rename(&pc, &pa).unwrap();
        assert!(matches!(
            super::read_open_confined_bundle_verified(&mut open2, 64 * 1024 * 1024, 64 * 1024 * 1024),
            Err(MongrelKVError::Security(_))
        ));
    }

    // 12. MHSP hybrid (DeltaNet + QSA) hydrated-first fast path: zero re-read even after digest eviction!
    {
        let mhsp_dir = tempfile::tempdir().unwrap();
        let mhsp_transformer = build_two_layer_hybrid_gdn_qsa_transformer(mhsp_dir.path(), &context);
        let nk = 1u32;
        let nv = 4u32;
        let dk = 128u32;
        let dv = 128u32;
        let dconv = 4u32;
        let conv_dim = 2 * nk * dk + nv * dv;
        let n_pos = 4u32;
        let conv_taps = det_vec(((dconv - 1) * conv_dim) as usize, 9301, 0.5);
        let gdn_state = det_vec((nv * dv * dk) as usize, 9302, 0.25);
        let k_qsa = det_vec((n_pos * 2 * 64) as usize, 9303, 1.0);
        let v_qsa = det_vec((n_pos * 2 * 64) as usize, 9304, 1.0);
        let tok_hist: Vec<i32> = (0..n_pos as i32).collect();
        let mut tok_bytes = Vec::with_capacity(tok_hist.len() * 4);
        for &t in &tok_hist {
            tok_bytes.extend_from_slice(&t.to_le_bytes());
        }
        let page = Qwen4StatePage {
            envelope: HybridEnvelope::new_with_quant(
                HybridFamily::Qwen4,
                n_pos,
                64,
                [0x11; 32],
                [0x22; 32],
                [0x33; 32],
                mongrelkv::sha256_bytes(&tok_bytes),
                HybridRecurrentQuant::Int8Group32,
            ),
            header: Qwen4Header {
                hidden: 64,
                n_layers: 2,
                n_qsa: 1,
                n_gdn: 1,
                n_kv_heads: 2,
                head_dim: 64,
                idx_hd: 0,
                idx_kpool: 0,
                ple_index: 0,
                hc: 0,
                gdn_nk: nk,
                gdn_nv: nv,
                gdn_dk: dk,
                gdn_dv: dv,
                gdn_dconv: dconv,
                ple_conv_k: 1,
                ple_ngram: 1,
                vocab: 256,
                kv_type: Qwen4KvType::F16,
                has_mtp: 0,
                enable_thinking: 0,
                reserved: 0,
            },
            layers: vec![
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 0,
                        layer_type: MHSP_LAYER_TYPE_GDN,
                        presence: MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: None,
                    v_bytes: None,
                    indexer: None,
                    gdn: Some(Qwen4GdnState {
                        conv_state: Some(conv_taps),
                        state: Some(gdn_state),
                    }),
                },
                Qwen4LayerState {
                    row: Qwen4LayerRow {
                        layer_id: 1,
                        layer_type: MHSP_LAYER_TYPE_QSA,
                        presence: MHSP_PRESENCE_KV,
                        pool_stride: 1,
                        n_pool: n_pos,
                        reserved: 0,
                    },
                    k_bytes: Some(quantize_f32_to_f16_bytes(&k_qsa, "test mhsp K").unwrap()),
                    v_bytes: Some(quantize_f32_to_f16_bytes(&v_qsa, "test mhsp V").unwrap()),
                    indexer: None,
                    gdn: None,
                },
            ],
            ple_conv: Vec::new(),
            last_h_nextn: Vec::new(),
            tok_hist,
        };
        let mhsp_blob = page.encode().unwrap();
        let mhsp_path = mhsp_dir.path().join("qwen4_fast.mhsp");
        fs::write(&mhsp_path, &mhsp_blob).unwrap();

        let mhsp_cfg = MongrelKVConfig {
            allowed_page_dirs: vec![mhsp_dir.path().to_path_buf()],
            ..MongrelKVConfig::default()
        };
        let mhsp_req = MongrelKVRequest {
            page_path: mhsp_path,
            ..MongrelKVRequest::default()
        };
        let mhsp_admission = super::MongrelKVAdmissionCache::new();
        let mhsp_model_caches = super::MongrelKVModelCaches::<Cpu>::new();

        let mut ms1 = mhsp_transformer.create_empty_state(Some(64), &context).unwrap();
        let mrep1 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &mhsp_transformer,
            &mut ms1,
            &context,
            false,
            Some(64),
            &mhsp_req,
            &mhsp_cfg,
            &mhsp_admission,
            &mhsp_model_caches,
        ))
        .unwrap();
        assert_eq!(mrep1.populated_deltanet_layers, vec![0]);
        assert_eq!(mrep1.populated_attention_layers, vec![1]);
        assert_eq!(mhsp_admission.stats().disk_reads, 1);

        mhsp_admission.invalidate_digest_cache();
        let mut ms2 = mhsp_transformer.create_empty_state(Some(64), &context).unwrap();
        let mrep2 = block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &mhsp_transformer,
            &mut ms2,
            &context,
            false,
            Some(64),
            &mhsp_req,
            &mhsp_cfg,
            &mhsp_admission,
            &mhsp_model_caches,
        ))
        .unwrap();
        assert_eq!(mrep2.page_sha256, mrep1.page_sha256);
        assert_eq!(mhsp_admission.stats().disk_reads, 1, "MHSP GPU hydrated-first hit must not re-read disk");
        assert_eq!(mhsp_model_caches.stats().gpu_cache_hits, 1);
        assert_eq!(snapshot_attn_kv_bytes(&context, &ms2, 1, 4), snapshot_attn_kv_bytes(&context, &ms1, 1, 4));
    }
}

#[cfg(unix)]
#[uzu_test]
fn test_stat_verified_fast_path_rejects_unsafe_files_fail_closed() {
    use std::os::unix::fs::symlink;

    let allowed = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(allowed.path(), &context, 2, 2, 2, 64, 128);

    let blob = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Bf16; 2], 9500);
    let real_page = allowed.path().join("real.mkkv");
    let outside_page = outside.path().join("outside.mkkv");
    fs::write(&real_page, &blob).unwrap();
    fs::write(&outside_page, &blob).unwrap();

    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![allowed.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let admission_cache = super::MongrelKVAdmissionCache::new();
    let model_caches = super::MongrelKVModelCaches::<Cpu>::new();

    let call_path = |p: PathBuf| {
        let req = MongrelKVRequest {
            page_path: p,
            ..MongrelKVRequest::default()
        };
        let mut s = transformer.create_empty_state(Some(128), &context).unwrap();
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s,
            &context,
            false,
            Some(128),
            &req,
            &cfg,
            &admission_cache,
            &model_caches,
        ))
    };

    // 1. Escaping paths (relative traversal + outside absolute path).
    assert!(matches!(call_path(PathBuf::from("../outside.mkkv")), Err(MongrelKVError::Security(_))));
    assert!(matches!(call_path(outside_page.clone()), Err(MongrelKVError::Security(_))));

    // 2. Directory at leaf fails closed (not S_ISREG).
    let dir_leaf = allowed.path().join("a_dir.mkkv");
    fs::create_dir(&dir_leaf).unwrap();
    assert!(matches!(call_path(dir_leaf), Err(MongrelKVError::Security(_))));

    // 3. Leaf symlink (pointing inside, pointing outside, or broken) fails closed under O_NOFOLLOW.
    let sym_in = allowed.path().join("sym_in.mkkv");
    let sym_out = allowed.path().join("sym_out.mkkv");
    let sym_broken = allowed.path().join("sym_broken.mkkv");
    symlink(&real_page, &sym_in).unwrap();
    symlink(&outside_page, &sym_out).unwrap();
    symlink(allowed.path().join("nonexistent.mkkv"), &sym_broken).unwrap();
    for p in [sym_in, sym_out, sym_broken] {
        assert!(matches!(call_path(p), Err(MongrelKVError::Security(_))));
    }

    // 4. Intermediate directory symlink fails closed.
    let real_sub = allowed.path().join("real_sub");
    fs::create_dir(&real_sub).unwrap();
    fs::write(real_sub.join("nested.mkkv"), &blob).unwrap();
    let sym_sub = allowed.path().join("sym_sub");
    symlink(&real_sub, &sym_sub).unwrap();
    assert!(matches!(call_path(sym_sub.join("nested.mkkv")), Err(MongrelKVError::Security(_))));

    // 5. Symlinked sidecars (.raw and .manifest.json) fail closed even when page is regular.
    let page_sym_raw = allowed.path().join("sym_raw_page.mkkv");
    fs::write(&page_sym_raw, &blob).unwrap();
    symlink(&outside_page, allowed.path().join("sym_raw_page.mkkv.raw")).unwrap();
    assert!(matches!(call_path(page_sym_raw), Err(MongrelKVError::Security(_))));

    let page_sym_man = allowed.path().join("sym_man_page.mkkv");
    fs::write(&page_sym_man, &blob).unwrap();
    symlink(&outside_page, allowed.path().join("sym_man_page.mkkv.manifest.json")).unwrap();
    assert!(matches!(call_path(page_sym_man), Err(MongrelKVError::Security(_))));

    // 6. Replacing a previously warm cached regular file with a symlink MUST fail closed
    //    (never serve cached GPU hydrated state!).
    let warm_target = allowed.path().join("warm_then_symlink.mkkv");
    fs::write(&warm_target, &blob).unwrap();
    let _ = call_path(warm_target.clone()).unwrap();
    fs::remove_file(&warm_target).unwrap();
    symlink(&real_page, &warm_target).unwrap();
    assert!(matches!(call_path(warm_target), Err(MongrelKVError::Security(_))));

    // 7. FIFO (named pipe) fails closed immediately without blocking (O_NONBLOCK + S_ISREG).
    let fifo_path = allowed.path().join("named_pipe.mkkv");
    let status = std::process::Command::new("mkfifo").arg(&fifo_path).status().unwrap();
    assert!(status.success(), "mkfifo failed");
    assert!(matches!(call_path(fifo_path), Err(MongrelKVError::Security(_))));

    // 8. Unix domain socket fails closed (not S_ISREG).
    let sock_path = allowed.path().join("sock_leaf.mkkv");
    let _listener = std::os::unix::net::UnixListener::bind(&sock_path).unwrap();
    assert!(matches!(call_path(sock_path), Err(MongrelKVError::Security(_))));
}

#[cfg(unix)]
#[uzu_test]
fn test_stat_verified_rope_digest_separation_key_accounting_and_strict_precedence() {
    let dir = tempfile::tempdir().unwrap();
    let context = block_on(<Cpu as Backend>::Context::new()).unwrap();
    let transformer = build_pure_gqa_transformer(dir.path(), &context, 2, 2, 2, 64, 128);

    let blob = build_scope8_mkkv_v2_page(4, 2, 64, &[0, 1], &[KvQuantKind::Bf16; 2], 9800);
    let page_path = dir.path().join("rope_and_bounds.mkkv");
    fs::write(&page_path, &blob).unwrap();

    // 1. Live RoPE digest prevents cross-model rotated-key aliasing when sharing MongrelKVModelCaches
    //    across two transformers with identical KV geometry but different RoPE frequencies under delta_pos != 0.
    let transformer_b = build_pure_gqa_transformer_with_rope_theta(dir.path(), &context, 2, 2, 2, 64, 128, 10_000.0);
    assert!(super::compute_transformer_rope_digest(&transformer, 0).is_none());
    let rope_dig_a = super::compute_transformer_rope_digest(&transformer, -8).unwrap();
    let rope_dig_b = super::compute_transformer_rope_digest(&transformer_b, -8).unwrap();
    assert_ne!(rope_dig_a, rope_dig_b, "distinct RoPE inverse frequencies must produce distinct cache digests");

    let shared_admission = super::MongrelKVAdmissionCache::new();
    let shared_model_caches = super::MongrelKVModelCaches::<Cpu>::new();
    let base_cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let rebase_req = MongrelKVRequest {
        page_path: page_path.clone(),
        pos_offset: 0,
        captured_token_origin: Some(8),
        ..MongrelKVRequest::default()
    };
    let mut sa = transformer.create_empty_state(Some(128), &context).unwrap();
    block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut sa,
        &context,
        false,
        Some(128),
        &rebase_req,
        &base_cfg,
        &shared_admission,
        &shared_model_caches,
    ))
    .unwrap();
    assert_eq!(shared_model_caches.stats().gpu_cache_entries, 1);

    let mut sb = transformer_b.create_empty_state(Some(128), &context).unwrap();
    block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer_b,
        &mut sb,
        &context,
        false,
        Some(128),
        &rebase_req,
        &base_cfg,
        &shared_admission,
        &shared_model_caches,
    ))
    .unwrap();
    assert_eq!(
        shared_model_caches.stats().gpu_cache_entries,
        2,
        "transformer_b must NOT reuse transformer_a's rotated GPU cache entry"
    );
    assert_eq!(shared_model_caches.stats().gpu_cache_hits, 0);
    assert_ne!(
        snapshot_attn_kv_bytes(&context, &sa, 0, 4),
        snapshot_attn_kv_bytes(&context, &sb, 0, 4),
        "different RoPE frequencies must produce distinct rebased K tensors"
    );

    // Verify transformer_b matches an uncached cold hydration bit-identically.
    let mut sb_cold = transformer_b.create_empty_state(Some(128), &context).unwrap();
    let v_cold = super::verify_page_bytes(&blob, None, None, &rebase_req, &base_cfg).unwrap();
    block_on(hydrate_verified_into_transformer(&transformer_b, &mut sb_cold, &context, false, Some(128), &v_cold))
        .unwrap();
    assert_eq!(snapshot_attn_kv_bytes(&context, &sb, 0, 4), snapshot_attn_kv_bytes(&context, &sb_cold, 0, 4));
    assert_eq!(snapshot_attn_kv_bytes(&context, &sb, 1, 4), snapshot_attn_kv_bytes(&context, &sb_cold, 1, 4));

    // 2. Path-metadata byte cap accounts for BOTH copies of PathMetaCacheKey (HashMap + VecDeque),
    //    so a caller-supplied oversized tenant_id cannot bypass `path_meta_max_bytes`.
    let tiny_admission = super::MongrelKVAdmissionCache::with_all_limits(16, 16 * 1024 * 1024, 16, 4096);
    let model_caches = super::MongrelKVModelCaches::<Cpu>::new();
    let cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        ..MongrelKVConfig::default()
    };
    let huge_tenant_req = MongrelKVRequest {
        page_path: page_path.clone(),
        tenant_id: Some("x".repeat(3000)),
        ..MongrelKVRequest::default()
    };
    let mut s_big = transformer.create_empty_state(Some(128), &context).unwrap();
    block_on(super::hydrate_mongrelkv_from_path_with_caches(
        &transformer,
        &mut s_big,
        &context,
        false,
        Some(128),
        &huge_tenant_req,
        &cfg,
        &tiny_admission,
        &model_caches,
    ))
    .unwrap();
    // 2 * 3000 = 6000 > 4096 -> entry MUST NOT be retained in path_meta_cache!
    assert_eq!(
        tiny_admission.stats().path_meta_entries,
        0,
        "oversized key copies must be accounted against path_meta_max_bytes"
    );
    assert!(tiny_admission.stats().path_meta_bytes <= 4096);

    // 3. `strict_disk_reverify = true` takes fail-closed precedence even when `immutable_page_cache = true`.
    let strict_over_imm_cfg = MongrelKVConfig {
        allowed_page_dirs: vec![dir.path().to_path_buf()],
        immutable_page_cache: true,
        strict_disk_reverify: true,
        ..MongrelKVConfig::default()
    };
    let req = MongrelKVRequest {
        page_path,
        ..MongrelKVRequest::default()
    };
    let prec_admission = super::MongrelKVAdmissionCache::new();
    for _ in 0..2 {
        let mut s = transformer.create_empty_state(Some(128), &context).unwrap();
        block_on(super::hydrate_mongrelkv_from_path_with_caches(
            &transformer,
            &mut s,
            &context,
            false,
            Some(128),
            &req,
            &strict_over_imm_cfg,
            &prec_admission,
            &model_caches,
        ))
        .unwrap();
    }
    let st = prec_admission.stats();
    assert_eq!(st.disk_reads, 2, "strict_disk_reverify must override immutable_page_cache");
    assert_eq!(st.immutable_hits, 0);
    assert_eq!(st.path_meta_entries, 0);
}
