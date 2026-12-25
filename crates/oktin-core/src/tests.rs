use super::*;

#[test]
fn test_tensor_math_primitives() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0];
    let b = [2.0, 1.0, 0.5, 0.25, -1.0];
    let dot = dot_product(&a, &b);
    assert!((dot - 1.5).abs() < 1e-5);

    let mat = [1.0, 0.0, 0.0, 1.0]; // 2x2 identity
    let vec = [3.0, 4.0];
    let res = matvec(&mat, &vec, 2, 2);
    assert_eq!(res, vec![3.0, 4.0]);

    let norm = rms_norm(&[3.0, 4.0], 1e-5);
    assert_eq!(norm.len(), 2);

    let s = silu(&[0.0, 1.0]);
    assert_eq!(s[0], 0.0);
    assert!(s[1] > 0.0);

    let sw = swiglu(&[0.0, 1.0], &[2.0, 3.0]);
    assert_eq!(sw[0], 0.0);
    assert!(sw[1] > 0.0);

    let mut rope_v = [1.0f32, 2.0, 3.0, 4.0];
    apply_rope(&mut rope_v, 1, 4, 10000.0);
    assert_ne!(rope_v, [1.0f32, 2.0, 3.0, 4.0]);

    assert_eq!(argmax(&[0.1, 0.9, 0.3]), 1);
}

#[test]
fn test_pre_flight_check_and_deterministic_mode() {
    // Deterministic mode with F32 KV cache produces exact zero-diff output
    let kv = KvCacheManager::new(4, KvQuantization::F32, 10_000, 10_000, None);
    let mut engine = TransformerEngine::new(16, 2, 64, kv, 1000, true);

    // Pre-flight check ok
    assert!(engine.pre_flight_check(100).is_ok());

    // Pre-flight reject on tiny budget
    let kv2 = KvCacheManager::new(4, KvQuantization::Q8, 10_000, 10_000, None);
    let engine_low = TransformerEngine::new(1024, 2, 64, kv2, 1, true);
    let err = engine_low.pre_flight_check(5000).unwrap_err();
    assert!(matches!(err, CoreError::PreFlightBudgetExceeded { .. }));

    // Deterministic mode produces exact zero-diff output across repeated runs
    let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let out1 = engine.forward(None, "m", &tokens).expect("f1");
    let out2 = engine.forward(None, "m", &tokens).expect("f2");
    assert_eq!(out1.emitted_token_id, out2.emitted_token_id);
    assert_eq!(out1.top_logits, out2.top_logits);
}

#[test]
fn test_real_decoder_forward_safetensors_vs_oktin_zero_diff() {
    use oktin_loader::{
        MappedModel, SafeTensorsLoader, TensorDtype as LoaderDtype, TensorSpec, build_oktin_file,
    };
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    let hidden = 8usize;
    let layers = 2usize;
    let vocab = 16usize;
    let inter = 16usize;

    let make_weights = |count: usize, seed: f32| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count * 4);
        for i in 0..count {
            let val = (((i % 17) as f32) - 8.0) * 0.02 + seed;
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        bytes
    };

    let make_ones = |count: usize| -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count * 4);
        for _ in 0..count {
            bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }
        bytes
    };

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    raw_tensors.push((
        "model.embed_tokens.weight".to_string(),
        vec![vocab, hidden],
        make_weights(vocab * hidden, 0.01),
    ));
    for l in 0..layers {
        raw_tensors.push((
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden],
            make_ones(hidden),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![hidden, hidden],
            make_weights(hidden * hidden, 0.02 * (l as f32 + 1.0)),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![hidden, hidden],
            make_weights(hidden * hidden, -0.01),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![hidden, hidden],
            make_weights(hidden * hidden, 0.015),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![hidden, hidden],
            make_weights(hidden * hidden, 0.005),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden],
            make_ones(hidden),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            make_weights(inter * hidden, 0.01),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![inter, hidden],
            make_weights(inter * hidden, 0.02),
        ));
        raw_tensors.push((
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![hidden, inter],
            make_weights(hidden * inter, -0.005),
        ));
    }
    raw_tensors.push((
        "model.norm.weight".to_string(),
        vec![hidden],
        make_ones(hidden),
    ));
    raw_tensors.push((
        "lm_head.weight".to_string(),
        vec![vocab, hidden],
        make_weights(vocab * hidden, 0.03),
    ));

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("oktin_core_real_fwd_{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Write .oktin file
    let oktin_path = dir.join("model.oktin");
    let specs: Vec<TensorSpec> = raw_tensors
        .iter()
        .map(|(name, shape, data)| TensorSpec {
            name: name.clone(),
            dtype: LoaderDtype::F32,
            shape: shape.clone(),
            data: data.clone(),
            quant_meta: None,
        })
        .collect();
    let oktin_bytes = build_oktin_file(hidden as u32, layers as u32, vocab as u32, &specs);
    std::fs::write(&oktin_path, oktin_bytes).unwrap();

    // 2. Write .safetensors file + config.json
    let config_json = format!(
        r#"{{"hidden_size": {hidden}, "num_hidden_layers": {layers}, "vocab_size": {vocab}}}"#
    );
    std::fs::write(dir.join("config.json"), config_json).unwrap();

    let st_path = dir.join("model.safetensors");
    let mut header_entries = Vec::new();
    let mut payload = Vec::new();
    let mut offset = 0usize;
    for (name, shape, data) in &raw_tensors {
        let end = offset + data.len();
        let shape_str = shape
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        header_entries.push(format!(
                r#""{name}": {{"dtype": "F32", "shape": [{shape_str}], "data_offsets": [{offset}, {end}]}}"#
            ));
        payload.extend_from_slice(data);
        offset = end;
    }
    let header_json = format!("{{{}}}", header_entries.join(", "));
    let header_bytes = header_json.as_bytes();
    let mut st_file = std::fs::File::create(&st_path).unwrap();
    st_file
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    st_file.write_all(header_bytes).unwrap();
    st_file.write_all(&payload).unwrap();

    let mapped_oktin = MappedModel::open(&oktin_path).expect("open oktin");
    let mapped_st = SafeTensorsLoader::open(&st_path).expect("open safetensors");

    let tokens = vec![1, 4, 7, 2, 9];

    let kv1 = KvCacheManager::new(16, KvQuantization::F32, 1024 * 1024, 1024 * 1024, None);
    let mut eng_oktin = TransformerEngine::new(hidden, layers, vocab, kv1, 1024, true);

    let kv2 = KvCacheManager::new(16, KvQuantization::F32, 1024 * 1024, 1024 * 1024, None);
    let mut eng_st = TransformerEngine::new(hidden, layers, vocab, kv2, 1024, true);

    let ref_out = eng_oktin
        .forward_with_loader(&mapped_oktin, None, "test-model", &tokens, true)
        .expect("oktin forward");

    // 100 deterministic runs comparing .safetensors vs .oktin: 0 diff token & logits
    for _ in 0..100 {
        let out_oktin = eng_oktin
            .forward_with_loader(&mapped_oktin, None, "test-model", &tokens, true)
            .expect("oktin repeat");
        let out_st = eng_st
            .forward_with_loader(&mapped_st, None, "test-model", &tokens, true)
            .expect("safetensors repeat");

        assert_eq!(out_oktin.emitted_token_id, ref_out.emitted_token_id);
        assert_eq!(out_st.emitted_token_id, ref_out.emitted_token_id);
        assert_eq!(out_oktin.top_logits, ref_out.top_logits);
        assert_eq!(out_st.top_logits, ref_out.top_logits);
    }

    // Test FIX-11: Multi-turn CachedSessionKv prefix reuse invariant and bit-identical output
    let mut eng_stream = TransformerEngine::new(
        hidden,
        layers,
        vocab,
        KvCacheManager::new(16, KvQuantization::F32, 1024 * 1024, 1024 * 1024, None),
        1024,
        true,
    );

    let turn1_tokens = vec![1, 4, 7];
    let mut turn1_out = Vec::new();
    let (cached1, new1, gen1) = eng_stream
        .generate_stream_with_loader(
            &mapped_st,
            GenerateStreamParams {
                tenant_id: None,
                model_id: "test-model",
                prompt_tokens: &turn1_tokens,
                max_new_tokens: 3,
                eos_token_id: None,
                layer_streaming: false,
            },
            |t| {
                turn1_out.push(t);
                true
            },
        )
        .expect("turn 1 stream");
    assert_eq!(cached1, 0);
    assert_eq!(new1, 3);
    assert_eq!(gen1, 3);

    // Turn 2 shares turn1_tokens + turn1_out as prefix, adds follow-up token 9
    let mut turn2_prompt = turn1_tokens.clone();
    turn2_prompt.extend_from_slice(&turn1_out);
    turn2_prompt.push(9);

    let mut turn2_out = Vec::new();
    let (cached2, new2, gen2) = eng_stream
        .generate_stream_with_loader(
            &mapped_st,
            GenerateStreamParams {
                tenant_id: None,
                model_id: "test-model",
                prompt_tokens: &turn2_prompt,
                max_new_tokens: 3,
                eos_token_id: None,
                layer_streaming: false,
            },
            |t| {
                turn2_out.push(t);
                true
            },
        )
        .expect("turn 2 stream with kv reuse");
    assert_eq!(
        cached2,
        turn1_prompt_and_gen_len(turn1_tokens.len() + turn1_out.len(), turn2_prompt.len())
    );
    assert_eq!(new2, 1); // Only 1 token prefilled!
    assert_eq!(gen2, 3);

    // Verify clean reset on clear_session_kv
    eng_stream.clear_session_kv();
    let mut turn3_out = Vec::new();
    let (cached3, new3, _) = eng_stream
        .generate_stream_with_loader(
            &mapped_st,
            GenerateStreamParams {
                tenant_id: None,
                model_id: "test-model",
                prompt_tokens: &turn2_prompt,
                max_new_tokens: 3,
                eos_token_id: None,
                layer_streaming: false,
            },
            |t| {
                turn3_out.push(t);
                true
            },
        )
        .expect("turn 3 after clear");
    assert_eq!(cached3, 0);
    assert_eq!(new3, turn2_prompt.len());
    assert_eq!(turn3_out, turn2_out); // Identical generation output!

    let _ = std::fs::remove_dir_all(&dir);
}

fn turn1_prompt_and_gen_len(prefix_len: usize, prompt_len: usize) -> usize {
    prefix_len.min(prompt_len.saturating_sub(1))
}

#[test]
fn test_zdr_disables_prefix_cache_reuse() {
    let kv = KvCacheManager::new(4, KvQuantization::Q8, 1024 * 1024, 1024 * 1024, None);
    let mut eng = TransformerEngine::new(16, 2, 64, kv, 256, true);
    eng.set_allow_prefix_cache(false);
    assert!(!eng.allow_prefix_cache());

    let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let r1 = eng.forward(Some("tenant-a"), "m1", &prompt).expect("r1");
    let r2 = eng.forward(Some("tenant-a"), "m1", &prompt).expect("r2");
    assert_eq!(r1.cached_prefix_tokens, 0);
    assert_eq!(r2.cached_prefix_tokens, 0);
    assert_eq!(r2.new_prefill_tokens, prompt.len());
}
