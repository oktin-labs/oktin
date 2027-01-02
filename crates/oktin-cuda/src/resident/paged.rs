//! Packed multi-sequence execution over physical KV pages.
use super::*;
use oktin_backend::{PagedBackend, PagedBatch};
use std::collections::HashSet;

unsafe extern "C" {
    fn oktin_rope_kv_append_paged(
        q: *mut f32,
        k: *mut f32,
        v: *const f32,
        kc: *mut c_void,
        vc: *mut c_void,
        ks: *mut f32,
        vs: *mut f32,
        inv: *const f32,
        positions: *const i32,
        slots: *const i32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        dim: i32,
        rotary_dim: i32,
        qn: *const c_void,
        kn: *const c_void,
        eps: f32,
        mode: i32,
    ) -> i32;
    fn oktin_gqa_attention_kv_paged(
        q: *const f32,
        kc: *const c_void,
        vc: *const c_void,
        ks: *const f32,
        vs: *const f32,
        out: *mut f32,
        positions: *const i32,
        seqs: *const i32,
        offsets: *const i32,
        pages: *const i32,
        block_size: i32,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        dim: i32,
        scale: f32,
        mode: i32,
    ) -> i32;
    fn oktin_gather_f32_rows(
        src: *const f32,
        dst: *mut f32,
        rows: *const i32,
        count: i32,
        width: i32,
    ) -> i32;
    fn oktin_cuda_zero_async(ptr: *mut c_void, bytes: usize, stream: *mut c_void) -> i32;
}

fn check(rc: i32) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {rc}"))
    }
}
fn as_i32(value: usize) -> Result<i32, String> {
    i32::try_from(value).map_err(|_| "paged CUDA dimension exceeds i32".into())
}
fn checked_elems(a: usize, b: usize) -> Result<usize, String> {
    let v = a.checked_mul(b).ok_or("paged CUDA allocation overflow")?;
    as_i32(v)?;
    Ok(v)
}
fn bytes<T>(values: &[T]) -> &[u8] {
    // SAFETY: the returned byte slice borrows the same initialized allocation.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// Reused device metadata and selected-row output staging. Buffer lengths are high-water marks.
#[derive(Default)]
pub(super) struct PagedScratch {
    tokens: Option<DeviceBuf>,
    positions: Option<DeviceBuf>,
    slots: Option<DeviceBuf>,
    seqs: Option<DeviceBuf>,
    offsets: Option<DeviceBuf>,
    pages: Option<DeviceBuf>,
    selected: Option<DeviceBuf>,
    last: Option<DeviceBuf>,
    norm: Option<DeviceBuf>,
    logits: Option<DeviceBuf>,
    host_logits: Vec<f32>,
}

impl PagedScratch {
    fn sizes(
        rows: usize,
        sequences: usize,
        pages: usize,
        selected: usize,
        cfg: &ResidentConfig,
    ) -> Result<[usize; 10], String> {
        let metadata = rows * 4;
        let hidden = checked_elems(selected, cfg.hidden)? * 4;
        let logits = checked_elems(selected, cfg.vocab)? * 4;
        Ok([
            metadata,
            metadata,
            metadata,
            metadata,
            sequences * 4,
            pages * 4,
            selected * 4,
            hidden,
            hidden,
            logits,
        ])
    }

    fn buffers(&self) -> [&Option<DeviceBuf>; 10] {
        [
            &self.tokens,
            &self.positions,
            &self.slots,
            &self.seqs,
            &self.offsets,
            &self.pages,
            &self.selected,
            &self.last,
            &self.norm,
            &self.logits,
        ]
    }

    fn needs_growth(&self, sizes: &[usize; 10]) -> bool {
        self.buffers()
            .iter()
            .zip(sizes)
            .any(|(buf, &size)| size > buf.as_ref().map_or(0, DeviceBuf::bytes))
    }

    fn grow(&mut self, sizes: &[usize; 10]) -> Result<(), String> {
        let buffers = [
            &mut self.tokens,
            &mut self.positions,
            &mut self.slots,
            &mut self.seqs,
            &mut self.offsets,
            &mut self.pages,
            &mut self.selected,
            &mut self.last,
            &mut self.norm,
            &mut self.logits,
        ];
        for (buf, &size) in buffers.into_iter().zip(sizes) {
            if size > buf.as_ref().map_or(0, DeviceBuf::bytes) {
                *buf = Some(DeviceBuf::alloc(size).map_err(|e| e.to_string())?);
            }
        }
        let floats = sizes[9] / 4;
        if self.host_logits.len() < floats {
            self.host_logits.resize(floats, 0.0);
        }
        Ok(())
    }
}

fn prefill_buffers(sc: &PrefillScratch) -> [&DeviceBuf; 13] {
    [
        &sc.b_tokens,
        &sc.b_hidden,
        &sc.b_normed,
        &sc.b_q,
        &sc.b_k,
        &sc.b_v,
        &sc.b_attn,
        &sc.b_proj,
        &sc.b_gate,
        &sc.b_up,
        &sc.b_x_pairs,
        &sc.b_x_scales,
        &sc.b_x_bias,
    ]
}

fn upload_async(buf: &DeviceBuf, data: &[u8], stream: *mut c_void) -> Result<(), String> {
    if data.is_empty() {
        return Ok(());
    }
    check(unsafe {
        oktin_cuda_memcpy_h2d_async(buf.as_ptr(), data.as_ptr().cast(), data.len(), stream)
    })
}

unsafe fn quantize_if_needed(
    sc: &PrefillScratch,
    x: *const f32,
    weights: &[&DeviceWeight],
    rows: i32,
    dim: i32,
) -> Result<(), String> {
    if dim % 64 == 0 && weights.iter().any(|w| w.q4_ptrs().is_some()) {
        check(unsafe {
            oktin_quantize_q8_g64_batch(
                x,
                sc.b_x_pairs.as_ptr(),
                sc.b_x_scales.as_f32_ptr(),
                sc.b_x_bias.as_f32_ptr(),
                rows,
                dim,
            )
        })?;
    }
    Ok(())
}
unsafe fn linear(
    weight: &DeviceWeight,
    sc: &PrefillScratch,
    x: *const f32,
    out: *mut f32,
    rows: i32,
    dims: (i32, i32),
    stream: *mut c_void,
) -> Result<(), String> {
    let (input, output) = dims;
    check(unsafe {
        weight.gemm_batch_dp4a_on_stream(
            GemmBatchDp4aArgs {
                d_x: x,
                d_x_pairs: sc.b_x_pairs.as_ptr(),
                d_x_scales: sc.b_x_scales.as_f32_ptr(),
                d_x_bias: sc.b_x_bias.as_f32_ptr(),
                d_out: out,
                batch_m: rows,
                out_dim: output,
                in_dim: input,
            },
            stream,
        )
    })
}

impl ResidentCudaEngine {
    fn paged_mode(&self) -> i32 {
        match self.kv_quant {
            oktin_protocol::KvMode::Bf16 => 0,
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => 1,
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => 2,
        }
    }

    fn paged_stream(&mut self) -> Result<(), String> {
        if self.decode_stream.is_null() {
            check(unsafe { oktin_cuda_stream_create(&mut self.decode_stream) })?;
        }
        unsafe { oktin_cuda_set_active_stream(self.decode_stream) };
        Ok(())
    }

    // Enqueue all wipes, then synchronize once at a retirement, failure, growth, or trim boundary.
    fn zero_paged_staging_async(&mut self) -> Result<(), String> {
        let mut first_error = 0;
        let stream = self.decode_stream;
        let mut zero = |buf: &DeviceBuf| {
            if buf.bytes() != 0 {
                let rc = unsafe { oktin_cuda_zero_async(buf.as_ptr(), buf.bytes(), stream) };
                if first_error == 0 {
                    first_error = rc;
                }
            }
        };
        if let Some(staged) = &mut self.paged_scratch {
            oktin_protocol::zeroize_f32(&mut staged.host_logits);
            for buf in staged.buffers().into_iter().flatten() {
                zero(buf);
            }
        }
        if let Some(sc) = &self.prefill_scratch {
            for buf in prefill_buffers(sc) {
                zero(buf);
            }
        }
        check(first_error)
    }

    fn finish_paged<T>(&mut self, result: Result<T, String>) -> Result<T, String> {
        match result {
            Ok(value) => Ok(value),
            Err(error) => match self.wipe_paged_staging() {
                Ok(()) => Err(error),
                Err(wipe_error) => {
                    self.paged_config = None;
                    Err(format!(
                        "{error}; failed to wipe CUDA staging: {wipe_error}"
                    ))
                }
            },
        }
    }

    pub(super) fn wipe_paged_staging(&mut self) -> Result<(), String> {
        if self.paged_scratch.is_none() && self.prefill_scratch.is_none() {
            return Ok(());
        }
        self.paged_stream()?;
        let queued = self.zero_paged_staging_async();
        let synchronized = check(unsafe { oktin_cuda_stream_sync(self.decode_stream) });
        queued.and(synchronized)
    }

    fn check_paged_cache(&self) -> Result<(), String> {
        if self.k_caches.len() != self.layers.len()
            || self.v_caches.len() != self.layers.len()
            || (self.paged_mode() != 0
                && (self.k_scales.len() != self.layers.len()
                    || self.v_scales.len() != self.layers.len()))
        {
            return Err("paged CUDA KV cache was released; prepare a new session".into());
        }
        Ok(())
    }

    fn check_paged_shape(&self, block_size: usize, blocks: usize) -> Result<(), String> {
        let c = &self.cfg;
        let capacity = block_size
            .checked_mul(blocks)
            .ok_or("KV capacity overflow")?;
        // The attention kernel advances each warp's signed token index by eight.
        if capacity > i32::MAX as usize - 8 {
            return Err("paged CUDA capacity exceeds the attention index limit".into());
        }
        if block_size == 0
            || blocks == 0
            || capacity != c.max_seq
            || self.cpu_layer_count() != 0
            || self.pipeline_bridge.is_some()
        {
            return Err(
                "paged CUDA requires a full resident model and a capacity matching its KV cache"
                    .into(),
            );
        }
        if c.num_heads == 0
            || c.num_kv_heads == 0
            || !c.num_heads.is_multiple_of(c.num_kv_heads)
            || c.head_dim == 0
            || c.head_dim > 256
            || c.head_dim % 2 != 0
            || (c.rotary_dim != 0 && (c.rotary_dim > c.head_dim || c.rotary_dim % 2 != 0))
            || c.num_heads.checked_mul(c.head_dim) != Some(c.q_dim)
            || c.num_kv_heads.checked_mul(c.head_dim) != Some(c.kv_dim)
            || c.hidden == 0
            || c.inter_dim == 0
            || c.vocab == 0
        {
            return Err("unsupported paged CUDA model dimensions".into());
        }
        for value in [
            block_size,
            blocks,
            capacity,
            c.hidden,
            c.inter_dim,
            c.vocab,
            c.q_dim,
            c.kv_dim,
            c.num_heads,
            c.num_kv_heads,
            c.head_dim,
            c.rotary_dim,
        ] {
            as_i32(value)?;
        }
        as_i32(
            c.num_heads
                .checked_add(c.num_kv_heads)
                .ok_or("head count overflow")?,
        )?;
        Ok(())
    }
}

impl ResidentCudaEngine {
    fn forward_paged_inner(&mut self, batch: &PagedBatch) -> Result<Vec<Vec<f32>>, String> {
        let (block_size, blocks) = self
            .paged_config
            .ok_or("paged CUDA backend is not prepared")?;
        if batch.block_size != block_size {
            return Err("paged block size changed".into());
        }
        batch.validate(self.cfg.max_seq, self.cfg.vocab)?;
        self.check_paged_shape(block_size, blocks)?;
        self.check_paged_cache()?;
        let m = batch.tokens.len();
        if m > 65535 {
            return Err("paged CUDA batch exceeds grid limit".into());
        }
        let rows = as_i32(m)?;
        let c = &self.cfg;
        for dim in [c.hidden, c.inter_dim, c.q_dim, c.kv_dim] {
            checked_elems(m, dim)?;
        }
        checked_elems(batch.logits_rows.len(), c.vocab)?;
        let positions: Vec<i32> = batch
            .positions
            .iter()
            .map(|&v| as_i32(v))
            .collect::<Result<_, _>>()?;
        let seqs: Vec<i32> = batch
            .seq_indices
            .iter()
            .map(|&v| as_i32(v))
            .collect::<Result<_, _>>()?;
        let slots: Vec<i32> = (0..m)
            .map(|i| as_i32(batch.slot(i)))
            .collect::<Result<_, _>>()?;
        if slots.iter().copied().collect::<HashSet<_>>().len() != m {
            return Err("paged CUDA rows write the same KV slot".into());
        }
        let mut offsets = Vec::with_capacity(batch.block_tables.len());
        let mut pages = Vec::new();
        for table in &batch.block_tables {
            offsets.push(as_i32(pages.len())?);
            for &page in table {
                pages.push(as_i32(page)?);
            }
        }
        as_i32(pages.len())?;
        let selected: Vec<i32> = batch
            .logits_rows
            .iter()
            .map(|&v| as_i32(v))
            .collect::<Result<_, _>>()?;
        let selected_count = selected.len();
        let sizes = PagedScratch::sizes(m, offsets.len(), pages.len(), selected_count, &self.cfg)?;
        let prefill_growth = self.prefill_scratch.as_ref().map_or(0, |s| s.max_m) < m;
        let staging_growth = self
            .paged_scratch
            .as_ref()
            .is_none_or(|s| s.needs_growth(&sizes));
        self.paged_stream()?;
        if prefill_growth || staging_growth {
            // Old allocations may contain data from a still-active request: wipe before freeing.
            self.wipe_paged_staging()?;
        }
        if prefill_growth {
            self.visual_graphs.clear();
            self.prefill_scratch = None;
            self.prefill_scratch =
                Some(PrefillScratch::alloc(&self.cfg, m).map_err(|e| e.to_string())?);
        }
        let mode = self.paged_mode();
        let staged = self.paged_scratch.get_or_insert_with(PagedScratch::default);
        staged.grow(&sizes)?;
        let dt = staged.tokens.as_ref().ok_or("missing token staging")?;
        let dp = staged
            .positions
            .as_ref()
            .ok_or("missing position staging")?;
        let ds = staged.slots.as_ref().ok_or("missing slot staging")?;
        let dseq = staged.seqs.as_ref().ok_or("missing sequence staging")?;
        let doff = staged.offsets.as_ref().ok_or("missing offset staging")?;
        let dpages = staged.pages.as_ref().ok_or("missing page staging")?;
        let mut guard = StreamGuard(self.decode_stream);
        upload_async(dt, bytes(&batch.tokens), self.decode_stream)?;
        upload_async(dp, bytes(&positions), self.decode_stream)?;
        upload_async(ds, bytes(&slots), self.decode_stream)?;
        upload_async(dseq, bytes(&seqs), self.decode_stream)?;
        upload_async(doff, bytes(&offsets), self.decode_stream)?;
        upload_async(dpages, bytes(&pages), self.decode_stream)?;
        if selected_count != 0 {
            upload_async(
                staged.selected.as_ref().ok_or("missing selected staging")?,
                bytes(&selected),
                self.decode_stream,
            )?;
        }
        let sc = self
            .prefill_scratch
            .as_ref()
            .ok_or("missing paged scratch")?;
        let c = &self.cfg;
        let h = as_i32(c.hidden)?;
        let qdim = as_i32(c.q_dim)?;
        let kvdim = as_i32(c.kv_dim)?;
        let inter = as_i32(c.inter_dim)?;
        let vocab = as_i32(c.vocab)?;
        unsafe {
            match &self.embed_w {
                DeviceWeight::Bf16(b) => check(oktin_embed_lookup_bf16_batch(
                    b.as_ptr(),
                    dt.as_ptr().cast(),
                    rows,
                    vocab,
                    h,
                    sc.b_hidden.as_f32_ptr(),
                ))?,
                DeviceWeight::Q4 { data, scales } => check(oktin_embed_lookup_q4_batch(
                    data.as_ptr().cast(),
                    scales.as_ptr(),
                    dt.as_ptr().cast(),
                    rows,
                    vocab,
                    h,
                    sc.b_hidden.as_f32_ptr(),
                ))?,
            }
            for (i, layer) in self.layers.iter().enumerate() {
                let prev = if i == 0 {
                    std::ptr::null()
                } else {
                    sc.b_proj.as_f32_ptr()
                };
                check(oktin_residual_add_rmsnorm(
                    sc.b_hidden.as_f32_ptr(),
                    prev,
                    layer.in_norm.as_ptr(),
                    sc.b_normed.as_f32_ptr(),
                    rows,
                    h,
                    c.rms_eps,
                ))?;
                quantize_if_needed(
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    &[&layer.q_w, &layer.k_w, &layer.v_w],
                    rows,
                    h,
                )?;
                linear(
                    &layer.q_w,
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    sc.b_q.as_f32_ptr(),
                    rows,
                    (h, qdim),
                    self.decode_stream,
                )?;
                linear(
                    &layer.k_w,
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    sc.b_k.as_f32_ptr(),
                    rows,
                    (h, kvdim),
                    self.decode_stream,
                )?;
                linear(
                    &layer.v_w,
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    sc.b_v.as_f32_ptr(),
                    rows,
                    (h, kvdim),
                    self.decode_stream,
                )?;
                for (bias, buf, dim) in [
                    (&layer.q_b, &sc.b_q, qdim),
                    (&layer.k_b, &sc.b_k, kvdim),
                    (&layer.v_b, &sc.b_v, kvdim),
                ] {
                    if let Some(b) = bias {
                        check(oktin_add_bf16_bias_batch(
                            buf.as_f32_ptr(),
                            b.as_ptr(),
                            rows,
                            dim,
                        ))?;
                    }
                }
                let qn = layer
                    .q_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |v| v.as_ptr() as *const c_void);
                let kn = layer
                    .k_norm
                    .as_ref()
                    .map_or(std::ptr::null(), |v| v.as_ptr() as *const c_void);
                let ks = self
                    .k_scales
                    .get(i)
                    .map_or(std::ptr::null_mut(), |v| v.as_f32_ptr());
                let vs = self
                    .v_scales
                    .get(i)
                    .map_or(std::ptr::null_mut(), |v| v.as_f32_ptr());
                check(oktin_rope_kv_append_paged(
                    sc.b_q.as_f32_ptr(),
                    sc.b_k.as_f32_ptr(),
                    sc.b_v.as_f32_ptr(),
                    self.k_caches[i].as_ptr(),
                    self.v_caches[i].as_ptr(),
                    ks,
                    vs,
                    self.d_inv_freq.as_f32_ptr(),
                    dp.as_ptr().cast(),
                    ds.as_ptr().cast(),
                    rows,
                    c.num_heads as i32,
                    c.num_kv_heads as i32,
                    c.head_dim as i32,
                    c.rotary_dim as i32,
                    qn,
                    kn,
                    c.rms_eps,
                    mode,
                ))?;
                check(oktin_gqa_attention_kv_paged(
                    sc.b_q.as_f32_ptr(),
                    self.k_caches[i].as_ptr(),
                    self.v_caches[i].as_ptr(),
                    ks,
                    vs,
                    sc.b_attn.as_f32_ptr(),
                    dp.as_ptr().cast(),
                    dseq.as_ptr().cast(),
                    doff.as_ptr().cast(),
                    dpages.as_ptr().cast(),
                    block_size as i32,
                    rows,
                    c.num_heads as i32,
                    c.num_kv_heads as i32,
                    c.head_dim as i32,
                    1.0 / (c.head_dim as f32).sqrt(),
                    mode,
                ))?;
                quantize_if_needed(sc, sc.b_attn.as_f32_ptr(), &[&layer.o_w], rows, qdim)?;
                linear(
                    &layer.o_w,
                    sc,
                    sc.b_attn.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    rows,
                    (qdim, h),
                    self.decode_stream,
                )?;
                check(oktin_residual_add_rmsnorm(
                    sc.b_hidden.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    layer.post_norm.as_ptr(),
                    sc.b_normed.as_f32_ptr(),
                    rows,
                    h,
                    c.rms_eps,
                ))?;
                quantize_if_needed(
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    &[&layer.gate_w, &layer.up_w],
                    rows,
                    h,
                )?;
                linear(
                    &layer.gate_w,
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    sc.b_gate.as_f32_ptr(),
                    rows,
                    (h, inter),
                    self.decode_stream,
                )?;
                linear(
                    &layer.up_w,
                    sc,
                    sc.b_normed.as_f32_ptr(),
                    sc.b_up.as_f32_ptr(),
                    rows,
                    (h, inter),
                    self.decode_stream,
                )?;
                check(oktin_swiglu_silu_mul(
                    sc.b_gate.as_f32_ptr(),
                    sc.b_up.as_f32_ptr(),
                    sc.b_gate.as_f32_ptr(),
                    checked_elems(m, c.inter_dim)? as i32,
                ))?;
                quantize_if_needed(sc, sc.b_gate.as_f32_ptr(), &[&layer.down_w], rows, inter)?;
                linear(
                    &layer.down_w,
                    sc,
                    sc.b_gate.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    rows,
                    (inter, h),
                    self.decode_stream,
                )?;
            }
            if !self.layers.is_empty() {
                check(oktin_add_inplace_f32(
                    sc.b_hidden.as_f32_ptr(),
                    sc.b_proj.as_f32_ptr(),
                    checked_elems(m, c.hidden)? as i32,
                ))?;
            }
            if selected_count == 0 {
                check(oktin_cuda_stream_sync(self.decode_stream))?;
                guard.0 = std::ptr::null_mut();
                return Ok(Vec::new());
            }
            let n = as_i32(selected_count)?;
            let dselected = staged.selected.as_ref().ok_or("missing selected staging")?;
            let dlast = staged.last.as_ref().ok_or("missing hidden staging")?;
            let dnorm = staged.norm.as_ref().ok_or("missing norm staging")?;
            let dlogits = staged.logits.as_ref().ok_or("missing logits staging")?;
            let logits_len = checked_elems(selected_count, c.vocab)?;
            check(oktin_gather_f32_rows(
                sc.b_hidden.as_f32_ptr(),
                dlast.as_f32_ptr(),
                dselected.as_ptr().cast(),
                n,
                h,
            ))?;
            check(oktin_bf16_rmsnorm(
                dlast.as_f32_ptr(),
                self.final_norm_w.as_ptr(),
                dnorm.as_f32_ptr(),
                n,
                h,
                c.rms_eps,
            ))?;
            let head = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
            quantize_if_needed(sc, dnorm.as_f32_ptr(), &[head], n, h)?;
            linear(
                head,
                sc,
                dnorm.as_f32_ptr(),
                dlogits.as_f32_ptr(),
                n,
                (h, vocab),
                self.decode_stream,
            )?;
            check(oktin_cuda_memcpy_d2h_async(
                staged.host_logits.as_mut_ptr().cast(),
                dlogits.as_ptr(),
                logits_len * 4,
                self.decode_stream,
            ))?;
            check(oktin_cuda_stream_sync(self.decode_stream))?;
            let output = staged.host_logits[..logits_len]
                .chunks_exact(c.vocab)
                .map(|v| v.to_vec())
                .collect();
            oktin_protocol::zeroize_f32(&mut staged.host_logits);
            guard.0 = std::ptr::null_mut();
            Ok(output)
        }
    }
}

impl ResidentCudaEngine {
    fn clear_paged_pages(&mut self, block_size: usize, blocks: &[usize]) -> Result<(), String> {
        let (expected, count) = self
            .paged_config
            .ok_or("paged CUDA backend is not prepared")?;
        if block_size != expected || blocks.iter().any(|&b| b >= count) {
            return Err("invalid pages to clear".into());
        }
        self.check_paged_cache()?;
        self.paged_stream()?;
        let _guard = StreamGuard(self.decode_stream);
        self.zero_paged_staging_async()?;
        let c = &self.cfg;
        let (k_stride, v_stride, s_stride) = match self.paged_mode() {
            0 => (c.kv_dim * 2, c.kv_dim * 2, 0),
            1 => (c.kv_dim, c.kv_dim, c.num_kv_heads * 4),
            _ => (c.kv_dim, c.kv_dim / 2, c.num_kv_heads * 4),
        };
        for &block in blocks {
            let start = block * block_size;
            for (buffers, stride) in [
                (&self.k_caches, k_stride),
                (&self.v_caches, v_stride),
                (&self.k_scales, s_stride),
                (&self.v_scales, s_stride),
            ] {
                if stride == 0 {
                    continue;
                }
                for buf in buffers {
                    let offset = start.checked_mul(stride).ok_or("KV offset overflow")?;
                    let len = block_size
                        .checked_mul(stride)
                        .ok_or("KV page size overflow")?;
                    if offset.checked_add(len).is_none_or(|end| end > buf.bytes()) {
                        return Err("KV page exceeds allocation".into());
                    }
                    check(unsafe {
                        oktin_cuda_zero_async(
                            buf.as_ptr().byte_add(offset),
                            len,
                            self.decode_stream,
                        )
                    })?;
                }
            }
        }
        check(unsafe { oktin_cuda_stream_sync(self.decode_stream) })
    }
}

impl ResidentCudaEngine {
    /// Per-token bytes in K, V, K-scale and V-scale buffers respectively.
    fn snapshot_strides(&self) -> Result<[usize; 4], String> {
        let c = &self.cfg;
        let scales = c.num_kv_heads.checked_mul(4).ok_or("KV stride overflow")?;
        match self.paged_mode() {
            0 => {
                let size = c.kv_dim.checked_mul(2).ok_or("KV stride overflow")?;
                Ok([size, size, 0, 0])
            }
            1 => Ok([c.kv_dim, c.kv_dim, scales, scales]),
            _ if c.kv_dim % 2 == 0 => Ok([c.kv_dim, c.kv_dim / 2, scales, scales]),
            _ => Err("invalid packed KV dimensions".into()),
        }
    }

    fn validate_snapshot_shape(&self, block_size: usize) -> Result<usize, String> {
        let c = &self.cfg;
        if block_size == 0
            || block_size > c.max_seq
            || self.layers.is_empty()
            || self.cpu_layer_count() != 0
            || self.pipeline_bridge.is_some()
            || c.num_heads == 0
            || c.num_kv_heads == 0
            || !c.num_heads.is_multiple_of(c.num_kv_heads)
            || c.head_dim == 0
            || c.head_dim > 256
            || c.head_dim % 2 != 0
            || c.num_heads.checked_mul(c.head_dim) != Some(c.q_dim)
            || c.num_kv_heads.checked_mul(c.head_dim) != Some(c.kv_dim)
            || (c.rotary_dim != 0 && (c.rotary_dim > c.head_dim || c.rotary_dim % 2 != 0))
        {
            return Err("unsupported CUDA KV snapshot configuration".into());
        }
        if let Some((expected, count)) = self.paged_config {
            if expected != block_size {
                return Err("paged CUDA block size mismatch".into());
            }
            self.check_paged_shape(expected, count)?;
        }
        let strides = self.snapshot_strides()?;
        strides
            .iter()
            .try_fold(0usize, |total, stride| total.checked_add(*stride))
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(self.layers.len()))
            .ok_or_else(|| "KV snapshot size overflow".into())
    }

    // Geometry outlives memory pressure trims. Live buffers are required
    // only when a transfer actually begins, after kv_alloc.
    fn validate_snapshot_storage(&self) -> Result<(), String> {
        let c = &self.cfg;
        let strides = self.snapshot_strides()?;
        for (buffers, stride) in [
            (&self.k_caches, strides[0]),
            (&self.v_caches, strides[1]),
            (&self.k_scales, strides[2]),
            (&self.v_scales, strides[3]),
        ] {
            let expected = c
                .max_seq
                .checked_mul(stride)
                .ok_or("KV allocation size overflow")?;
            if (stride == 0 && !buffers.is_empty())
                || (stride != 0
                    && (buffers.len() != self.layers.len()
                        || buffers.iter().any(|b| b.bytes() != expected)))
            {
                return Err("CUDA KV buffers do not match the current configuration".into());
            }
        }
        Ok(())
    }

    fn validate_snapshot_blocks(
        &self,
        block_size: usize,
        blocks: &[usize],
    ) -> Result<usize, String> {
        let block_bytes = self.validate_snapshot_shape(block_size)?;
        self.validate_snapshot_storage()?;
        let tokens = blocks
            .len()
            .checked_mul(block_size)
            .ok_or("KV prefix size overflow")?;
        if tokens > self.cfg.max_seq {
            return Err("KV prefix exceeds context capacity".into());
        }
        if let Some((_, count)) = self.paged_config {
            let mut ids = HashSet::new();
            for &id in blocks {
                if id >= count || !ids.insert(id) {
                    return Err("invalid or duplicate KV page".into());
                }
            }
        } else if blocks.iter().copied().ne(0..blocks.len()) {
            return Err("contiguous KV snapshots require consecutive block IDs".into());
        }
        block_bytes
            .checked_mul(blocks.len())
            .ok_or_else(|| "KV snapshot size overflow".into())
    }

    /// Build and bound-check the entire copy plan before performing any DMA.
    fn snapshot_slices(
        &self,
        block_size: usize,
        blocks: &[usize],
    ) -> Result<Vec<(*mut c_void, usize)>, String> {
        let strides = self.snapshot_strides()?;
        let mut slices = Vec::new();
        let count = blocks
            .len()
            .checked_mul(self.layers.len())
            .and_then(|v| v.checked_mul(4))
            .ok_or("KV copy plan overflow")?;
        slices
            .try_reserve_exact(count)
            .map_err(|_| "KV copy plan allocation failed")?;
        for &block in blocks {
            let start = block.checked_mul(block_size).ok_or("KV offset overflow")?;
            for layer in 0..self.layers.len() {
                for (buffers, stride) in [
                    (&self.k_caches, strides[0]),
                    (&self.v_caches, strides[1]),
                    (&self.k_scales, strides[2]),
                    (&self.v_scales, strides[3]),
                ] {
                    if stride == 0 {
                        continue;
                    }
                    let buf = &buffers[layer];
                    let offset = start.checked_mul(stride).ok_or("KV offset overflow")?;
                    let len = block_size
                        .checked_mul(stride)
                        .ok_or("KV page size overflow")?;
                    if offset.checked_add(len).is_none_or(|end| end > buf.bytes()) {
                        return Err("KV page exceeds CUDA allocation".into());
                    }
                    // SAFETY: the offset and length are inside this live device allocation.
                    slices.push((unsafe { buf.as_ptr().byte_add(offset) }, len));
                }
            }
        }
        Ok(slices)
    }
}

impl oktin_backend::KvTransfer for ResidentCudaEngine {
    fn kv_layout(&self) -> Result<String, String> {
        self.validate_snapshot_shape(self.paged_config.map_or(1, |(block, _)| block))?;
        let c = &self.cfg;
        Ok(format!(
            "cuda:{}:{}:v1:layers={}:hidden={}:q={}:kv={}:heads={}:kv_heads={}:head_dim={}:rotary={}:rope={:08x}",
            if self.paged_config.is_some() {
                "paged"
            } else {
                "contiguous"
            },
            self.kv_quant.as_str(),
            self.layers.len(),
            c.hidden,
            c.q_dim,
            c.kv_dim,
            c.num_heads,
            c.num_kv_heads,
            c.head_dim,
            c.rotary_dim,
            c.rope_theta.to_bits()
        ))
    }

    fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String> {
        self.validate_snapshot_shape(block_size)
    }

    fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String> {
        let len = self.validate_snapshot_blocks(block_size, blocks)?;
        if self.paged_config.is_none()
            && self
                .cached_tokens
                .len()
                .max(self.snapshot_prefix_len.unwrap_or(0))
                < blocks.len() * block_size
        {
            return Err("contiguous CUDA KV prefix is not initialized".into());
        }
        let slices = self.snapshot_slices(block_size, blocks)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| "KV snapshot allocation failed")?;
        out.resize(len, 0);
        if slices.is_empty() {
            return Ok(out);
        }
        check(unsafe { oktin_cuda_synchronize() })?;
        self.paged_stream()?;
        let _guard = StreamGuard(self.decode_stream);
        let mut offset = 0;
        for (ptr, size) in slices {
            // SAFETY: the plan checked device ranges; the output stays alive until synchronization.
            check(unsafe {
                oktin_cuda_memcpy_d2h_async(
                    out.as_mut_ptr().add(offset).cast(),
                    ptr,
                    size,
                    self.decode_stream,
                )
            })?;
            offset += size;
        }
        check(unsafe { oktin_cuda_stream_sync(self.decode_stream) })?;
        Ok(out)
    }

    fn import_kv(
        &mut self,
        block_size: usize,
        blocks: &[usize],
        bytes: &[u8],
    ) -> Result<(), String> {
        let len = self.validate_snapshot_blocks(block_size, blocks)?;
        if bytes.len() != len {
            return Err("invalid KV snapshot size".into());
        }
        let slices = self.snapshot_slices(block_size, blocks)?;
        if self.paged_config.is_none() {
            // A failed DMA must not leave the old prefix marked valid.
            self.clear_kv();
        }
        if !slices.is_empty() {
            check(unsafe { oktin_cuda_synchronize() })?;
            self.paged_stream()?;
            let _guard = StreamGuard(self.decode_stream);
            let mut offset = 0;
            for (ptr, size) in slices {
                // SAFETY: the plan checked device ranges; the input stays alive until synchronization.
                check(unsafe {
                    oktin_cuda_memcpy_h2d_async(
                        ptr,
                        bytes.as_ptr().add(offset).cast(),
                        size,
                        self.decode_stream,
                    )
                })?;
                offset += size;
            }
            check(unsafe { oktin_cuda_stream_sync(self.decode_stream) })?;
        }
        if self.paged_config.is_none() {
            self.snapshot_prefix_len = Some(blocks.len() * block_size);
        }
        Ok(())
    }
}

impl PagedBackend for ResidentCudaEngine {
    fn prepare_paged(&mut self, block_size: usize, num_blocks: usize) -> Result<(), String> {
        self.check_paged_shape(block_size, num_blocks)?;
        self.ensure_kv_allocated().map_err(|e| e.to_string())?;
        self.paged_stream()?;
        self.wipe_paged_staging()?;
        self.clear_kv();
        self.paged_config = Some((block_size, num_blocks));
        Ok(())
    }

    fn forward_batch(&mut self, batch: &PagedBatch) -> Result<Vec<Vec<f32>>, String> {
        let result = self.forward_paged_inner(batch);
        self.finish_paged(result)
    }

    fn clear_pages(&mut self, block_size: usize, blocks: &[usize]) -> Result<(), String> {
        let result = self.clear_paged_pages(block_size, blocks);
        self.finish_paged(result)
    }

    fn trim_paged_scratch(&mut self) -> usize {
        if self.paged_scratch.is_none() && self.prefill_scratch.is_none() {
            return 0;
        }
        if self.wipe_paged_staging().is_err() {
            self.paged_config = None;
            return 0;
        }
        let staging = self.paged_scratch.as_ref().map_or(0, |s| {
            s.buffers()
                .into_iter()
                .flatten()
                .map(DeviceBuf::bytes)
                .sum()
        });
        let prefill = self.prefill_scratch.as_ref().map_or(0, |s| {
            prefill_buffers(s).into_iter().map(DeviceBuf::bytes).sum()
        });
        self.visual_graphs.clear();
        self.paged_scratch = None;
        self.prefill_scratch = None;
        staging + prefill
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&x| super::super::f32_to_bf16_bits(x).to_le_bytes())
            .collect()
    }
    fn norm(n: usize) -> DeviceBuf {
        DeviceBuf::upload_bytes(&bf16(&vec![1.0; n])).unwrap()
    }
    fn weight(rows: usize, cols: usize, phase: f32) -> DeviceWeight {
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + i / cols * 7) as f32 * 0.037 + phase).sin()) * 0.035)
            .collect();
        DeviceWeight::upload_bf16(&bf16(&values)).unwrap()
    }
    fn engine() -> ResidentCudaEngine {
        engine_with_mode(oktin_protocol::KvMode::Bf16)
    }
    fn engine_with_mode(mode: oktin_protocol::KvMode) -> ResidentCudaEngine {
        let cfg = ResidentConfig {
            hidden: 64,
            q_dim: 64,
            kv_dim: 32,
            inter_dim: 64,
            vocab: 16,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 16,
        };
        let layers = (0..2)
            .map(|i| {
                let p = i as f32 * 0.3;
                ResidentLayerWeights {
                    in_norm: norm(64),
                    q_w: weight(64, 64, p),
                    q_b: None,
                    q_norm: Some(norm(32)),
                    k_w: weight(32, 64, p + 0.1),
                    k_b: None,
                    k_norm: Some(norm(32)),
                    v_w: weight(32, 64, p + 0.2),
                    v_b: None,
                    o_w: weight(64, 64, p + 0.3),
                    post_norm: norm(64),
                    gate_w: weight(64, 64, p + 0.4),
                    up_w: weight(64, 64, p + 0.5),
                    down_w: weight(64, 64, p + 0.6),
                }
            })
            .collect();
        let mut engine = ResidentCudaEngine::new_with_kv_quant(
            cfg,
            weight(16, 64, 0.7),
            norm(64),
            None,
            layers,
            mode,
        )
        .unwrap();
        engine.use_cuda_graph = false;
        engine
    }
    fn advance(engine: &mut ResidentCudaEngine, tokens: &[u32], start: usize) -> Vec<f32> {
        for (i, &token) in tokens.iter().enumerate() {
            engine.forward_token(token, start + i).unwrap();
        }
        engine.last_logits().unwrap()
    }
    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() < 0.003,
                "logit {i}: paged={a} sequential={b}"
            );
        }
    }

    #[test]
    fn adaptive_speculation_preserves_cuda_greedy_tokens() {
        let prompt = [1u32, 2, 1, 2, 1, 2];
        let mut reference = engine();
        let mut expected = Vec::new();
        reference
            .generate_stream(&prompt, 8, None, |token| {
                expected.push(token);
                true
            })
            .unwrap();

        let mut ngram = engine();
        let mut got_ngram = Vec::new();
        ngram
            .generate_ngram_speculative_stream_with_policy(
                &prompt,
                8,
                None,
                oktin_protocol::SpeculativeOptions {
                    draft_k: 4,
                    adaptive: true,
                },
                &mut || false,
                |token| {
                    got_ngram.push(token);
                    true
                },
            )
            .unwrap();
        assert_eq!(got_ngram, expected);

        let mut target = engine();
        let mut draft = engine();
        let mut got_draft = Vec::new();
        target
            .generate_speculative_stream_with_policy(
                &mut draft,
                &prompt,
                8,
                None,
                oktin_protocol::SpeculativeOptions {
                    draft_k: 4,
                    adaptive: true,
                },
                |token| {
                    got_draft.push(token);
                    true
                },
            )
            .unwrap();
        assert_eq!(got_draft, expected);
    }

    fn staging_addresses(engine: &ResidentCudaEngine) -> Vec<usize> {
        let scratch = engine.paged_scratch.as_ref().unwrap();
        [
            &scratch.tokens,
            &scratch.positions,
            &scratch.slots,
            &scratch.seqs,
            &scratch.offsets,
            &scratch.pages,
            &scratch.selected,
            &scratch.last,
            &scratch.norm,
            &scratch.logits,
        ]
        .iter()
        .map(|b| b.as_ref().unwrap().as_ptr() as usize)
        .collect()
    }

    fn assert_staging_zeroed(engine: &ResidentCudaEngine) {
        let staged = engine.paged_scratch.as_ref().unwrap();
        let sc = engine.prefill_scratch.as_ref().unwrap();
        let mut buffers: Vec<&DeviceBuf> = [
            &staged.tokens,
            &staged.positions,
            &staged.slots,
            &staged.seqs,
            &staged.offsets,
            &staged.pages,
            &staged.selected,
            &staged.last,
            &staged.norm,
            &staged.logits,
        ]
        .iter()
        .filter_map(|b| b.as_ref())
        .collect();
        buffers.extend([
            &sc.b_tokens,
            &sc.b_hidden,
            &sc.b_normed,
            &sc.b_q,
            &sc.b_k,
            &sc.b_v,
            &sc.b_attn,
            &sc.b_proj,
            &sc.b_gate,
            &sc.b_up,
            &sc.b_x_pairs,
            &sc.b_x_scales,
            &sc.b_x_bias,
        ]);
        for buf in buffers {
            let mut raw = vec![255u8; buf.bytes()];
            let rc =
                unsafe { oktin_cuda_memcpy_d2h(raw.as_mut_ptr().cast(), buf.as_ptr(), raw.len()) };
            assert_eq!(rc, 0);
            assert!(raw.iter().all(|&b| b == 0), "staging buffer was not wiped");
        }
        assert!(staged.host_logits.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn snapshot_restores_contiguous_cuda_cache_and_reset() {
        use oktin_backend::{ComputeBackend, KvTransfer};
        let mut source = engine();
        let mut restored = engine();
        source.prefill(&[1, 2, 3, 4]).unwrap();
        let snapshot = source.export_kv(2, &[0, 1]).unwrap();
        let layout = restored.kv_layout().unwrap();
        restored.trim();
        assert_eq!(restored.kv_layout().unwrap(), layout);
        assert!(restored.import_kv(2, &[0, 1], &snapshot).is_err());
        restored.kv_alloc(6).unwrap();
        restored.import_kv(2, &[0, 1], &snapshot).unwrap();
        assert!(restored.decode_step(5, 4).is_err()); // token history is required for the penalty
        restored.restore_prefix_tokens(&[1, 2, 3, 4]).unwrap();
        let got = restored.decode_step(5, 4).unwrap();
        let expected = source.decode_step(5, 4).unwrap();
        close(&got, &expected);
        close(
            &restored.decode_step(6, 5).unwrap(),
            &source.decode_step(6, 5).unwrap(),
        );
        assert_eq!(
            restored.export_kv(2, &[0, 1, 2]).unwrap(),
            source.export_kv(2, &[0, 1, 2]).unwrap()
        );
        assert!(source.export_kv(2, &[1, 0]).is_err());
        assert!(
            source
                .import_kv(2, &[1], &snapshot[..snapshot.len() / 2])
                .is_err()
        );
        restored.import_kv(2, &[], &[]).unwrap();
        assert!(restored.export_kv(2, &[0]).is_err());
    }

    #[test]
    fn snapshot_reexports_contiguous_cuda_prefix_without_token_history_when_penalty_is_disabled() {
        use oktin_backend::{ComputeBackend, KvTransfer};
        let mut source = engine();
        let mut restored = engine();
        source.repetition_penalty = 1.0;
        restored.repetition_penalty = 1.0;
        source.prefill(&[1, 2, 3, 4]).unwrap();
        let snapshot = source.export_kv(2, &[0, 1]).unwrap();
        let layout = restored.kv_layout().unwrap();
        restored.trim();
        assert_eq!(restored.kv_layout().unwrap(), layout);
        assert!(restored.import_kv(2, &[0, 1], &snapshot).is_err());
        restored.kv_alloc(6).unwrap();
        restored.import_kv(2, &[0, 1], &snapshot).unwrap();
        restored.decode_step(5, 4).unwrap();
        restored.decode_step(6, 5).unwrap();
        assert_eq!(restored.export_kv(2, &[0, 1]).unwrap(), snapshot);
        assert_eq!(
            restored.export_kv(2, &[0, 1, 2]).unwrap().len(),
            snapshot.len() * 3 / 2
        );
    }

    #[test]
    fn snapshot_restores_fragmented_pages_for_every_kv_mode() {
        use oktin_backend::KvTransfer;
        use oktin_protocol::KvMode;
        for mode in [
            KvMode::Bf16,
            KvMode::Q8,
            KvMode::K8V4,
            KvMode::Turbo,
            KvMode::Affine8,
            KvMode::Affine4,
        ] {
            let mut source = engine_with_mode(mode);
            let mut cold = engine_with_mode(mode);
            source.prepare_paged(2, 8).unwrap();
            cold.prepare_paged(2, 8).unwrap();
            let batch = |tokens: Vec<u32>,
                         positions: Vec<usize>,
                         pages: Vec<usize>,
                         logits_rows: Vec<usize>| PagedBatch {
                block_size: 2,
                seq_indices: vec![0; tokens.len()],
                tokens,
                positions,
                block_tables: vec![pages],
                logits_rows,
            };
            source
                .forward_batch(&batch(
                    vec![1, 2, 3, 4],
                    vec![0, 1, 2, 3],
                    vec![4, 1],
                    vec![],
                ))
                .unwrap();
            source
                .forward_batch(&batch(vec![8, 9], vec![0, 1], vec![6], vec![]))
                .unwrap();
            let unrelated = source.export_kv(2, &[6]).unwrap();
            let snapshot = source.export_kv(2, &[4, 1]).unwrap();
            assert_eq!(snapshot.len(), 2 * source.kv_block_bytes(2).unwrap());
            source.import_kv(2, &[5, 2], &snapshot).unwrap();
            assert_eq!(source.export_kv(2, &[5, 2]).unwrap(), snapshot);
            assert_eq!(source.export_kv(2, &[6]).unwrap(), unrelated);
            let restored = source
                .forward_batch(&batch(vec![5], vec![4], vec![5, 2, 7], vec![0]))
                .unwrap();
            let expected = cold
                .forward_batch(&batch(
                    vec![1, 2, 3, 4, 5],
                    vec![0, 1, 2, 3, 4],
                    vec![0, 3, 7],
                    vec![4],
                ))
                .unwrap();
            close(&restored[0], &expected[0]);
            assert!(
                source
                    .import_kv(2, &[4], &snapshot[..snapshot.len() / 2 - 1])
                    .is_err()
            );
            assert!(source.import_kv(2, &[4, 4], &snapshot).is_err());
            assert!(
                source
                    .import_kv(2, &[8], &snapshot[..snapshot.len() / 2])
                    .is_err()
            );
            assert!(source.export_kv(3, &[4]).is_err());
            assert_eq!(source.export_kv(2, &[6]).unwrap(), unrelated);
        }
    }

    #[test]
    fn mixed_prefill_decode_matches_independent_sequences_and_clears_pages() {
        let mut paged = engine();
        let mut a = engine();
        let mut b = engine();
        paged.prepare_paged(2, 8).unwrap();
        let prefix = PagedBatch {
            block_size: 2,
            tokens: vec![1],
            positions: vec![0],
            seq_indices: vec![0],
            block_tables: vec![vec![3, 1]],
            logits_rows: vec![],
        };
        assert!(paged.forward_batch(&prefix).unwrap().is_empty());
        let first = PagedBatch {
            block_size: 2,
            tokens: vec![2, 3],
            positions: vec![1, 0],
            seq_indices: vec![0, 1],
            block_tables: vec![vec![3, 1], vec![5, 2]],
            logits_rows: vec![0, 1],
        };
        let out = paged.forward_batch(&first).unwrap();
        close(&out[0], &advance(&mut a, &[1, 2], 0));
        close(&out[1], &advance(&mut b, &[3], 0));
        let second = PagedBatch {
            block_size: 2,
            tokens: vec![4, 5, 6],
            positions: vec![2, 1, 2],
            seq_indices: vec![0, 1, 1],
            block_tables: vec![vec![3, 1], vec![5, 2]],
            logits_rows: vec![0, 2],
        };
        let out = paged.forward_batch(&second).unwrap();
        close(&out[0], &advance(&mut a, &[4], 2));
        close(&out[1], &advance(&mut b, &[5, 6], 1));
        let addresses = staging_addresses(&paged);
        let invalid = PagedBatch {
            block_size: 2,
            tokens: vec![99],
            positions: vec![3],
            seq_indices: vec![0],
            block_tables: vec![vec![3, 1]],
            logits_rows: vec![0],
        };
        assert!(paged.forward_batch(&invalid).is_err());
        assert_staging_zeroed(&paged);
        let intermediate = PagedBatch {
            block_size: 2,
            tokens: vec![9],
            positions: vec![3],
            seq_indices: vec![0],
            block_tables: vec![vec![3, 1]],
            logits_rows: vec![],
        };
        assert!(paged.forward_batch(&intermediate).unwrap().is_empty());
        assert_eq!(staging_addresses(&paged), addresses);
        paged.clear_pages(2, &[3, 1]).unwrap();
        assert_staging_zeroed(&paged);
        let page_bytes = 2 * paged.cfg.kv_dim * 2;
        for cache in paged.k_caches.iter().chain(&paged.v_caches) {
            for page in [3usize, 1] {
                let mut raw = vec![255u8; page_bytes];
                let rc = unsafe {
                    oktin_cuda_memcpy_d2h(
                        raw.as_mut_ptr().cast(),
                        cache.as_ptr().byte_add(page * page_bytes),
                        page_bytes,
                    )
                };
                assert_eq!(rc, 0);
                assert!(raw.iter().all(|&v| v == 0));
            }
        }
        let reuse = PagedBatch {
            block_size: 2,
            tokens: vec![7, 8],
            positions: vec![0, 3],
            seq_indices: vec![0, 1],
            block_tables: vec![vec![3, 1], vec![5, 2]],
            logits_rows: vec![0, 1],
        };
        let out = paged.forward_batch(&reuse).unwrap();
        assert_eq!(staging_addresses(&paged), addresses);
        close(&out[0], &advance(&mut engine(), &[7], 0));
        close(&out[1], &advance(&mut b, &[8], 3));
        assert!(paged.trim_paged_scratch() > 0);
        assert!(paged.paged_scratch.is_none());
        assert!(paged.prefill_scratch.is_none());
        let after_trim = PagedBatch {
            block_size: 2,
            tokens: vec![10],
            positions: vec![4],
            seq_indices: vec![0],
            block_tables: vec![vec![5, 2, 7]],
            logits_rows: vec![0],
        };
        let out = paged.forward_batch(&after_trim).unwrap();
        close(&out[0], &advance(&mut b, &[10], 4));
    }
}
