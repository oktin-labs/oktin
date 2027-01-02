//! CUDA-native ModelOpt text inference, using Edge's JSON IPC contract.
use crate::parse_flag_value;
use oktin_backend::math::{SamplingConfig, sample_logits};
use oktin_cuda::qwen4::{MAX_ROWS, MAX_SLOTS, Model, Tensors, VOCAB};
use oktin_daemon::batching::BatchOptions;
use oktin_ipc::{IpcServer, IpcStream, Method, Request, escape_json as esc};
use oktin_loader::qwen4::Checkpoint;
use oktin_protocol::ZdrPolicy;
use oktin_tokenizer::qwen4::{END, EOT, FINISH, THINK, Tokenizer};
use std::io::{BufReader, Write};
use std::path::Path;
use std::sync::{
    Arc,
    mpsc::{SyncSender, sync_channel},
};
use std::thread;
use std::time::{Duration, Instant};
mod wire;
use wire::Output;

struct Weights(Checkpoint);
impl Tensors for Weights {
    fn mapped_tensor(
        &self,
        name: &str,
        ty: &str,
        dims: &[usize],
    ) -> Result<Option<Box<dyn AsRef<[u8]> + Send + Sync>>, String> {
        Ok(Some(Box::new(self.0.mapped_tensor(name, ty, dims)?)))
    }
    fn tensor(&self, name: &str, ty: &str, dims: &[usize]) -> Result<&[u8], String> {
        self.0.tensor(name, ty, dims)
    }
}

struct Job {
    prompt: Vec<u32>,
    tenant: Option<String>,
    sampling: SamplingConfig,
    rng: u64,
    out: Output,
}
struct Active {
    job: Job,
    pos: usize,
    next: Option<u32>,
}
#[derive(Default)]
struct Cache {
    tenant: Option<String>,
    prompt: Vec<u32>,
    checkpoints: [Option<(usize, Vec<f32>)>; 3],
    age: u64,
}
impl Cache {
    fn best(&self, tenant: Option<&str>, prompt: &[u32]) -> Option<(usize, usize)> {
        if self.tenant.is_none() || self.tenant.as_deref() != tenant {
            return None;
        }
        self.checkpoints
            .iter()
            .enumerate()
            .filter_map(|(bank, item)| {
                let end = item.as_ref()?.0;
                (prompt.get(..end) == self.prompt.get(..end) && end <= self.prompt.len())
                    .then_some((bank, end))
            })
            .max_by_key(|(_, n)| *n)
    }
}
struct Slot {
    cache: Cache,
    active: Option<Active>,
}
fn emit(a: &mut Active, scores: &[f32], tok: &Tokenizer) -> Result<bool, String> {
    if scores.len() != VOCAB || scores.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite model output".into());
    }
    let id = sample_logits(scores, &a.job.sampling, &mut a.job.rng);
    a.next = Some(id);
    Ok(a.job.out.push(id, tok, a.job.sampling.max_tokens))
}
fn admit(
    model: &mut Model,
    slots: &mut [Slot],
    mut job: Job,
    tok: &Tokenizer,
    age: u64,
) -> Result<(), String> {
    let (slot, s) = slots
        .iter_mut()
        .enumerate()
        .filter(|(_, s)| s.active.is_none())
        .max_by_key(|(_, s)| {
            (
                s.cache
                    .best(job.tenant.as_deref(), &job.prompt)
                    .map_or(0, |p| p.1),
                std::cmp::Reverse(s.cache.age),
            )
        })
        .ok_or("no available slot")?;
    let mut pos = 0;
    let mut hit = None;
    if let Some((bank, end)) = s.cache.best(job.tenant.as_deref(), &job.prompt) {
        pos = model.restore(slot, bank)?;
        if pos != end {
            return Err("checkpoint metadata mismatch".into());
        }
        job.out.cached = end;
        if end == job.prompt.len() {
            hit = Some(bank)
        }
        for mark in &mut s.cache.checkpoints {
            if mark.as_ref().is_some_and(|(n, _)| *n > end) {
                *mark = None;
            }
        }
    } else {
        model.reset(slot, s.cache.tenant.is_some())?;
        s.cache = Cache::default();
    }
    s.cache.age = age;
    s.cache.tenant.clone_from(&job.tenant);
    if job.tenant.is_some() {
        s.cache.prompt.clone_from(&job.prompt)
    }
    let mut active = Active {
        job,
        pos,
        next: None,
    };
    if let Some(bank) = hit
        && emit(
            &mut active,
            &s.cache.checkpoints[bank].as_ref().unwrap().1,
            tok,
        )?
    {
        return Ok(());
    }
    s.active = Some(active);
    Ok(())
}

fn execute(
    model: &mut Model,
    slots: &mut [Slot],
    budget: usize,
    tok: &Tokenizer,
) -> Result<(), String> {
    // Equal-width panels share projections and routed experts. Decode rows
    // are always advanced once before the next chunked prefill iteration.
    let mut groups = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    let prefill = slots
        .iter()
        .filter(|s| s.active.as_ref().is_some_and(|a| a.next.is_none()))
        .count();
    let decode = slots.iter().filter(|s| s.active.is_some()).count() - prefill;
    let width = (budget - decode) / prefill.max(1);
    for (i, s) in slots.iter().enumerate() {
        if let Some(a) = &s.active {
            let n = if a.next.is_some() {
                1
            } else {
                (a.job.prompt.len() - a.pos).min(width)
            };
            groups.entry(n).or_default().push(i);
        }
    }
    for (n, rows) in groups {
        let mut ids = Vec::with_capacity(n * rows.len());
        let mut need = false;
        for &i in &rows {
            let a = slots[i].active.as_ref().unwrap();
            if let Some(id) = a.next {
                ids.push(id);
                need = true;
            } else {
                ids.extend_from_slice(&a.job.prompt[a.pos..a.pos + n]);
                let remaining = a.job.prompt.len() - a.pos - n;
                need |= remaining == 0 || (a.job.tenant.is_some() && remaining <= width);
            }
        }
        // Prompt boundaries retain full logits so a future cache hit may
        // change its sampling policy. Only greedy decode can skip the copy.
        let greedy = rows.iter().all(|&i| {
            let a = slots[i].active.as_ref().unwrap();
            a.next.is_some() && a.job.sampling.temperature == 0.
        });
        let (scores, picks) = if greedy {
            (Vec::new(), model.greedy(&rows, &ids)?)
        } else {
            (model.step(&rows, &ids, need)?, Vec::new())
        };
        for (r, &i) in rows.iter().enumerate() {
            let slot = &mut slots[i];
            let a = slot.active.as_mut().unwrap();
            a.pos += n;
            let at_prompt = a.next.is_none();
            let ready = a.pos >= a.job.prompt.len();
            if at_prompt && need && a.job.tenant.is_some() {
                // Keep both a common boundary and its continuation. After
                // restoring a shorter prefix, longer marks are invalidated.
                let bank = if ready {
                    0
                } else if slot.cache.checkpoints[1].is_none() {
                    1
                } else {
                    2
                };
                model.checkpoint(i, bank)?;
                slot.cache.checkpoints[bank] =
                    Some((a.pos, scores[r * VOCAB..(r + 1) * VOCAB].to_vec()));
            }
            let done = if greedy {
                a.next = Some(picks[r]);
                a.job.out.push(picks[r], tok, a.job.sampling.max_tokens)
            } else {
                ready && emit(a, &scores[r * VOCAB..(r + 1) * VOCAB], tok)?
            };
            if done {
                if a.job.tenant.is_none() {
                    model.reset(i, true)?;
                }
                slot.active = None;
            }
        }
    }
    Ok(())
}
pub(super) fn serve(
    args: &[String],
    path: &Path,
    socket: &Path,
    policy: ZdrPolicy,
) -> Result<(), String> {
    if !matches!(
        parse_flag_value(args, "--device").as_deref(),
        Some("gpu" | "cuda" | "auto")
    ) {
        return Err("Qwen4 NVFP4 requires --device gpu".into());
    }
    let cfg = BatchOptions::parse(args, None)?.resolve(131072)?;
    let count = cfg.scheduler.max_num_seqs;
    let ctx = cfg.max_model_len;
    let queue = cfg.scheduler.max_queue_depth;
    if count > MAX_SLOTS || ctx > 133120 || cfg.capacity() < count * ctx || queue > 256 {
        return Err(
            "Qwen4 requires 1–4 complete KV slots, <=133120 tokens per slot and queue depth <=256"
                .into(),
        );
    }
    if policy.allow_kv_spill
        || args.iter().any(|s| s.starts_with("--kv-cache-ssd"))
        || parse_flag_value(args, "--speculative").is_some_and(|v| v != "off")
    {
        return Err("Qwen4 supports in-memory caching and non-speculative generation only".into());
    }
    let budget = if args
        .iter()
        .any(|s| s.starts_with("--max-num-batched-tokens"))
    {
        cfg.scheduler.max_num_batched_tokens
    } else {
        MAX_ROWS
    };
    if !(count..=MAX_ROWS).contains(&budget) {
        return Err("Qwen4 requires a batch token budget between the slot count and 4096".into());
    }
    let shared =
        policy.allow_prefix_cache && args.iter().any(|s| s == "--prefix-cache-single-tenant");
    let tok = Arc::new(Tokenizer::load(path)?);
    let weights = Weights(Checkpoint::open(path)?);
    let flash = weights.0.variant() == oktin_loader::qwen4::Variant::FlashNext;
    if flash != tok.is_flash() {
        return Err("checkpoint and tokenizer family differ".into());
    }
    let mut model = if flash {
        Model::load_flash(&weights, ctx, count)?
    } else {
        Model::load(&weights, ctx, count)?
    };
    drop(weights);
    let server = Arc::new(IpcServer::bind_at(socket).map_err(|e| e.to_string())?);
    let (sender, rx) = sync_channel::<Job>(queue);
    for _ in 0..(count + queue).min(32) {
        let tok = tok.clone();
        let server = server.clone();
        let tx = sender.clone();
        thread::spawn(move || {
            while let Ok(conn) = server.accept() {
                let _ = wire::request(conn, &tok, ctx, &tx, policy.allow_prefix_cache, shared);
            }
        });
    }
    drop(sender);
    let mut slots: Vec<_> = (0..count)
        .map(|_| Slot {
            cache: Cache::default(),
            active: None,
        })
        .collect();
    eprintln!(
        "Qwen4 ready on {} (CUDA, {count} slots, context {ctx}, budget {budget}, prefix reuse {})",
        socket.display(),
        policy.allow_prefix_cache
    );
    let mut clock = 0u64;
    loop {
        let idle = slots.iter().all(|s| s.active.is_none());
        let free = slots.iter().filter(|s| s.active.is_none()).count();
        let mut pending = Vec::new();
        if idle {
            pending.push(rx.recv().map_err(|_| "IPC stopped")?);
        }
        let until = Instant::now() + Duration::from_millis(3);
        while pending.len() < free {
            let job = if idle {
                rx.recv_timeout(until.saturating_duration_since(Instant::now()))
                    .ok()
            } else {
                rx.try_recv().ok()
            };
            let Some(job) = job else { break };
            pending.push(job);
        }
        for job in pending {
            clock += 1;
            admit(&mut model, &mut slots, job, &tok, clock)?;
        }
        execute(&mut model, &mut slots, budget, &tok)?;
    }
}

#[cfg(test)]
mod tests {
    use super::Cache;
    #[test]
    fn only_restore_matching_tenant_and_prefix() {
        let c = Cache {
            prompt: vec![1, 2, 3],
            tenant: Some("a".into()),
            checkpoints: [Some((3, vec![])), Some((2, vec![])), None],
            age: 0,
        };
        assert_eq!(c.best(None, &[1, 2, 3]), None);
        assert_eq!(c.best(Some("b"), &[1, 2, 3]), None);
        assert_eq!(c.best(Some("a"), &[1, 2, 3, 4]), Some((0, 3)));
        assert_eq!(c.best(Some("a"), &[1, 2, 4]), Some((1, 2)));
        assert_eq!(c.best(Some("a"), &[1]), None);
        assert_eq!(c.best(Some("a"), &[1, 4, 3]), None);
        assert_eq!(Cache { tenant: None, ..c }.best(None, &[1, 2, 3]), None);
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;
    use oktin_backend::math::argmax_f32;

    #[test]
    #[ignore = "requires a Blackwell GPU and OKTIN_QWEN4_MODEL"]
    fn greedy_decode_matches_full_vocabulary_after_restore() -> Result<(), String> {
        let path = std::env::var("OKTIN_QWEN4_MODEL").map_err(|e| e.to_string())?;
        let mut model = Model::load(&Weights(Checkpoint::open(Path::new(&path))?), 4096, 4)?;
        // Different positions exercise both the dense graph and sparse fallback.
        for (i, len) in [0, 1, 3, 2046].into_iter().enumerate() {
            if len > 0 {
                model.step(&[i], &vec![13 + i as u32; len], false)?;
            }
        }
        for order in [&[0, 1, 2, 3][..], &[2, 1, 0], &[1, 0], &[0]] {
            let ids = (0..order.len()).map(|i| 42 + i as u32).collect::<Vec<_>>();
            for _ in 0..6 {
                for &slot in order {
                    model.checkpoint(slot, 0)?;
                }
                let logits = model.step(order, &ids, true)?;
                for &slot in order {
                    model.restore(slot, 0)?;
                }
                let picks = model.greedy(order, &ids)?;
                for (p, scores) in picks.iter().zip(logits.as_chunks::<VOCAB>().0) {
                    assert!(scores.iter().all(|v| v.is_finite()));
                    assert_eq!(*p, argmax_f32(scores));
                }
            }
        }
        Ok(())
    }
}
