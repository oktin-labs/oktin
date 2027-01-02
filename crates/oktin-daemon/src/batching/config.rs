use oktin_scheduler::continuous::ContinuousSchedulerConfig;

/// Server options are resolved once, before allocating the model.
#[derive(Default)]
pub struct BatchOptions {
    pub context: Option<usize>,
    sessions: Option<usize>,
    budget: Option<usize>,
    queue: Option<usize>,
    block: Option<usize>,
    capacity: Option<usize>,
    pub enabled: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    pub max_model_len: usize,
    pub scheduler: ContinuousSchedulerConfig,
}

impl BatchConfig {
    pub fn capacity(&self) -> usize {
        self.scheduler.total_kv_blocks * self.scheduler.block_size
    }
}

fn positive(flag: &str, raw: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| format!("{flag} requires a positive integer"))
}

impl BatchOptions {
    fn field(&mut self, flag: &str) -> Option<&mut Option<usize>> {
        Some(match flag {
            "--ctx" | "--max-model-len" => &mut self.context,
            "--parallel" | "--max-num-seqs" => &mut self.sessions,
            "--max-num-batched-tokens" => &mut self.budget,
            "--max-queue-depth" => &mut self.queue,
            "--block-size" => &mut self.block,
            "--kv-cache-tokens" => &mut self.capacity,
            _ => return None,
        })
    }

    pub fn parse(args: &[String], env_parallel: Option<&str>) -> Result<Self, String> {
        let mut opts = Self::default();
        let mut iter = args.iter().map(String::as_str);
        while let Some(arg) = iter.next() {
            if arg == "--" {
                break;
            }
            let (flag, inline) = arg
                .split_once('=')
                .map_or((arg, None), |(k, v)| (k, Some(v)));
            match flag {
                "--enable-chunked-prefill" => {
                    opts.enabled = true;
                    continue;
                }
                "--socket" | "--model" | "--device" | "--quant" | "--kv-quant" | "--gpu-layers"
                | "--mode" | "--memory-guard" | "--draft-model" | "--speculative"
                | "--speculative-k" | "--zdr-mode" | "--devices" | "--gpu-split"
                | "--kv-cache-ssd" | "--kv-cache-scope" | "--kv-cache-ssd-mib"
                | "--kv-cache-ram-mib" => {
                    if inline.is_none() {
                        iter.next();
                    }
                    continue;
                }
                _ => {}
            }
            let Some(dest) = opts.field(flag) else {
                continue;
            };
            Self::read_value(dest, flag, inline.or_else(|| iter.next()))?;
            opts.enabled |= flag != "--ctx";
        }
        opts.apply_environment(env_parallel)?;
        Ok(opts)
    }

    fn read_value(dest: &mut Option<usize>, flag: &str, value: Option<&str>) -> Result<(), String> {
        let raw = value.ok_or_else(|| format!("missing value for {flag}"))?;
        if dest.is_some() {
            return Err(format!("duplicate {flag} or its alias"));
        }
        *dest = Some(if matches!(flag, "--ctx" | "--max-model-len") {
            crate::parse_ctx_value(raw)?
        } else {
            positive(flag, raw)?
        });
        Ok(())
    }

    fn apply_environment(&mut self, env_parallel: Option<&str>) -> Result<(), String> {
        if self.sessions.is_none()
            && let Some(n) = env_parallel
        {
            self.sessions = Some(positive("OKTIN_MAX_CONCURRENT", n)?);
            self.enabled |= self.sessions != Some(1);
        }
        Ok(())
    }

    pub fn resolve(&self, default_context: usize) -> Result<BatchConfig, String> {
        let max_model_len = self.context.unwrap_or(default_context);
        let max_num_seqs = self.sessions.unwrap_or(1);
        let max_num_batched_tokens = self.budget.unwrap_or(256.max(max_num_seqs));
        let block_size = self.block.unwrap_or(16);
        if max_num_batched_tokens < max_num_seqs {
            return Err("--max-num-batched-tokens must be at least --max-num-seqs".into());
        }
        let full = max_model_len
            .div_ceil(block_size)
            .checked_mul(max_num_seqs)
            .ok_or("KV capacity overflow")?;
        let total_kv_blocks = self.capacity.map_or(full, |n| n / block_size);
        if max_model_len < 2 {
            return Err("context needs room for at least one input and one output token".into());
        }
        let capacity = total_kv_blocks
            .checked_mul(block_size)
            .ok_or("KV capacity overflow")?;
        if capacity < max_model_len || capacity > i32::MAX as usize {
            return Err("KV pool must fit at least one full context in whole blocks and fit 32-bit device indices".into());
        }
        if max_num_seqs > total_kv_blocks {
            return Err(
                "KV pool needs at least one block per sequence; increase --kv-cache-tokens".into(),
            );
        }
        Ok(BatchConfig {
            max_model_len,
            scheduler: ContinuousSchedulerConfig {
                max_num_seqs,
                max_num_batched_tokens,
                max_queue_depth: self.queue.unwrap_or(32),
                block_size,
                total_kv_blocks,
            },
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn parse(flags: &str) -> Result<BatchOptions, String> {
        BatchOptions::parse(
            &flags
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
            Some("2"),
        )
    }
    #[test]
    fn cli_overrides_environment_and_reuses_context_validation() {
        let options = parse("--max-num-seqs 5 --max-model-len=513 --max-num-batched-tokens=32 --kv-cache-tokens 1024").unwrap();
        let cfg = options.resolve(2048).unwrap();
        assert_eq!(cfg.max_model_len, 513);
        assert_eq!(cfg.scheduler.max_num_seqs, 5);
        assert_eq!(cfg.scheduler.total_kv_blocks, 64);
        assert_eq!(cfg.scheduler.max_num_batched_tokens, 32);
        assert_eq!(
            parse("--parallel=4 --ctx 257")
                .unwrap()
                .resolve(10)
                .unwrap()
                .capacity(),
            1088
        );
        assert_eq!(
            parse("")
                .unwrap()
                .resolve(2048)
                .unwrap()
                .scheduler
                .max_num_seqs,
            2
        );
    }
    #[test]
    fn invalid_or_conflicting_limits_are_rejected() {
        for args in [
            "--parallel 2 --max-num-seqs 3",
            "--max-num-seqs 0",
            "--max-num-seqs -1",
            "--max-num-seqs",
            "--ctx 256 --max-model-len 128",
            "--block-size 0",
            "--ctx 4096 --kv-cache-tokens 4000",
            "--max-num-seqs 3 --max-num-batched-tokens 2",
            "--max-model-len 1048577",
            "--max-queue-depth 0",
            "--kv-cache-tokens 18446744073709551615",
        ] {
            assert!(parse(args).and_then(|o| o.resolve(2048)).is_err(), "{args}");
        }
    }
}

#[test]
fn options_keep_legacy_defaults_and_skip_other_flag_values() {
    let args = [
        "--model",
        "--parallel",
        "--ctx=900",
        "--",
        "--max-num-seqs",
        "7",
    ]
    .map(str::to_string);
    let opts = BatchOptions::parse(&args, None).unwrap();
    assert_eq!(opts.context, Some(900));
    assert!(!opts.enabled);
    let opts = BatchOptions::parse(&["--enable-chunked-prefill".into()], None).unwrap();
    assert!(opts.enabled);
    assert_eq!(opts.resolve(64).unwrap().scheduler.max_num_seqs, 1);
    assert!(BatchOptions::parse(&[], Some("oops")).is_err());
}
