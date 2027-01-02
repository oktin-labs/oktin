use super::{End, Stream};
use crate::{DaemonState, StreamEmitter, format_guarded_done, write_ndjson_line};
use oktin_ipc::{IpcStream, TokenUsage, format_cancelled, format_error, format_progress};
use std::sync::{Arc, Mutex, atomic::Ordering};
use std::time::Instant;

impl Stream {
    pub(crate) fn emit(
        self,
        state: &DaemonState,
        writer: &Arc<Mutex<IpcStream>>,
        id: &str,
        mut emitter: StreamEmitter,
        prompt_len: usize,
        started: Instant,
    ) {
        let admitted = format_progress(id, "admitted", 0, "queued");
        if write_ndjson_line(writer, &admitted).is_err() {
            self.cancel.store(true, Ordering::Release);
            return;
        }
        let mut usage = TokenUsage {
            prompt_tokens: prompt_len as u64,
            cached_tokens: 0,
            output_tokens: 0,
            ttft_ms: 0,
        };
        let mut ttft_us = 0;
        let terminal = loop {
            let token = match self.output.recv() {
                Ok(t) => t,
                Err(reason) => break reason,
            };
            if usage.output_tokens == 0 {
                ttft_us = crate::telemetry::elapsed_us(started);
                usage.ttft_ms = ttft_us / 1_000;
            }
            usage.output_tokens += 1;
            if !emitter.emit_token(writer, id, state.tokenizer.as_ref(), token) {
                break End::Done;
            }
        };
        usage.cached_tokens = self.output.cached.load(Ordering::Acquire) as u64;
        if matches!(terminal, End::Done | End::LoopGuard) {
            state.inference.completed(
                prompt_len,
                usage.cached_tokens as usize,
                usage.output_tokens as usize,
                ttft_us,
                crate::telemetry::elapsed_us(started),
            );
        }
        let line = finish_frame(terminal, &mut emitter, writer, id, usage);
        let _ = write_ndjson_line(writer, &line);
    }
}

fn finish_frame(
    terminal: End,
    emitter: &mut StreamEmitter,
    writer: &Arc<Mutex<IpcStream>>,
    id: &str,
    usage: TokenUsage,
) -> String {
    match terminal {
        End::Done | End::LoopGuard => {
            let _ = emitter.flush(writer, id);
            format_guarded_done(id, usage, terminal == End::LoopGuard)
        }
        End::Cancelled => format_cancelled(id, id),
        End::Failed(reason) => format_error(id, "inference_failed", &reason),
    }
}
