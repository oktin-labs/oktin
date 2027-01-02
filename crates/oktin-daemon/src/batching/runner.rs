use super::*;
use oktin_scheduler::continuous::ContinuousSchedulerConfig;

pub(super) struct Runner<B> {
    pub(super) config: ContinuousSchedulerConfig,
    pub(super) inbox: Arc<Inbox>,
    pub(super) backend: B,
    pub(super) snapshots: Option<PrefixSnapshots>,
    pub(super) measure: fn(&B) -> [usize; 4],
    pub(super) active: Vec<Job>,
    pub(super) pages: PagedKvAllocator,
}

impl<B: PagedBackend + KvTransfer> Runner<B> {
    pub(super) fn update_memory(&self) {
        let values = (self.measure)(&self.backend);
        *self.inbox.memory.lock().unwrap_or_else(|e| e.into_inner()) = values;
    }

    pub(super) fn run(&mut self) {
        while self.wait_for_work() {
            if let Err(e) = self.step() {
                self.shutdown(&e);
                return;
            }
        }
        self.shutdown("model shutting down");
    }

    fn wait_for_work(&self) -> bool {
        let q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        let q = self
            .inbox
            .wake
            .wait_while(q, |q| {
                !q.stopped && self.active.is_empty() && q.pending.is_empty() && q.trim.is_empty()
            })
            .unwrap_or_else(|e| e.into_inner());
        !q.stopped
    }

    // Reserve room for each accepted continuation, but materialize only the
    // pages actually written. A decode can never be stranded with a full pool.
    fn admit(&mut self) -> Result<(), String> {
        let mut q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        if std::mem::take(&mut q.revoke_snapshots) {
            self.snapshots = None;
        }
        q.pending.retain_mut(|job| {
            if job.cancel.load(Ordering::Acquire) {
                job.finished = Some(End::Cancelled);
                return false;
            }
            true
        });
        let size = self.config.block_size;
        let outstanding: usize = self
            .active
            .iter()
            .map(|j| j.reservation(size) - j.table.block_ids.len())
            .sum();
        let mut remaining = self
            .pages
            .free_count()
            .checked_sub(outstanding)
            .ok_or("KV reservations exceed capacity")?;
        while self.active.len() < self.config.max_num_seqs {
            let Some(job) = q.pending.front() else {
                break;
            };
            let leader = job.leader(&self.active, size, self.snapshots.is_some());
            let ready = leader.filter(|(i, n)| self.active[*i].table.total_tokens >= n * size);
            let needed = job.reservation(size) - ready.map_or(0, |(_, n)| n);
            if needed > remaining {
                break;
            }
            remaining -= needed;
            let mut job = q.pending.pop_front().unwrap();
            if let Some((i, n)) = ready {
                job.share(&mut self.pages, &self.active[i], n)?;
            } else if let Some((i, n)) = leader {
                job.follow = Some((self.active[i].cancel.clone(), n));
            }
            self.active.push(job);
        }
        let trims = std::mem::take(&mut q.trim);
        drop(q);
        if !trims.is_empty() {
            let freed = self
                .backend
                .trim_paged_scratch()
                .saturating_add(self.snapshots.as_ref().map_or(0, PrefixSnapshots::trim_ram));
            self.update_memory();
            for reply in trims {
                let _ = reply.0.set(freed);
            }
        }
        self.inbox
            .running
            .store(self.active.len(), Ordering::Relaxed);
        Ok(())
    }

    // Followers are always younger than their leader. Publish completed
    // pages before sampling, since EOS may retire the leader immediately.
    fn attach_followers(&mut self) -> Result<(), String> {
        for i in 0..self.active.len() {
            let (older, tail) = self.active.split_at_mut(i);
            let job = &mut tail[0];
            let Some((id, count)) = &job.follow else {
                continue;
            };
            match older.iter().find(|j| Arc::ptr_eq(&j.cancel, id)) {
                Some(leader) if leader.table.total_tokens >= count * self.config.block_size => {
                    job.share(&mut self.pages, leader, *count)?;
                    job.follow = None;
                }
                None => job.follow = None,
                _ => (),
            }
        }
        Ok(())
    }

    fn pack(&mut self) -> Result<PagedBatch, String> {
        let mut batch = PagedBatch {
            block_size: self.config.block_size,
            ..Default::default()
        };
        let counts: Vec<_> = self
            .active
            .iter()
            .filter(|j| j.follow.is_none())
            .map(|j| (j.table.total_tokens, j.prompt_len))
            .collect();
        let mut plan = self.config.plan_packed(&counts).into_iter();
        for (i, job) in self.active.iter_mut().enumerate() {
            let rows = if job.follow.is_some() {
                0
            } else {
                plan.next().ok_or("missing packed row plan")?
            };
            let start = job.table.total_tokens;
            let end = start + rows;
            for _ in start..end {
                self.pages.append_token(&mut job.table)?;
            }
            batch.tokens.extend_from_slice(&job.tokens[start..end]);
            batch.positions.extend(start..end);
            batch.seq_indices.extend(std::iter::repeat_n(i, rows));
            batch.block_tables.push(job.table.block_ids.clone());
            if end == job.tokens.len() && rows > 0 {
                batch.logits_rows.push(batch.tokens.len() - 1);
            }
        }
        Ok(batch)
    }

    pub(super) fn step(&mut self) -> Result<(), String> {
        self.retire()?;
        let previous = self.active.len();
        self.admit()?;
        self.attach_followers()?;
        if cfg!(feature = "kv-ssd") {
            self.restore(previous)?;
        }
        if self.active.is_empty() {
            return Ok(());
        }
        let mut batch = self.pack()?;
        self.inbox
            .free
            .store(self.pages.free_count(), Ordering::Relaxed);
        self.inbox
            .peak
            .fetch_max(batch.block_tables.len(), Ordering::Relaxed);
        let result = self.backend.forward_batch(&batch);
        oktin_protocol::zeroize_u32(&mut batch.tokens);
        let logits = result?;
        self.attach_followers()?;
        if cfg!(feature = "kv-ssd") {
            self.publish();
        }
        self.sample_rows(&batch, logits)?;
        self.retire()?;
        self.update_memory();
        Ok(())
    }

    fn restore(&mut self, previous: usize) -> Result<(), String> {
        let Some(cache) = &self.snapshots else {
            return Ok(());
        };
        for job in &mut self.active[previous..] {
            if job.follow.is_none()
                && job.table.total_tokens == 0
                && let Some((count, bytes)) = cache.lookup(&job.tokens)
            {
                job.table = self.pages.allocate_seq(count)?;
                self.backend
                    .import_kv(self.config.block_size, &job.table.block_ids, &bytes)?;
                job.checkpoint = count;
                job.output.cached.store(count, Ordering::Release);
            }
        }
        Ok(())
    }

    fn publish(&mut self) {
        let Some(cache) = &self.snapshots else { return };
        let block = self.config.block_size;
        for job in &mut self.active {
            if job.tokens.len() != job.prompt_len || job.cancel.load(Ordering::Acquire) {
                continue;
            }
            let available = job.table.total_tokens.min(cache.cacheable(job.prompt_len));
            let end = available / block * block;
            // Group writes to avoid one fsync per page during prefill.
            if end <= job.checkpoint
                || (end - job.checkpoint < 1024 && job.table.total_tokens < job.prompt_len)
            {
                continue;
            }
            if let Err(e) = job.publish(cache, &mut self.backend, block, end) {
                eprintln!("KV snapshot skipped: {e}");
            }
        }
    }

    fn sample_rows(&mut self, batch: &PagedBatch, mut logits: Vec<Vec<f32>>) -> Result<(), String> {
        let valid = logits.len() == batch.logits_rows.len() && logits.iter().all(|l| !l.is_empty());
        for (i, row) in logits.iter_mut().enumerate() {
            if valid {
                let seq = batch.seq_indices[batch.logits_rows[i]];
                self.active[seq].sample(row);
            }
            oktin_protocol::zeroize_f32(row);
        }
        if !valid {
            return Err("incorrect number or shape of logits rows".into());
        }
        Ok(())
    }

    fn checkpoint_cancelled(&mut self, i: usize) {
        let Some(cache) = &self.snapshots else { return };
        let job = &mut self.active[i];
        if job.table.total_tokens > job.prompt_len
            || !matches!(job.finished, None | Some(End::Cancelled))
        {
            return;
        }
        let flag = Arc::downgrade(&job.cancel);
        let mut requests = self
            .inbox
            .checkpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(idx) = requests.iter().position(|p| p.ptr_eq(&flag)) else {
            return;
        };
        requests.swap_remove(idx);
        drop(requests);
        let block = self.config.block_size;
        let end = (job.table.total_tokens / block * block).min(cache.cacheable(job.prompt_len));
        if end > job.checkpoint
            && let Err(e) = job.publish(cache, &mut self.backend, block, end)
        {
            eprintln!("cancelled prefill checkpoint skipped: {e}");
        }
    }

    fn retire(&mut self) -> Result<(), String> {
        for i in (0..self.active.len()).rev() {
            if self.active[i].cancel.load(Ordering::Acquire) {
                if cfg!(feature = "kv-ssd") {
                    self.checkpoint_cancelled(i);
                }
                self.active[i].finished = Some(End::Cancelled);
            }
            let job = &mut self.active[i];
            if job.finished.is_none() {
                continue;
            }
            let retired: Vec<_> = job
                .table
                .block_ids
                .iter()
                .copied()
                .filter(|&id| self.pages.is_exclusive(id))
                .collect();
            if !retired.is_empty() {
                self.backend.clear_pages(self.config.block_size, &retired)?;
            }
            self.pages.deallocate(&mut job.table, true);
            self.active.remove(i);
        }
        self.inbox
            .running
            .store(self.active.len(), Ordering::Relaxed);
        self.inbox
            .free
            .store(self.pages.free_count(), Ordering::Relaxed);
        Ok(())
    }

    // After any failed device operation do not recycle potentially dirty pages.
    fn shutdown(&mut self, reason: &str) {
        let mut q = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.stopped = true;
        q.trim.clear();
        let pending = std::mem::take(&mut q.pending);
        drop(q);
        for mut job in self.active.drain(..).chain(pending) {
            if !job.table.block_ids.is_empty() {
                let _ = self
                    .backend
                    .clear_pages(self.config.block_size, &job.table.block_ids);
            }
            job.finished = Some(End::Failed(reason.into()));
        }
        self.inbox.running.store(0, Ordering::Relaxed);
        // No jobs own pages after shutdown; the stopped service cannot reuse them.
        self.inbox
            .free
            .store(self.config.total_kv_blocks, Ordering::Relaxed);
    }
}

impl<B> Drop for Runner<B> {
    fn drop(&mut self) {
        // The inbox is also held by the service. An unexpected owner exit
        // must close it and wake queued clients even if run() did not return.
        let mut queue = self.inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
        queue.stopped = true;
        queue.trim.clear();
        queue.pending.clear();
        self.inbox.running.store(0, Ordering::Relaxed);
        self.inbox
            .free
            .store(self.config.total_kv_blocks, Ordering::Relaxed);
    }
}

impl Job {
    fn publish(
        &mut self,
        cache: &PrefixSnapshots,
        backend: &mut dyn KvTransfer,
        block: usize,
        end: usize,
    ) -> Result<(), String> {
        let ids = &self.table.block_ids[self.checkpoint / block..end / block];
        cache.extend(backend, &self.tokens[..end], self.checkpoint, ids)?;
        self.checkpoint = end;
        Ok(())
    }

    fn leader(
        &self,
        older: &[Job],
        block: usize,
        private_deployment: bool,
    ) -> Option<(usize, usize)> {
        let scope = self.scope?;
        older
            .iter()
            .enumerate()
            .filter(|(_, job)| private_deployment || job.scope == Some(scope))
            .filter_map(|(i, j)| {
                let max = self.prompt_len.saturating_sub(1).min(j.prompt_len);
                let common = self.tokens[..max]
                    .iter()
                    .zip(&j.tokens)
                    .take_while(|(a, b)| a == b)
                    .count()
                    / block;
                (common > 0).then_some((i, common))
            })
            .max_by_key(|&(i, n)| (n, std::cmp::Reverse(i)))
    }
    fn share(
        &mut self,
        pages: &mut PagedKvAllocator,
        leader: &Job,
        n: usize,
    ) -> Result<(), String> {
        for &id in &leader.table.block_ids[..n] {
            if !pages.retain_block(id) {
                return Err("expired prefix page".into());
            }
            self.table.block_ids.push(id);
        }
        self.table.total_tokens = n * pages.block_size();
        self.output
            .cached
            .store(self.table.total_tokens, Ordering::Release);
        Ok(())
    }
}
