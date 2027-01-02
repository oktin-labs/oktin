//! Shared representation of a packed step. A row is one input token, not one
//! sequence. A decode row and chunks of other prompts may share the same step.

#[derive(Debug, Default)]
pub struct PagedBatch {
    pub block_size: usize,
    pub tokens: Vec<u32>,
    pub positions: Vec<usize>,
    /// Indices into block_tables, one contiguous group per sequence.
    pub seq_indices: Vec<usize>,
    /// Physical page IDs in causal order, only full read-only prefix pages may alias.
    pub block_tables: Vec<Vec<usize>>,
    /// Rows whose logits are needed, in output order. Intermediate prompt
    /// chunks produce no logits. The last prompt row predicts the first token.
    pub logits_rows: Vec<usize>,
}

impl PagedBatch {
    /// Translate a row after validating the batch.
    pub fn slot(&self, row: usize) -> usize {
        let pos = self.positions[row];
        let page = self.block_tables[self.seq_indices[row]][pos / self.block_size];
        page * self.block_size + pos % self.block_size
    }

    pub fn validate(&self, capacity_tokens: usize, vocab_size: usize) -> Result<(), String> {
        let n = self.tokens.len();
        if self.block_size == 0
            || n == 0
            || self.positions.len() != n
            || self.seq_indices.len() != n
        {
            return Err("invalid packed row dimensions".into());
        }
        if self.logits_rows.iter().any(|&r| r >= n)
            || !self.logits_rows.windows(2).all(|p| p[0] < p[1])
            || self.tokens.iter().any(|&t| t as usize >= vocab_size)
        {
            return Err("invalid token or logits row".into());
        }
        self.validate_positions()?;
        self.validate_pages(capacity_tokens / self.block_size)
    }

    fn validate_pages(&self, capacity: usize) -> Result<(), String> {
        // Every token row writes its destination. A shared physical page
        // must be part of the same immutable prefix in each table.
        let writes: std::collections::HashSet<_> = (0..self.tokens.len())
            .map(|r| self.block_tables[self.seq_indices[r]][self.positions[r] / self.block_size])
            .collect();
        let mut placement = std::collections::HashMap::new();
        for table in &self.block_tables {
            let mut parent = None;
            for (depth, &id) in table.iter().enumerate() {
                if id >= capacity {
                    return Err("KV page out of range".into());
                }
                if let Some(old) = placement.insert(id, (depth, parent))
                    && (old != (depth, parent) || writes.contains(&id))
                {
                    return Err("writable or inconsistent shared KV page".into());
                }
                parent = Some(id);
            }
        }
        Ok(())
    }

    fn validate_positions(&self) -> Result<(), String> {
        let mut previous = None;
        let mut seen = std::collections::HashSet::new();
        for (&idx, &pos) in self.seq_indices.iter().zip(&self.positions) {
            let Some(table) = self.block_tables.get(idx) else {
                return Err("invalid sequence index".into());
            };
            if pos / self.block_size >= table.len() {
                return Err("missing KV page".into());
            }
            if !seen.insert(idx) && previous != Some((idx, pos)) {
                return Err("non-contiguous packed sequence".into());
            }
            previous = Some((idx, pos.saturating_add(1)));
        }
        Ok(())
    }
}

/// A single scheduling loop owns the backend and all physical pages. The
/// caller retains the tables across steps and only recycles finished pages.
pub trait PagedBackend: Send {
    /// Release disposable step storage while preserving every live KV page.
    fn trim_paged_scratch(&mut self) -> usize;

    fn prepare_paged(&mut self, block_size: usize, num_blocks: usize) -> Result<(), String>;
    fn forward_batch(&mut self, batch: &PagedBatch) -> Result<Vec<Vec<f32>>, String>;
    fn clear_pages(&mut self, block_size: usize, blocks: &[usize]) -> Result<(), String>;
}
