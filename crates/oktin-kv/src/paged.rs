//! Paged block-table KV cache allocator inspired by vLLM's PagedAttention.
//!
//! Manages a fixed pool of physical KV blocks with FIFO free-list allocation,
//! reference counting for shared prefix blocks, slot-mapping generation for
//! prefill/decode kernels, and optional strict zero-data-retention accounting.

use std::collections::VecDeque;

/// Metadata for a single physical KV cache block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedBlock {
    pub block_id: usize,
    pub ref_count: usize,
    pub num_tokens: usize,
}

/// Logical-to-physical block mapping for a single sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedBlockTable {
    pub block_ids: Vec<usize>,
    pub total_tokens: usize,
}

/// Snapshot of allocator capacity and lifetime accounting counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    pub block_size: usize,
    pub total_allocations: u64,
    pub total_deallocations: u64,
    pub zeroized_blocks: u64,
}

/// Fixed-pool paged KV block allocator with refcounting and ZDR accounting.
pub struct PagedKvAllocator {
    blocks: Vec<PagedBlock>,
    free_list: VecDeque<usize>,
    block_size: usize,
    total_allocations: u64,
    total_deallocations: u64,
    zeroized_blocks: u64,
}

impl PagedKvAllocator {
    /// Creates a new allocator with `num_blocks` physical blocks of `block_size` tokens each.
    ///
    /// `block_size` is clamped to at least `1`.
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        let block_size = block_size.max(1);
        let blocks = (0..num_blocks)
            .map(|block_id| PagedBlock {
                block_id,
                ref_count: 0,
                num_tokens: 0,
            })
            .collect();
        let free_list = (0..num_blocks).collect();
        Self {
            blocks,
            free_list,
            block_size,
            total_allocations: 0,
            total_deallocations: 0,
            zeroized_blocks: 0,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_count(&self) -> usize {
        self.free_list.len()
    }

    /// Returns `true` if the allocator currently has enough free blocks for `num_tokens`.
    pub fn can_allocate(&self, num_tokens: usize) -> bool {
        let blocks_needed = num_tokens.div_ceil(self.block_size);
        self.free_list.len() >= blocks_needed
    }

    /// Allocates physical blocks for a sequence of `num_tokens` tokens.
    ///
    /// Returns `Err` without mutating allocator state if there are insufficient free blocks.
    pub fn allocate_seq(&mut self, num_tokens: usize) -> Result<PagedBlockTable, &'static str> {
        let blocks_needed = num_tokens.div_ceil(self.block_size);
        if self.free_list.len() < blocks_needed {
            return Err("insufficient free KV blocks");
        }

        let mut block_ids = Vec::with_capacity(blocks_needed);
        for i in 0..blocks_needed {
            let block_id = self
                .free_list
                .pop_front()
                .ok_or("insufficient free KV blocks")?;
            let remaining = num_tokens.saturating_sub(i * self.block_size);
            let block_tokens = remaining.min(self.block_size);
            let block = &mut self.blocks[block_id];
            block.ref_count = 1;
            block.num_tokens = block_tokens;
            self.total_allocations = self.total_allocations.saturating_add(1);
            block_ids.push(block_id);
        }

        Ok(PagedBlockTable {
            block_ids,
            total_tokens: num_tokens,
        })
    }

    /// Returns `true` if appending one more token to `table` will succeed.
    pub fn can_append(&self, table: &PagedBlockTable) -> bool {
        let target_blocks = table
            .total_tokens
            .saturating_add(1)
            .div_ceil(self.block_size);
        if target_blocks > table.block_ids.len() {
            self.free_list.len() >= target_blocks - table.block_ids.len()
        } else {
            true
        }
    }

    /// Appends one token slot to `table`, allocating a new block when crossing a `block_size`
    /// boundary. Returns the physical slot index `block_id * block_size + offset`.
    pub fn append_token(&mut self, table: &mut PagedBlockTable) -> Result<usize, &'static str> {
        let token_idx = table.total_tokens;
        let block_idx = token_idx / self.block_size;
        let offset = token_idx % self.block_size;

        let block_id = if let Some(&existing_id) = table.block_ids.get(block_idx) {
            if existing_id >= self.blocks.len() || self.blocks[existing_id].ref_count == 0 {
                return Err("invalid or unallocated block_id in table");
            }
            existing_id
        } else {
            let new_id = self
                .free_list
                .pop_front()
                .ok_or("insufficient free KV blocks")?;
            let block = &mut self.blocks[new_id];
            block.ref_count = 1;
            block.num_tokens = 0;
            self.total_allocations = self.total_allocations.saturating_add(1);
            table.block_ids.push(new_id);
            new_id
        };

        self.blocks[block_id].num_tokens = offset + 1;
        table.total_tokens = token_idx.saturating_add(1);
        Ok(block_id * self.block_size + offset)
    }

    /// Computes physical KV slot indices for a prefill range `[start_pos, start_pos + num_tokens)`.
    ///
    /// Any logical position beyond `table.block_ids` maps to `-1`.
    pub fn slot_mapping_for_prefill(
        &self,
        table: &PagedBlockTable,
        start_pos: usize,
        num_tokens: usize,
    ) -> Vec<i32> {
        let mut slots = Vec::with_capacity(num_tokens);
        for i in 0..num_tokens {
            let pos = start_pos.saturating_add(i);
            let block_idx = pos / self.block_size;
            let offset = pos % self.block_size;
            let slot = table
                .block_ids
                .get(block_idx)
                .filter(|&&id| id < self.blocks.len())
                .and_then(|&id| {
                    id.checked_mul(self.block_size)
                        .and_then(|base| base.checked_add(offset))
                        .and_then(|s| i32::try_from(s).ok())
                })
                .unwrap_or(-1);
            slots.push(slot);
        }
        slots
    }

    /// Returns the physical KV slot index for the most recently stored decode token,
    /// or `None` if `table` is empty or unmapped.
    pub fn slot_mapping_for_decode(&self, table: &PagedBlockTable) -> Option<i32> {
        if table.total_tokens == 0 {
            return None;
        }
        let last_pos = table.total_tokens - 1;
        let block_idx = last_pos / self.block_size;
        let offset = last_pos % self.block_size;
        let &block_id = table.block_ids.get(block_idx)?;
        if block_id >= self.blocks.len() {
            return None;
        }
        let slot = block_id.checked_mul(self.block_size)?.checked_add(offset)?;
        i32::try_from(slot).ok()
    }

    /// Flattens multiple block tables into a row-major tensor padded with `-1` to the
    /// length of the longest table.
    pub fn padded_block_tables(tables: &[&PagedBlockTable]) -> Vec<i32> {
        let max_len = tables.iter().map(|t| t.block_ids.len()).max().unwrap_or(0);
        let mut out = Vec::with_capacity(tables.len() * max_len);
        for table in tables {
            for &block_id in &table.block_ids {
                out.push(i32::try_from(block_id).unwrap_or(-1));
            }
            let pad = max_len - table.block_ids.len();
            out.extend(std::iter::repeat_n(-1, pad));
        }
        out
    }

    /// Increments the reference count on an active block.
    ///
    /// Returns `false` if `block_id` is out of range or not currently allocated.
    pub fn retain_block(&mut self, block_id: usize) -> bool {
        let Some(block) = self.blocks.get_mut(block_id) else {
            return false;
        };
        if block.ref_count == 0 {
            return false;
        }
        block.ref_count = block.ref_count.saturating_add(1);
        true
    }

    /// Decrements the reference count on an active block.
    ///
    /// When the reference count reaches `0`, the block is cleared and returned to the
    /// free queue. If `strict_zdr` is `true`, `zeroized_blocks` is incremented.
    pub fn release_block(&mut self, block_id: usize, strict_zdr: bool) -> bool {
        let Some(block) = self.blocks.get_mut(block_id) else {
            return false;
        };
        if block.ref_count == 0 {
            return false;
        }
        block.ref_count -= 1;
        if block.ref_count == 0 {
            block.num_tokens = 0;
            self.free_list.push_back(block_id);
            self.total_deallocations = self.total_deallocations.saturating_add(1);
            if strict_zdr {
                self.zeroized_blocks = self.zeroized_blocks.saturating_add(1);
            }
        }
        true
    }

    /// Only the final owner may clear a physical page.
    pub fn is_exclusive(&self, id: usize) -> bool {
        self.blocks.get(id).is_some_and(|b| b.ref_count == 1)
    }

    /// Releases every block referenced by `table` and resets the table to empty.
    pub fn deallocate(&mut self, table: &mut PagedBlockTable, strict_zdr: bool) {
        let block_ids = std::mem::take(&mut table.block_ids);
        for block_id in block_ids {
            self.release_block(block_id, strict_zdr);
        }
        table.total_tokens = 0;
    }

    /// Returns a snapshot of allocator capacity and accounting statistics.
    pub fn stats(&self) -> PagedKvStats {
        let total_blocks = self.blocks.len();
        let free_blocks = self.free_list.len();
        PagedKvStats {
            total_blocks,
            free_blocks,
            used_blocks: total_blocks.saturating_sub(free_blocks),
            block_size: self.block_size,
            total_allocations: self.total_allocations,
            total_deallocations: self.total_deallocations,
            zeroized_blocks: self.zeroized_blocks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_block_size_to_at_least_one() {
        let alloc = PagedKvAllocator::new(4, 0);
        assert_eq!(alloc.block_size(), 1);
        assert_eq!(alloc.num_blocks(), 4);
        assert_eq!(alloc.free_count(), 4);
    }

    #[test]
    fn allocate_and_deallocate_roundtrip() {
        let mut alloc = PagedKvAllocator::new(4, 4);
        assert!(alloc.can_allocate(9));

        let mut table = alloc.allocate_seq(9).unwrap();
        assert_eq!(table.block_ids, vec![0, 1, 2]);
        assert_eq!(table.total_tokens, 9);
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.blocks[0].num_tokens, 4);
        assert_eq!(alloc.blocks[1].num_tokens, 4);
        assert_eq!(alloc.blocks[2].num_tokens, 1);

        let stats = alloc.stats();
        assert_eq!(stats.total_blocks, 4);
        assert_eq!(stats.used_blocks, 3);
        assert_eq!(stats.free_blocks, 1);
        assert_eq!(stats.total_allocations, 3);
        assert_eq!(stats.total_deallocations, 0);
        assert_eq!(stats.zeroized_blocks, 0);

        alloc.deallocate(&mut table, false);
        assert!(table.block_ids.is_empty());
        assert_eq!(table.total_tokens, 0);
        assert_eq!(alloc.free_count(), 4);

        let stats = alloc.stats();
        assert_eq!(stats.used_blocks, 0);
        assert_eq!(stats.free_blocks, 4);
        assert_eq!(stats.total_deallocations, 3);
        assert_eq!(stats.zeroized_blocks, 0);
    }

    #[test]
    fn append_token_across_block_boundaries_and_slots() {
        let mut alloc = PagedKvAllocator::new(3, 2);
        let mut table = alloc.allocate_seq(0).unwrap();

        assert!(alloc.can_append(&table));
        assert_eq!(alloc.append_token(&mut table).unwrap(), 0); // block 0, offset 0
        assert_eq!(alloc.blocks[0].num_tokens, 1);
        assert_eq!(table.total_tokens, 1);

        assert!(alloc.can_append(&table));
        assert_eq!(alloc.append_token(&mut table).unwrap(), 1); // block 0, offset 1
        assert_eq!(alloc.blocks[0].num_tokens, 2);
        assert_eq!(alloc.free_count(), 2);

        // Crosses into block 1
        assert!(alloc.can_append(&table));
        assert_eq!(alloc.append_token(&mut table).unwrap(), 2); // block 1, offset 0
        assert_eq!(table.block_ids, vec![0, 1]);
        assert_eq!(alloc.blocks[1].num_tokens, 1);
        assert_eq!(alloc.free_count(), 1);

        assert_eq!(alloc.append_token(&mut table).unwrap(), 3); // block 1, offset 1
        assert_eq!(alloc.append_token(&mut table).unwrap(), 4); // block 2, offset 0
        assert_eq!(alloc.append_token(&mut table).unwrap(), 5); // block 2, offset 1
        assert_eq!(alloc.free_count(), 0);
        assert!(!alloc.can_append(&table));
        assert!(alloc.append_token(&mut table).is_err());
        assert_eq!(table.total_tokens, 6);
        assert_eq!(table.block_ids, vec![0, 1, 2]);
    }

    #[test]
    fn oom_backpressure_does_not_leak_blocks() {
        let mut alloc = PagedKvAllocator::new(3, 4);
        assert!(alloc.can_allocate(12));
        assert!(!alloc.can_allocate(13));

        let err = alloc.allocate_seq(13).unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(alloc.free_count(), 3);
        assert_eq!(alloc.stats().total_allocations, 0);

        let mut ok = alloc.allocate_seq(8).unwrap();
        assert_eq!(alloc.free_count(), 1);
        assert!(alloc.allocate_seq(5).is_err());
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.stats().total_allocations, 2);

        alloc.deallocate(&mut ok, false);
        assert_eq!(alloc.free_count(), 3);
    }

    #[test]
    fn shared_block_refcounting_and_zdr() {
        let mut alloc = PagedKvAllocator::new(2, 4);
        assert!(!alloc.retain_block(0));
        assert!(!alloc.release_block(0, true));
        assert!(!alloc.retain_block(99));
        assert!(!alloc.release_block(99, true));

        let mut seq_a = alloc.allocate_seq(4).unwrap();
        let shared = seq_a.block_ids[0];
        assert_eq!(shared, 0);
        assert_eq!(alloc.blocks[shared].ref_count, 1);

        assert!(alloc.retain_block(shared));
        assert_eq!(alloc.blocks[shared].ref_count, 2);

        let mut seq_b = PagedBlockTable {
            block_ids: vec![shared],
            total_tokens: 4,
        };

        // Releasing seq_a decrements refcount to 1; block stays allocated and un-zeroized.
        alloc.deallocate(&mut seq_a, true);
        assert_eq!(alloc.blocks[shared].ref_count, 1);
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.stats().zeroized_blocks, 0);

        // Releasing seq_b drops refcount to 0; block returns to queue and increments zeroized_blocks.
        alloc.deallocate(&mut seq_b, true);
        assert_eq!(alloc.blocks[shared].ref_count, 0);
        assert_eq!(alloc.blocks[shared].num_tokens, 0);
        assert_eq!(alloc.free_count(), 2);
        assert_eq!(alloc.stats().total_deallocations, 1);
        assert_eq!(alloc.stats().zeroized_blocks, 1);
    }

    #[test]
    fn prefill_and_decode_slot_mappings() {
        let mut alloc = PagedKvAllocator::new(4, 3);
        let empty = alloc.allocate_seq(0).unwrap();
        assert_eq!(alloc.slot_mapping_for_decode(&empty), None);
        assert_eq!(
            alloc.slot_mapping_for_prefill(&empty, 0, 0),
            Vec::<i32>::new()
        );

        let _dummy = alloc.allocate_seq(3).unwrap(); // consumes block 0
        let table = alloc.allocate_seq(5).unwrap(); // consumes blocks 1, 2
        assert_eq!(table.block_ids, vec![1, 2]);

        assert_eq!(
            alloc.slot_mapping_for_prefill(&table, 0, 5),
            vec![3, 4, 5, 6, 7]
        );
        assert_eq!(alloc.slot_mapping_for_prefill(&table, 2, 3), vec![5, 6, 7]);
        assert_eq!(alloc.slot_mapping_for_prefill(&table, 5, 2), vec![8, -1]);
        assert_eq!(alloc.slot_mapping_for_decode(&table), Some(7));
    }

    #[test]
    fn padded_block_tables_uses_minus_one_sentinel() {
        let t1 = PagedBlockTable {
            block_ids: vec![0, 3, 5],
            total_tokens: 10,
        };
        let t2 = PagedBlockTable {
            block_ids: vec![1],
            total_tokens: 2,
        };
        let t3 = PagedBlockTable {
            block_ids: vec![],
            total_tokens: 0,
        };

        assert_eq!(
            PagedKvAllocator::padded_block_tables(&[&t1, &t2, &t3]),
            vec![0, 3, 5, 1, -1, -1, -1, -1, -1]
        );
        assert_eq!(
            PagedKvAllocator::padded_block_tables(&[]),
            Vec::<i32>::new()
        );
    }

    #[test]
    fn zero_token_sequence_allocates_no_blocks() {
        let mut alloc = PagedKvAllocator::new(0, 4);
        assert!(alloc.can_allocate(0));
        let mut table = alloc.allocate_seq(0).unwrap();
        assert!(table.block_ids.is_empty());
        assert_eq!(table.total_tokens, 0);
        assert_eq!(alloc.stats().total_allocations, 0);
        assert!(!alloc.can_append(&table));

        alloc.deallocate(&mut table, true);
        assert_eq!(alloc.stats().total_deallocations, 0);
        assert_eq!(alloc.stats().zeroized_blocks, 0);
    }

    #[test]
    fn strict_zdr_accounting_tracks_only_zdr_frees() {
        let mut alloc = PagedKvAllocator::new(4, 2);
        let mut t1 = alloc.allocate_seq(4).unwrap(); // 2 blocks
        let mut t2 = alloc.allocate_seq(4).unwrap(); // 2 blocks

        alloc.deallocate(&mut t1, false);
        assert_eq!(alloc.stats().total_deallocations, 2);
        assert_eq!(alloc.stats().zeroized_blocks, 0);

        alloc.deallocate(&mut t2, true);
        assert_eq!(alloc.stats().total_deallocations, 4);
        assert_eq!(alloc.stats().zeroized_blocks, 2);
    }

    #[test]
    fn append_token_rejects_invalid_or_freed_block_id() {
        let mut alloc = PagedKvAllocator::new(2, 4);
        let mut bad_oob = PagedBlockTable {
            block_ids: vec![99],
            total_tokens: 0,
        };
        assert!(alloc.append_token(&mut bad_oob).is_err());

        let mut bad_freed = PagedBlockTable {
            block_ids: vec![0],
            total_tokens: 0,
        };
        assert!(alloc.append_token(&mut bad_freed).is_err());
    }
}
