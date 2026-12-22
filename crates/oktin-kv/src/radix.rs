//! Compact radix-tree prefix cache for shared multi-turn and multi-agent token prefixes.
//!
//! Inspired by SGLang's RadixAttention: stores variable-length token-ID segments on edges,
//! splits nodes on partial matches, and supports LRU eviction of unreferenced leaves.

use std::collections::HashMap;

#[derive(Debug)]
struct RadixNode {
    /// Edge label (token IDs leading into this node). Empty only for the root.
    tokens: Vec<u32>,
    /// Children indexed by the first token ID on the child edge.
    children: HashMap<u32, usize>,
    parent: Option<usize>,
    /// Opaque KV block/slot handle associated with the end of this segment.
    slot_id: Option<u64>,
    ref_count: usize,
    last_access: u64,
}

/// Prefix match returned by [`RadixPrefixTree::longest_match`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Number of leading tokens matched against cached nodes.
    pub matched_tokens: usize,
    /// Slot IDs along the matched path (in root-to-leaf order).
    pub slot_ids: Vec<u64>,
    /// Leaf node index where the match terminated (for pinning/unpinning).
    pub node_id: usize,
}

/// Pure-Rust radix tree mapping token-ID prefixes to KV slot handles.
pub struct RadixPrefixTree {
    nodes: Vec<RadixNode>,
    free_list: Vec<usize>,
    clock: u64,
    total_tokens: usize,
}

impl Default for RadixPrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

impl RadixPrefixTree {
    /// Creates an empty radix prefix tree with a root node.
    pub fn new() -> Self {
        Self {
            nodes: vec![RadixNode {
                tokens: Vec::new(),
                children: HashMap::new(),
                parent: None,
                slot_id: None,
                ref_count: 1, // root is always pinned
                last_access: 0,
            }],
            free_list: Vec::new(),
            clock: 0,
            total_tokens: 0,
        }
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(idx) = self.free_list.pop() {
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    /// Returns total cached token count across all live edges.
    pub fn cached_tokens(&self) -> usize {
        self.total_tokens
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
        a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
    }

    /// Finds the longest cached prefix matching `tokens`, updating LRU timestamps.
    pub fn longest_match(&mut self, tokens: &[u32]) -> PrefixMatch {
        let now = self.tick();
        let mut cur = 0usize;
        let mut pos = 0usize;
        let mut slot_ids = Vec::new();

        while pos < tokens.len() {
            let Some(&child_id) = self.nodes[cur].children.get(&tokens[pos]) else {
                break;
            };
            let matched = Self::common_prefix_len(&self.nodes[child_id].tokens, &tokens[pos..]);
            let edge_len = self.nodes[child_id].tokens.len();
            if matched == 0 {
                break;
            }
            self.nodes[child_id].last_access = now;
            if matched == edge_len {
                if let Some(slot) = self.nodes[child_id].slot_id {
                    slot_ids.push(slot);
                }
                cur = child_id;
                pos += matched;
            } else {
                // Partial edge match: caller gets the matched prefix length.
                pos += matched;
                cur = child_id;
                break;
            }
        }

        PrefixMatch {
            matched_tokens: pos,
            slot_ids,
            node_id: cur,
        }
    }

    /// Inserts `tokens` associated with `slot_id`, splitting an existing edge if needed.
    /// Returns the node index at the end of `tokens`.
    pub fn insert(&mut self, tokens: &[u32], slot_id: u64) -> usize {
        let now = self.tick();
        if tokens.is_empty() {
            return 0;
        }
        let mut cur = 0usize;
        let mut pos = 0usize;

        while pos < tokens.len() {
            let first = tokens[pos];
            let Some(&child_id) = self.nodes[cur].children.get(&first) else {
                let seg = tokens[pos..].to_vec();
                self.total_tokens += seg.len();
                let new_id = self.alloc_node(RadixNode {
                    tokens: seg,
                    children: HashMap::new(),
                    parent: Some(cur),
                    slot_id: Some(slot_id),
                    ref_count: 0,
                    last_access: now,
                });
                self.nodes[cur].children.insert(first, new_id);
                return new_id;
            };

            let matched = Self::common_prefix_len(&self.nodes[child_id].tokens, &tokens[pos..]);
            let edge_len = self.nodes[child_id].tokens.len();
            self.nodes[child_id].last_access = now;

            if matched < edge_len {
                // Split `child_id` into `split_id` (prefix) -> `child_id` (suffix).
                let suffix = self.nodes[child_id].tokens.split_off(matched);
                let suffix_first = suffix[0];
                let old_tokens = std::mem::replace(&mut self.nodes[child_id].tokens, suffix);
                let parent = self.nodes[child_id].parent;

                let mut split_children = HashMap::new();
                split_children.insert(suffix_first, child_id);
                let ends_here = pos + matched == tokens.len();
                let split_id = self.alloc_node(RadixNode {
                    tokens: old_tokens,
                    children: split_children,
                    parent,
                    slot_id: if ends_here { Some(slot_id) } else { None },
                    ref_count: self.nodes[child_id].ref_count,
                    last_access: now,
                });
                self.nodes[child_id].parent = Some(split_id);
                self.nodes[cur].children.insert(first, split_id);

                if ends_here {
                    return split_id;
                }
                cur = split_id;
                pos += matched;
            } else {
                cur = child_id;
                pos += matched;
            }
        }

        self.nodes[cur].slot_id = Some(slot_id);
        cur
    }

    /// Increments ref-counts from `node_id` up to the root so active requests cannot be evicted.
    pub fn pin(&mut self, mut node_id: usize) {
        while node_id != 0 {
            if let Some(n) = self.nodes.get_mut(node_id) {
                n.ref_count = n.ref_count.saturating_add(1);
                node_id = n.parent.unwrap_or(0);
            } else {
                break;
            }
        }
    }

    /// Decrements ref-counts from `node_id` up to the root.
    pub fn unpin(&mut self, mut node_id: usize) {
        while node_id != 0 {
            if let Some(n) = self.nodes.get_mut(node_id) {
                n.ref_count = n.ref_count.saturating_sub(1);
                node_id = n.parent.unwrap_or(0);
            } else {
                break;
            }
        }
    }

    /// Evicts least-recently-used unpinned leaves until `cached_tokens() <= max_tokens`
    /// or no evictable leaves remain. Returns the number of evicted tokens.
    pub fn evict_to_budget(&mut self, max_tokens: usize) -> usize {
        let mut evicted_tokens = 0usize;
        while self.total_tokens > max_tokens {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, n)| !n.tokens.is_empty() && n.children.is_empty() && n.ref_count == 0)
                .min_by_key(|(_, n)| n.last_access)
                .map(|(id, _)| id);

            let Some(vid) = victim else {
                break;
            };
            let removed_len = self.nodes[vid].tokens.len();
            let first = self.nodes[vid].tokens[0];
            let parent = self.nodes[vid].parent;
            self.nodes[vid].tokens.clear();
            self.nodes[vid].slot_id = None;
            self.nodes[vid].parent = None;
            self.free_list.push(vid);
            if let Some(pid) = parent {
                self.nodes[pid].children.remove(&first);
            }
            self.total_tokens = self.total_tokens.saturating_sub(removed_len);
            evicted_tokens += removed_len;
        }
        evicted_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_insert_split_and_longest_match() {
        let mut tree = RadixPrefixTree::new();
        let n1 = tree.insert(&[1, 2, 3, 4, 5], 10);
        assert_eq!(tree.cached_tokens(), 5);

        // Diverges at index 3 -> splits [1,2,3] and [4,5]
        let _n2 = tree.insert(&[1, 2, 3, 9, 8], 20);
        assert_eq!(tree.cached_tokens(), 7);

        let m = tree.longest_match(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(m.matched_tokens, 5);
        assert_eq!(m.slot_ids, vec![10]);

        let m2 = tree.longest_match(&[1, 2, 3, 9, 0]);
        assert_eq!(m2.matched_tokens, 4);

        let m3 = tree.longest_match(&[9, 9]);
        assert_eq!(m3.matched_tokens, 0);

        // Pin n1 so eviction removes n2's unpinned leaf first.
        tree.pin(n1);
        let evicted = tree.evict_to_budget(5);
        assert_eq!(evicted, 2);
        assert_eq!(tree.cached_tokens(), 5);
        assert_eq!(tree.longest_match(&[1, 2, 3, 4, 5]).matched_tokens, 5);
        tree.unpin(n1);
        assert_eq!(tree.evict_to_budget(0), 5);
        assert_eq!(tree.cached_tokens(), 0);

        // Verify free_list recycles evicted node slots without unbounded Vec growth.
        let cap_before = tree.nodes.len();
        for i in 0..20u32 {
            tree.insert(&[i + 100, i + 200], i as u64);
            tree.evict_to_budget(0);
        }
        assert_eq!(tree.nodes.len(), cap_before);
    }

    #[test]
    fn test_radix_split_preserves_pinned_ref_count() {
        let mut tree = RadixPrefixTree::new();
        let n1 = tree.insert(&[1, 2, 3, 4, 5], 10);
        tree.pin(n1);
        // Diverge to force split of pinned node n1.
        let _n2 = tree.insert(&[1, 2, 3, 9, 8], 20);
        // Even before unpinning, evict_to_budget evicts only the unpinned [9, 8] leaf (2 tokens).
        assert_eq!(tree.evict_to_budget(0), 2);
        assert_eq!(tree.longest_match(&[1, 2, 3, 4, 5]).matched_tokens, 5);
        tree.unpin(n1);
        assert_eq!(tree.evict_to_budget(0), 5);
    }
}
