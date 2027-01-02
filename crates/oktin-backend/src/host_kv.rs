//! Shared snapshot codec for token-major FP32 transformer KV caches.
//!
//! Each full block stores layer 0 keys, layer 0 values, layer 1 keys, layer 1
//! values, and so on. Values are IEEE-754 binary32 in little-endian order.

/// One host cache per transformer layer, paired as keys and values.
pub type HostCaches = (Vec<Vec<f32>>, Vec<Vec<f32>>);
/// Host cache pair and its populated token count.
pub type RestoredHostCaches = (Vec<Vec<f32>>, Vec<Vec<f32>>, usize);

/// Geometry shared by backends whose attention reads token-major FP32 KV.
#[derive(Clone, Copy, Debug)]
pub struct KvGeometry {
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
}

impl KvGeometry {
    pub fn new(
        layers: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        if layers == 0
            || heads == 0
            || kv_heads == 0
            || head_dim == 0
            || !heads.is_multiple_of(kv_heads)
        {
            return Err("invalid transformer KV geometry".into());
        }
        let kv_dim = kv_heads
            .checked_mul(head_dim)
            .ok_or("KV dimension overflow")?;
        heads
            .checked_mul(head_dim)
            .ok_or("attention dimension overflow")?;
        Ok(Self {
            layers,
            heads,
            kv_heads,
            head_dim,
            kv_dim,
        })
    }

    /// Stable representation identifier. Model identity is validated separately by the caller.
    pub fn layout(&self, backend: &str, details: &str) -> String {
        format!(
            "{backend}:transformer-gqa:fp32-le:block-layer-kv-token-head:v1:layers={}:heads={}:kv_heads={}:head_dim={}:{}",
            self.layers, self.heads, self.kv_heads, self.head_dim, details
        )
    }

    pub fn block_bytes(&self, block_size: usize) -> Result<usize, String> {
        if block_size == 0 {
            return Err("KV block size must be nonzero".into());
        }
        self.layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.kv_dim))
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or_else(|| "KV block size overflow".into())
    }

    /// Validate logical blocks, returning the number of tokens in the prefix.
    pub fn prefix_tokens(
        &self,
        block_size: usize,
        blocks: &[usize],
        max_tokens: Option<usize>,
    ) -> Result<usize, String> {
        let block_bytes = self.block_bytes(block_size)?;
        if blocks.iter().copied().enumerate().any(|(i, b)| b != i) {
            return Err("KV blocks must be a contiguous prefix starting at zero".into());
        }
        let tokens = blocks
            .len()
            .checked_mul(block_size)
            .ok_or("KV prefix size overflow")?;
        block_bytes
            .checked_mul(blocks.len())
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or("KV snapshot size overflow")?;
        if max_tokens.is_some_and(|max| tokens > max) {
            return Err("KV prefix exceeds model sequence limit".into());
        }
        Ok(tokens)
    }

    pub fn cache_elems(&self, tokens: usize) -> Result<usize, String> {
        tokens
            .checked_mul(self.kv_dim)
            .filter(|&v| v <= isize::MAX as usize / std::mem::size_of::<f32>())
            .ok_or_else(|| "KV cache size overflow".into())
    }

    /// Encode full prefix blocks from the actual host caches.
    pub fn export_host(
        &self,
        block_size: usize,
        blocks: &[usize],
        seq_pos: usize,
        keys: &[Vec<f32>],
        values: &[Vec<f32>],
        max_tokens: Option<usize>,
    ) -> Result<Vec<u8>, String> {
        let tokens = self.prefix_tokens(block_size, blocks, max_tokens)?;
        if tokens > seq_pos {
            return Err("KV prefix exceeds populated sequence".into());
        }
        let elems = self.cache_elems(tokens)?;
        if tokens > 0
            && (keys.len() != self.layers
                || values.len() != self.layers
                || keys.iter().chain(values).any(|v| v.len() < elems))
        {
            return Err("KV cache is incomplete for requested prefix".into());
        }
        let total = self
            .block_bytes(block_size)?
            .checked_mul(blocks.len())
            .ok_or("KV snapshot size overflow")?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(total)
            .map_err(|e| format!("cannot allocate KV snapshot: {e}"))?;
        let block_elems = self.cache_elems(block_size)?;
        for block in 0..blocks.len() {
            let start = block * block_elems;
            for layer in 0..self.layers {
                for cache in [&keys[layer], &values[layer]] {
                    for value in &cache[start..start + block_elems] {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        Ok(bytes)
    }

    /// Allocate separate host caches for a device transfer.
    pub fn empty_host_caches(&self, tokens: usize) -> Result<HostCaches, String> {
        let elems = self.cache_elems(tokens)?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(self.layers)
            .map_err(|e| format!("cannot allocate KV caches: {e}"))?;
        values
            .try_reserve_exact(self.layers)
            .map_err(|e| format!("cannot allocate KV caches: {e}"))?;
        for _ in 0..self.layers {
            let mut k = Vec::new();
            let mut v = Vec::new();
            k.try_reserve_exact(elems)
                .map_err(|e| format!("cannot allocate KV cache: {e}"))?;
            v.try_reserve_exact(elems)
                .map_err(|e| format!("cannot allocate KV cache: {e}"))?;
            k.resize(elems, 0.0);
            v.resize(elems, 0.0);
            keys.push(k);
            values.push(v);
        }
        Ok((keys, values))
    }

    /// Decode to fresh caches; no live cache is changed until all input is valid.
    pub fn import_host(
        &self,
        block_size: usize,
        blocks: &[usize],
        bytes: &[u8],
        max_tokens: Option<usize>,
    ) -> Result<RestoredHostCaches, String> {
        let tokens = self.prefix_tokens(block_size, blocks, max_tokens)?;
        let expected = self
            .block_bytes(block_size)?
            .checked_mul(blocks.len())
            .ok_or("KV snapshot size overflow")?;
        if bytes.len() != expected {
            return Err(format!(
                "KV snapshot length mismatch: expected {expected}, got {}",
                bytes.len()
            ));
        }
        let (mut keys, mut values) = self.empty_host_caches(tokens)?;
        let block_elems = self.cache_elems(block_size)?;
        let mut chunks = bytes.as_chunks::<4>().0.iter();
        for block in 0..blocks.len() {
            let start = block * block_elems;
            for layer in 0..self.layers {
                for cache in [&mut keys[layer], &mut values[layer]] {
                    for value in &mut cache[start..start + block_elems] {
                        *value =
                            f32::from_le_bytes(*chunks.next().expect("validated KV snapshot size"));
                    }
                }
            }
        }
        Ok((keys, values, tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> KvGeometry {
        KvGeometry::new(2, 4, 1, 2).unwrap()
    }

    #[test]
    fn blocks_round_trip_values_in_layer_key_value_order() {
        let geometry = geometry();
        let keys = vec![
            vec![1., 2., 3., 4., 5., 6., 7., 8.],
            vec![11., 12., 13., 14., 15., 16., 17., 18.],
        ];
        let values = vec![
            vec![21., 22., 23., 24., 25., 26., 27., 28.],
            vec![31., 32., 33., 34., 35., 36., 37., 38.],
        ];
        let bytes = geometry
            .export_host(2, &[0, 1], 4, &keys, &values, Some(8))
            .unwrap();
        let floats: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        assert_eq!(
            floats,
            vec![
                1., 2., 3., 4., 21., 22., 23., 24., 11., 12., 13., 14., 31., 32., 33., 34., 5., 6.,
                7., 8., 25., 26., 27., 28., 15., 16., 17., 18., 35., 36., 37., 38.
            ]
        );
        assert_eq!(bytes.len(), 2 * geometry.block_bytes(2).unwrap());
        let (restored_keys, restored_values, position) =
            geometry.import_host(2, &[0, 1], &bytes, Some(8)).unwrap();
        assert_eq!(
            (restored_keys, restored_values, position),
            (keys, values, 4)
        );
    }

    #[test]
    fn rejects_invalid_prefix_and_cache_shapes() {
        let geometry = geometry();
        let cache = vec![vec![1.; 8]; 2];
        assert!(
            geometry
                .export_host(0, &[], 0, &cache, &cache, None)
                .is_err()
        );
        assert!(
            geometry
                .export_host(2, &[1], 4, &cache, &cache, None)
                .is_err()
        );
        assert!(
            geometry
                .export_host(2, &[0, 0], 4, &cache, &cache, None)
                .is_err()
        );
        assert!(
            geometry
                .export_host(2, &[0, 1], 3, &cache, &cache, None)
                .is_err()
        );
        assert!(
            geometry
                .export_host(2, &[0, 1], 4, &cache, &cache, Some(3))
                .is_err()
        );
        assert!(
            geometry
                .export_host(2, &[0], 2, &cache[..1], &cache, None)
                .is_err()
        );
        assert!(
            geometry
                .export_host(2, &[0], 2, &[vec![1.; 3], vec![1.; 4]], &cache, None)
                .is_err()
        );
        assert!(geometry.import_host(2, &[0], &[0; 63], None).is_err());
        assert!(geometry.import_host(2, &[0], &[0; 65], None).is_err());
        assert!(KvGeometry::new(2, 4, usize::MAX, 2).is_err());
        assert!(geometry.block_bytes(usize::MAX).is_err());
    }

    #[test]
    fn empty_prefix_resets_and_layout_distinguishes_geometry() {
        let geometry = geometry();
        assert_eq!(
            geometry.import_host(2, &[], &[], None).unwrap(),
            (vec![vec![], vec![]], vec![vec![], vec![]], 0)
        );
        assert!(geometry.import_host(2, &[], &[0], None).is_err());
        assert_ne!(geometry.layout("metal", ""), geometry.layout("vulkan", ""));
        assert_ne!(
            geometry.layout("metal", ""),
            KvGeometry::new(2, 4, 2, 2).unwrap().layout("metal", "")
        );
    }
}
