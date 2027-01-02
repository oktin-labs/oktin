//! Exercise the contiguous extension of ComputeBackend without a GPU SDK.
use oktin_backend::{BackendStats, ComputeBackend, KvTransfer, SnapshotConfig};
use oktin_protocol::{EngineError, ZdrMode, ZdrPolicy};

#[derive(Default)]
struct Model(Vec<u8>);
impl KvTransfer for Model {
    fn kv_layout(&self) -> Result<String, String> {
        Ok("test-layout".into())
    }
    fn kv_block_bytes(&self, n: usize) -> Result<usize, String> {
        Ok(n)
    }
    fn export_kv(&mut self, n: usize, ids: &[usize]) -> Result<Vec<u8>, String> {
        assert!(ids.iter().copied().eq(0..ids.len()));
        Ok(self.0[..ids.len() * n].to_vec())
    }
    fn import_kv(&mut self, n: usize, ids: &[usize], bytes: &[u8]) -> Result<(), String> {
        assert_eq!(ids.len() * n, bytes.len());
        assert!(self.0.is_empty());
        self.0.extend_from_slice(bytes);
        Ok(())
    }
}
impl ComputeBackend for Model {
    fn kv_transfer(&mut self) -> Option<&mut dyn KvTransfer> {
        Some(self)
    }
    fn backend_name(&self) -> &'static str {
        "test"
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        assert!(self.0.is_empty());
        let mut logits = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            logits = self.decode_step(id, i)?;
        }
        Ok(logits)
    }
    fn decode_step(&mut self, id: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        assert_eq!(self.0.len(), pos);
        self.0.push((id * 2) as u8);
        Ok(self.0.iter().map(|&x| x as f32).collect())
    }
    fn kv_alloc(&mut self, n: usize) -> Result<usize, EngineError> {
        Ok(n)
    }
    fn trim(&mut self) -> usize {
        std::mem::take(&mut self.0).len()
    }
    fn stats(&self) -> BackendStats {
        BackendStats::default()
    }
}

#[test]
fn contiguous_cache_resumes_at_verified_prefix_and_recomputes_logits() {
    let dir = std::env::temp_dir().join(format!(
        "oktin-contiguous-{}-{}",
        std::process::id(),
        oktin_kv::process_boot_nonce()
    ));
    let mut model = Model::default();
    let mut config = SnapshotConfig {
        directory: dir.clone(),
        warm_bytes: 0,
        quota_bytes: 1 << 20,
        scope: "demo".into(),
        fingerprint: [0; 32],
    };
    let standard = ZdrPolicy::from_flags(ZdrMode::Standard, true, false, true, false, false);
    for policy in [
        ZdrPolicy::strict(),
        ZdrPolicy::ephemeral(),
        ZdrPolicy::from_flags(ZdrMode::Standard, false, false, true, false, false),
    ] {
        assert!(config.bind(policy, &model, 2).is_err());
    }
    assert!(!dir.exists());
    let cache = config.bind(standard, &model, 2).unwrap();
    assert!(cache.prefill(&mut model, &[]).is_err());
    let (a, miss) = cache.prefill(&mut model, &[1, 2, 3, 4]).unwrap();
    assert_eq!(miss, 0);
    assert_eq!(cache.prefill(&mut model, &[1, 2, 3, 4]).unwrap(), (a, 2));
    let continuation = [1, 2, 5, 6, 7];
    let expected = Model::default().prefill(&continuation).unwrap();
    assert_eq!(
        cache.prefill(&mut model, &continuation).unwrap(),
        (expected.clone(), 2)
    );
    assert_eq!(
        cache.prefill(&mut model, &continuation).unwrap(),
        (expected, 4)
    );
    config.fingerprint[0] = 1;
    let other = config.bind(standard, &model, 2).unwrap();
    assert_eq!(other.prefill(&mut model, &continuation).unwrap().1, 0);
    std::fs::remove_dir_all(dir).unwrap();
}
