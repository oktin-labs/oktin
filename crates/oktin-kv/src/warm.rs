//! Optional host copy for discrete devices. The SSD remains authoritative.
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct Warm {
    entries: HashMap<[u8; 32], (u64, Vec<u8>)>,
    clock: u64,
    pub used: usize,
    pub budget: usize,
}

impl Warm {
    pub fn get(&mut self, key: &[u8; 32]) -> Option<Vec<u8>> {
        let (age, data) = self.entries.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        *age = self.clock;
        let mut copy = Vec::new();
        copy.try_reserve_exact(data.len()).ok()?;
        copy.extend_from_slice(data);
        Some(copy)
    }
    pub fn remember(&mut self, key: [u8; 32], data: &[u8]) {
        if data.is_empty() || data.len() > self.budget {
            return;
        }
        if let Some((_, v)) = self.entries.remove(&key) {
            self.used -= v.len();
        }
        while self.used > self.budget - data.len() {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, (age, _))| *age)
                .map(|(&key, _)| key);
            let Some((_, v)) = victim.and_then(|k| self.entries.remove(&k)) else {
                return;
            };
            self.used -= v.len();
        }
        let mut copy = Vec::new();
        if copy.try_reserve_exact(data.len()).is_err() {
            return;
        }
        copy.extend_from_slice(data);
        self.clock = self.clock.wrapping_add(1);
        self.used += copy.len();
        self.entries.insert(key, (self.clock, copy));
    }
}

#[test]
fn least_recent_hit_is_evicted_under_pressure() {
    let mut warm = Warm {
        budget: 6,
        ..Default::default()
    };
    warm.remember([1; 32], b"abc");
    warm.remember([2; 32], b"def");
    assert_eq!(warm.get(&[1; 32]).unwrap(), b"abc");
    warm.remember([3; 32], b"xyz");
    assert!(warm.get(&[2; 32]).is_none());
    warm.remember([3; 32], b"z");
    warm.remember([4; 32], b"too large");
    assert_eq!(warm.used, 4);
}
