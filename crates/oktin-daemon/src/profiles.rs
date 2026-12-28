//! Lightweight model alias and `<model>:<profile>` override registry.
//!
//! Provides bounded-capacity registration, deterministic TTL expiration with
//! `pin`/`unpin` protection, and pure inference parameter resolution without
//! introducing extra dependencies or daemon runtime coupling.

use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

const MAX_ALIAS_HOPS: usize = 8;

/// Pure inference-time overrides attached to a model alias or named profile.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileOverrides {
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub system_hint: Option<String>,
    pub context_hint: Option<usize>,
}

impl ProfileOverrides {
    /// Returns a copy of `self` with any `Some` fields in `overlay` taking precedence.
    pub fn merged_with(&self, overlay: &ProfileOverrides) -> ProfileOverrides {
        ProfileOverrides {
            max_tokens: overlay.max_tokens.or(self.max_tokens),
            temperature: overlay.temperature.or(self.temperature),
            top_p: overlay.top_p.or(self.top_p),
            system_hint: overlay
                .system_hint
                .clone()
                .or_else(|| self.system_hint.clone()),
            context_hint: overlay.context_hint.or(self.context_hint),
        }
    }
}

/// Registered entry describing a model alias or named profile configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelProfile {
    pub name: String,
    pub target_model: String,
    pub overrides: ProfileOverrides,
    pub pinned: bool,
    pub ttl: Option<Duration>,
}

/// Resolved result of looking up a `<model>:<profile>` identifier.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedProfile {
    pub requested: String,
    pub base_model: String,
    pub profile: Option<String>,
    pub overrides: ProfileOverrides,
}

/// Errors returned by [`ModelProfileRegistry`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileError {
    InvalidIdentifier,
    CapacityExceeded { max_entries: usize },
    NotFound(String),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidIdentifier => f.write_str("profile or alias identifier must not be empty"),
            Self::CapacityExceeded { max_entries } => {
                write!(
                    f,
                    "profile registry capacity exceeded (max_entries={max_entries}; all entries pinned)"
                )
            }
            Self::NotFound(name) => write!(f, "profile or alias not found: {name}"),
        }
    }
}

impl std::error::Error for ProfileError {}

/// Splits a `<model>:<profile>` identifier into `(model, optional_profile)`.
///
/// Uses the last `:` separator so model paths or registry prefixes containing
/// colons remain intact. Empty or whitespace-only profile suffixes map to `None`.
pub fn split_model_profile(input: &str) -> (&str, Option<&str>) {
    let trimmed = input.trim();
    match trimmed.rsplit_once(':') {
        Some((model, profile)) => {
            let model = model.trim();
            let profile = profile.trim();
            if profile.is_empty() {
                (model, None)
            } else {
                (model, Some(profile))
            }
        }
        None => (trimmed, None),
    }
}

#[derive(Debug, Clone)]
struct RegistryEntry {
    profile: ModelProfile,
    last_used_at: Instant,
    inserted_seq: u64,
}

impl RegistryEntry {
    fn is_expired(&self, now: Instant, default_ttl: Option<Duration>) -> bool {
        if self.profile.pinned {
            return false;
        }
        let Some(ttl) = self.profile.ttl.or(default_ttl) else {
            return false;
        };
        now.saturating_duration_since(self.last_used_at) >= ttl
    }
}

/// Bounded in-memory registry of model aliases and inference profile overrides.
#[derive(Debug, Clone)]
pub struct ModelProfileRegistry {
    max_entries: usize,
    default_ttl: Option<Duration>,
    next_seq: u64,
    entries: HashMap<String, RegistryEntry>,
}

impl Default for ModelProfileRegistry {
    fn default() -> Self {
        Self::new(64, Some(Duration::from_secs(300)))
    }
}

impl ModelProfileRegistry {
    /// Creates a new registry capped at `max_entries` (minimum `1`).
    ///
    /// When `default_ttl` is `Some(duration)`, unpinned entries without a
    /// per-entry TTL expire once idle for at least `duration`.
    pub fn new(max_entries: usize, default_ttl: Option<Duration>) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            default_ttl,
            next_seq: 0,
            entries: HashMap::with_capacity(cap.min(64)),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn default_ttl(&self) -> Option<Duration> {
        self.default_ttl
    }

    /// Registers an alias pointing `alias` to `target_model`.
    pub fn register_alias(
        &mut self,
        alias: impl Into<String>,
        target_model: impl Into<String>,
    ) -> Result<(), ProfileError> {
        self.register_alias_at(alias, target_model, Instant::now())
    }

    /// Registers an alias at an explicit timestamp (useful for deterministic tests).
    pub fn register_alias_at(
        &mut self,
        alias: impl Into<String>,
        target_model: impl Into<String>,
        now: Instant,
    ) -> Result<(), ProfileError> {
        let alias = alias.into();
        let target_model = target_model.into();
        if alias.trim().is_empty() || target_model.trim().is_empty() {
            return Err(ProfileError::InvalidIdentifier);
        }
        self.register_profile_at(
            ModelProfile {
                name: alias.trim().to_string(),
                target_model: target_model.trim().to_string(),
                overrides: ProfileOverrides::default(),
                pinned: false,
                ttl: None,
            },
            now,
        )
    }

    /// Registers or updates a [`ModelProfile`].
    pub fn register_profile(&mut self, profile: ModelProfile) -> Result<(), ProfileError> {
        self.register_profile_at(profile, Instant::now())
    }

    /// Registers or updates a [`ModelProfile`] at an explicit timestamp.
    pub fn register_profile_at(
        &mut self,
        mut profile: ModelProfile,
        now: Instant,
    ) -> Result<(), ProfileError> {
        profile.name = profile.name.trim().to_string();
        profile.target_model = profile.target_model.trim().to_string();
        if profile.name.is_empty() {
            return Err(ProfileError::InvalidIdentifier);
        }

        if !self.entries.contains_key(&profile.name) {
            self.evict_expired_at(now);
            if self.entries.len() >= self.max_entries && !self.evict_oldest_unpinned() {
                return Err(ProfileError::CapacityExceeded {
                    max_entries: self.max_entries,
                });
            }
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let key = profile.name.clone();
        self.entries.insert(
            key,
            RegistryEntry {
                profile,
                last_used_at: now,
                inserted_seq: seq,
            },
        );
        Ok(())
    }

    /// Returns a reference to an entry without modifying its TTL timestamp.
    pub fn get(&self, name: &str) -> Option<&ModelProfile> {
        self.entries.get(name.trim()).map(|e| &e.profile)
    }

    /// Pins an entry so TTL and capacity eviction never remove it.
    pub fn pin(&mut self, name: &str) -> Result<(), ProfileError> {
        let key = name.trim();
        let entry = self
            .entries
            .get_mut(key)
            .ok_or_else(|| ProfileError::NotFound(key.to_string()))?;
        entry.profile.pinned = true;
        Ok(())
    }

    /// Unpins an entry, allowing normal TTL and capacity eviction.
    pub fn unpin(&mut self, name: &str) -> Result<(), ProfileError> {
        self.unpin_at(name, Instant::now())
    }

    /// Unpins an entry and refreshes its `last_used_at` timestamp to `now`.
    pub fn unpin_at(&mut self, name: &str, now: Instant) -> Result<(), ProfileError> {
        let key = name.trim();
        let entry = self
            .entries
            .get_mut(key)
            .ok_or_else(|| ProfileError::NotFound(key.to_string()))?;
        entry.profile.pinned = false;
        entry.last_used_at = now;
        Ok(())
    }

    /// Removes an entry explicitly, returning it if present.
    pub fn remove(&mut self, name: &str) -> Option<ModelProfile> {
        self.entries.remove(name.trim()).map(|e| e.profile)
    }

    /// Evicts all expired unpinned entries using `Instant::now()`.
    pub fn evict_expired(&mut self) -> usize {
        self.evict_expired_at(Instant::now())
    }

    /// Evicts all expired unpinned entries relative to `now`, returning the count removed.
    pub fn evict_expired_at(&mut self, now: Instant) -> usize {
        let default_ttl = self.default_ttl;
        let before = self.entries.len();
        self.entries
            .retain(|_, entry| !entry.is_expired(now, default_ttl));
        before - self.entries.len()
    }

    /// Removes all unpinned entries, keeping pinned entries intact.
    pub fn clear_unpinned(&mut self) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, entry| entry.profile.pinned);
        before - self.entries.len()
    }

    /// Resolves a `<model>` or `<model>:<profile>` identifier using `Instant::now()`.
    pub fn resolve(&mut self, identifier: &str) -> ResolvedProfile {
        self.resolve_at(identifier, Instant::now())
    }

    /// Resolves a `<model>` or `<model>:<profile>` identifier at an explicit timestamp.
    pub fn resolve_at(&mut self, identifier: &str, now: Instant) -> ResolvedProfile {
        self.evict_expired_at(now);

        let requested = identifier.trim().to_string();
        let (raw_model, profile_opt) = split_model_profile(&requested);

        let mut base_model = raw_model.to_string();
        let mut overrides = ProfileOverrides::default();

        // Follow alias chains with a hop cap to guarantee termination on cycles.
        for _ in 0..MAX_ALIAS_HOPS {
            let next = {
                let Some(entry) = self.entries.get_mut(&base_model) else {
                    break;
                };
                entry.last_used_at = now;
                let target = if entry.profile.target_model.is_empty() {
                    None
                } else {
                    Some(entry.profile.target_model.clone())
                };
                overrides = overrides.merged_with(&entry.profile.overrides);
                target
            };
            match next {
                Some(target) if target != base_model => base_model = target,
                _ => break,
            }
        }

        let mut resolved_profile_name = profile_opt.map(str::to_string);
        if let Some(profile_name) = profile_opt {
            let scoped_resolved = format!("{base_model}:{profile_name}");
            let scoped_raw = format!("{raw_model}:{profile_name}");
            let candidate_key = if self.entries.contains_key(&scoped_resolved) {
                Some(scoped_resolved)
            } else if scoped_raw != format!("{base_model}:{profile_name}")
                && self.entries.contains_key(&scoped_raw)
            {
                Some(scoped_raw)
            } else if self.entries.contains_key(profile_name) {
                Some(profile_name.to_string())
            } else {
                None
            };

            if let Some(key) = candidate_key
                && let Some(entry) = self.entries.get_mut(&key)
            {
                entry.last_used_at = now;
                overrides = overrides.merged_with(&entry.profile.overrides);
                if !entry.profile.target_model.is_empty() {
                    base_model = entry.profile.target_model.clone();
                }
                resolved_profile_name = Some(profile_name.to_string());
            }
        }

        ResolvedProfile {
            requested,
            base_model,
            profile: resolved_profile_name,
            overrides,
        }
    }

    fn evict_oldest_unpinned(&mut self) -> bool {
        let victim = self
            .entries
            .iter()
            .filter(|(_, entry)| !entry.profile.pinned)
            .min_by_key(|(_, entry)| (entry.last_used_at, entry.inserted_seq))
            .map(|(key, _)| key.clone());
        match victim {
            Some(key) => {
                self.entries.remove(&key);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_model_profile_handles_common_and_edge_cases() {
        assert_eq!(split_model_profile("qwen3"), ("qwen3", None));
        assert_eq!(split_model_profile("qwen3:fast"), ("qwen3", Some("fast")));
        assert_eq!(split_model_profile("qwen3:"), ("qwen3", None));
        assert_eq!(split_model_profile("qwen3:   "), ("qwen3", None));
        assert_eq!(
            split_model_profile("  org/model:v1:coding  "),
            ("org/model:v1", Some("coding"))
        );
        assert_eq!(split_model_profile(":fast"), ("", Some("fast")));
        assert_eq!(split_model_profile(""), ("", None));
    }

    #[test]
    fn resolves_alias_chains_and_merges_profile_overrides() {
        let t0 = Instant::now();
        let mut reg = ModelProfileRegistry::new(16, Some(Duration::from_secs(60)));
        reg.register_alias_at("default", "qwen3-8b", t0)
            .expect("register alias");
        reg.register_profile_at(
            ModelProfile {
                name: "qwen3-8b".to_string(),
                target_model: "qwen3-8b-q4".to_string(),
                overrides: ProfileOverrides {
                    max_tokens: Some(512),
                    temperature: Some(0.7),
                    top_p: Some(0.9),
                    system_hint: Some("base hint".to_string()),
                    context_hint: Some(4096),
                },
                pinned: false,
                ttl: None,
            },
            t0,
        )
        .expect("register model override");
        reg.register_profile_at(
            ModelProfile {
                name: "coding".to_string(),
                target_model: String::new(),
                overrides: ProfileOverrides {
                    max_tokens: Some(2048),
                    temperature: Some(0.1),
                    top_p: None,
                    system_hint: None,
                    context_hint: Some(8192),
                },
                pinned: false,
                ttl: None,
            },
            t0,
        )
        .expect("register global profile");

        let resolved = reg.resolve_at("default:coding", t0);
        assert_eq!(resolved.base_model, "qwen3-8b-q4");
        assert_eq!(resolved.profile.as_deref(), Some("coding"));
        assert_eq!(resolved.overrides.max_tokens, Some(2048));
        assert_eq!(resolved.overrides.temperature, Some(0.1));
        assert_eq!(resolved.overrides.top_p, Some(0.9));
        assert_eq!(resolved.overrides.system_hint.as_deref(), Some("base hint"));
        assert_eq!(resolved.overrides.context_hint, Some(8192));
    }

    #[test]
    fn scoped_model_profile_takes_precedence_over_global_profile() {
        let t0 = Instant::now();
        let mut reg = ModelProfileRegistry::new(8, None);
        reg.register_profile_at(
            ModelProfile {
                name: "fast".to_string(),
                target_model: String::new(),
                overrides: ProfileOverrides {
                    max_tokens: Some(128),
                    ..Default::default()
                },
                pinned: false,
                ttl: None,
            },
            t0,
        )
        .expect("global");
        reg.register_profile_at(
            ModelProfile {
                name: "llama3:fast".to_string(),
                target_model: String::new(),
                overrides: ProfileOverrides {
                    max_tokens: Some(64),
                    temperature: Some(0.0),
                    ..Default::default()
                },
                pinned: false,
                ttl: None,
            },
            t0,
        )
        .expect("scoped");

        let llama = reg.resolve_at("llama3:fast", t0);
        assert_eq!(llama.overrides.max_tokens, Some(64));
        assert_eq!(llama.overrides.temperature, Some(0.0));

        let other = reg.resolve_at("qwen3:fast", t0);
        assert_eq!(other.overrides.max_tokens, Some(128));
        assert_eq!(other.overrides.temperature, None);
    }

    #[test]
    fn circular_aliases_terminate_cleanly() {
        let t0 = Instant::now();
        let mut reg = ModelProfileRegistry::new(8, None);
        reg.register_alias_at("a", "b", t0).expect("a->b");
        reg.register_alias_at("b", "a", t0).expect("b->a");
        let resolved = reg.resolve_at("a", t0);
        assert!(resolved.base_model == "a" || resolved.base_model == "b");
    }

    #[test]
    fn ttl_expiration_and_pin_protection() {
        let t0 = Instant::now();
        let ttl = Duration::from_secs(10);
        let mut reg = ModelProfileRegistry::new(8, Some(ttl));
        reg.register_alias_at("temp", "m1", t0).expect("temp");
        reg.register_alias_at("keep", "m2", t0).expect("keep");
        reg.pin("keep").expect("pin keep");

        assert_eq!(reg.evict_expired_at(t0 + Duration::from_secs(9)), 0);
        assert_eq!(reg.len(), 2);

        // Accessing "temp" at t+5 refreshes its TTL so it survives t+10.
        let _ = reg.resolve_at("temp", t0 + Duration::from_secs(5));
        assert_eq!(reg.evict_expired_at(t0 + Duration::from_secs(10)), 0);

        // At t+15, "temp" expires while pinned "keep" remains.
        assert_eq!(reg.evict_expired_at(t0 + Duration::from_secs(15)), 1);
        assert!(reg.get("temp").is_none());
        assert!(reg.get("keep").is_some());

        // Unpinning resets last_used_at to the unpin instant.
        reg.unpin_at("keep", t0 + Duration::from_secs(20))
            .expect("unpin keep");
        assert_eq!(reg.evict_expired_at(t0 + Duration::from_secs(29)), 0);
        assert_eq!(reg.evict_expired_at(t0 + Duration::from_secs(30)), 1);
        assert!(reg.is_empty());
    }

    #[test]
    fn bounded_capacity_evicts_lru_and_refuses_when_all_pinned() {
        let t0 = Instant::now();
        let mut reg = ModelProfileRegistry::new(2, None);
        reg.register_alias_at("m1", "t1", t0).expect("m1");
        reg.register_alias_at("m2", "t2", t0 + Duration::from_secs(1))
            .expect("m2");

        // Touch m1 so m2 becomes the least recently used entry.
        let _ = reg.resolve_at("m1", t0 + Duration::from_secs(2));
        reg.register_alias_at("m3", "t3", t0 + Duration::from_secs(3))
            .expect("m3 evicts m2");
        assert_eq!(reg.len(), 2);
        assert!(reg.get("m1").is_some());
        assert!(reg.get("m2").is_none());
        assert!(reg.get("m3").is_some());

        reg.pin("m1").expect("pin m1");
        reg.pin("m3").expect("pin m3");
        let err = reg
            .register_alias_at("m4", "t4", t0 + Duration::from_secs(4))
            .expect_err("all pinned should reject");
        assert_eq!(err, ProfileError::CapacityExceeded { max_entries: 2 });

        // Updating an existing pinned key is still allowed.
        reg.register_alias_at("m1", "t1-v2", t0 + Duration::from_secs(5))
            .expect("update existing");
        assert_eq!(
            reg.get("m1").map(|p| p.target_model.as_str()),
            Some("t1-v2")
        );
    }

    #[test]
    fn validation_and_not_found_errors() {
        let mut reg = ModelProfileRegistry::default();
        assert_eq!(
            reg.register_alias("   ", "model"),
            Err(ProfileError::InvalidIdentifier)
        );
        assert_eq!(
            reg.register_alias("alias", ""),
            Err(ProfileError::InvalidIdentifier)
        );
        assert_eq!(
            reg.pin("missing"),
            Err(ProfileError::NotFound("missing".to_string()))
        );
        assert_eq!(
            reg.unpin("missing"),
            Err(ProfileError::NotFound("missing".to_string()))
        );
        assert!(reg.remove("missing").is_none());
    }
}
