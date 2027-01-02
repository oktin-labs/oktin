use oktin_backend::SnapshotConfig;
use oktin_kv::ssd::sha2::{Digest, Sha256};
use oktin_loader::ModelFormatLoader;
use oktin_protocol::{ZdrMode, ZdrPolicy};
use std::path::PathBuf;

pub struct Options {
    directory: PathBuf,
    quota_bytes: u64,
    scope: String,
    ram_mb: Option<u64>,
}

fn value<'a>(args: &'a [String], key: &str) -> Result<Option<&'a str>, String> {
    let mut found = None;
    for (i, flag) in args.iter().enumerate() {
        let v = if flag == key {
            args.get(i + 1).map(String::as_str)
        } else if let Some((k, v)) = flag.split_once('=')
            && k == key
        {
            Some(v)
        } else {
            continue;
        };
        let v = v
            .filter(|v| !v.starts_with("--") && !v.trim().is_empty())
            .ok_or_else(|| format!("{key} needs a value"))?;
        if found.replace(v).is_some() {
            return Err(format!("duplicate {key}"));
        }
    }
    Ok(found)
}

impl Options {
    pub fn parse(args: &[String], policy: ZdrPolicy) -> Result<Option<Self>, String> {
        let dir = value(args, "--kv-cache-ssd")?;
        let limit = value(args, "--kv-cache-ssd-mib")?;
        let scope = value(args, "--kv-cache-scope")?;
        let ram_mb = value(args, "--kv-cache-ram-mib")?
            .map(str::parse::<u64>)
            .transpose()
            .map_err(|_| "invalid --kv-cache-ram-mib")?;
        if dir.is_none() && limit.is_none() && scope.is_none() && ram_mb.is_none() {
            return Ok(None);
        }
        let directory = PathBuf::from(dir.ok_or("missing --kv-cache-ssd")?);
        if policy.mode != ZdrMode::Standard || !policy.allow_prefix_cache || !policy.allow_kv_spill
        {
            return Err(
                "--kv-cache-ssd requires --zdr-mode standard --allow-prefix-cache --allow-kv-spill"
                    .into(),
            );
        }
        let scope = scope
            .ok_or("--kv-cache-scope must identify one private trust domain")?
            .to_owned();
        let quota_bytes = limit
            .unwrap_or("8192")
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .filter(|&n| n > 0)
            .ok_or("invalid --kv-cache-ssd-mib")?;
        Ok(Some(Self {
            ram_mb,
            directory,
            quota_bytes,
            scope,
        }))
    }

    pub fn config(
        self,
        loader: &dyn ModelFormatLoader,
        profile: &str,
        shared: bool,
        reserve: u64,
    ) -> Result<SnapshotConfig, String> {
        // Hash actual tensor bytes, including every shard, once per startup.
        // Token identity is checked separately against the final tokenized prompt.
        let mut hash = Sha256::new();
        hash.update(format!(
            "oktin-prefix-v1:{profile:?}:{:?}",
            loader.metadata()
        ));
        for e in loader.tensor_entries() {
            let bytes = loader.weights_slice(&e.name).map_err(|e| e.to_string())?;
            hash.update(format!("{e:?}"));
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        let mib = oktin_hw::profile::prefix_budget_mb(
            oktin_hw::profile::available_prefix_ram_mb(),
            reserve,
            shared,
            self.ram_mb,
        );
        let warm_bytes = usize::try_from(mib)
            .ok()
            .and_then(|n| n.checked_mul(1 << 20))
            .unwrap_or(0);
        println!("Host prefix cache  : {} MiB", warm_bytes >> 20);
        Ok(SnapshotConfig {
            warm_bytes,
            directory: self.directory,
            scope: self.scope,
            quota_bytes: self.quota_bytes,
            fingerprint: hash.finalize().into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_permission_and_private_scope_required() {
        let args = ["--kv-cache-ssd", "kv", "--kv-cache-scope", "private"].map(str::to_string);
        for mode in [ZdrMode::Strict, ZdrMode::Ephemeral, ZdrMode::Standard] {
            for (disk, reuse) in [(true, false), (false, true), (true, true)] {
                let p = ZdrPolicy::from_flags(mode, disk, false, reuse, false, false);
                assert_eq!(
                    Options::parse(&args, p).is_ok(),
                    mode == ZdrMode::Standard && disk && reuse
                );
                assert!(Options::parse(&args[..2], p).is_err());
            }
        }
        let policy = ZdrPolicy::from_flags(ZdrMode::Standard, true, false, true, false, false);
        for extra in [
            "--kv-cache-ssd-mib=0",
            "--kv-cache-ssd-mib=18446744073709551615",
            "--kv-cache-scope=x",
        ] {
            let mut invalid = args.to_vec();
            invalid.push(extra.to_owned());
            assert!(Options::parse(&invalid, policy).is_err());
        }
    }
}
