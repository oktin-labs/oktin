use oktin_protocol::SpeculativeMode as Mode;
use std::process::Command;

#[derive(Debug, Default)]
pub struct Speculation {
    pub mode: Option<Mode>,
    pub ngram: bool,
    pub draft: Option<String>,
    pub lookahead: Option<usize>,
    pub adaptive: bool,
}

impl Speculation {
    fn parse(
        args: &[String],
        env: Option<&str>,
        legacy_ngram: bool,
        value_flags: &[&str],
    ) -> Result<Self, &'static str> {
        let mode = Mode::resolve(args, env, value_flags)?;
        let mut path = None;
        let mut lookahead = None;
        let mut ngram = legacy_ngram;
        let mut adaptive = false;
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            match arg {
                "--" => break,
                "--speculative-ngram" => ngram = true,
                "--speculative-adaptive" => adaptive = true,
                "--draft-model" => {
                    path = args
                        .next()
                        .filter(|s| !s.trim().is_empty() && !s.starts_with("--"))
                        .map(String::from)
                }
                "--speculative-k" => lookahead = args.next().and_then(|s| s.parse().ok()),
                _ if value_flags.contains(&arg) => {
                    args.next();
                }
                _ => {}
            }
        }
        let (ngram, draft) = match mode {
            None => (ngram, path),
            Some(Mode::Off) => (false, None),
            Some(Mode::Ngram) => (true, None),
            Some(Mode::Draft) => (
                false,
                Some(path.ok_or("--speculative draft requires --draft-model <path>")?),
            ),
            Some(Mode::Mtp | Mode::Dflash2) => {
                return Err(
                    "the daemon supports --speculative off, ngram or draft. Use a compatible worker for mtp or dflash2",
                );
            }
        };
        Ok(Self {
            mode,
            ngram,
            draft,
            lookahead,
            adaptive,
        })
    }

    pub fn from_args(args: &[String], value_flags: &[&str]) -> Self {
        let env = std::env::var(Mode::ENV).ok();
        let legacy = std::env::var("OKTIN_SPECULATIVE_NGRAM").as_deref() == Ok("1");
        let config =
            Self::parse(args, env.as_deref(), legacy, value_flags).unwrap_or_else(|message| {
                eprintln!("{message}");
                std::process::exit(1)
            });
        if config.mode == Some(Mode::Draft) && !cfg!(feature = "cuda") {
            eprintln!("--speculative draft requires a CUDA-enabled build");
            std::process::exit(1)
        }
        config
    }

    pub fn configure(&self, cmd: &mut Command) {
        if let Some(mode) = self.mode {
            cmd.arg("--speculative").arg(mode.as_str());
        } else if self.ngram {
            cmd.arg("--speculative-ngram");
        }
        if let Some(path) = &self.draft {
            cmd.arg("--draft-model").arg(path);
        }
        if let Some(k) = self.lookahead {
            cmd.arg("--speculative-k").arg(k.to_string());
        }
        if self.adaptive {
            cmd.arg("--speculative-adaptive");
        }
    }

    pub fn reused(&self) {
        if self.mode.is_some() || self.adaptive {
            eprintln!(
                "Using an existing daemon with its original speculative decoding settings. Restart it to apply a new mode."
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_flag_is_opt_in_and_forwarded_to_new_daemons() {
        let plain = Speculation::parse(&[], None, false, &[]).unwrap();
        assert!(!plain.adaptive);
        let args = [
            "--speculative",
            "ngram",
            "--speculative-adaptive",
            "--speculative-k",
            "6",
        ]
        .map(String::from);
        let config = Speculation::parse(&args, None, false, &[]).unwrap();
        assert!(config.ngram && config.adaptive);
        let mut cmd = Command::new("oktin");
        config.configure(&mut cmd);
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            [
                "--speculative",
                "ngram",
                "--speculative-k",
                "6",
                "--speculative-adaptive"
            ]
        );
        let literal = ["--system", "--speculative-adaptive"].map(String::from);
        assert!(
            !Speculation::parse(&literal, None, false, &["--system"])
                .unwrap()
                .adaptive
        );
        let off = [
            "--speculative",
            "off",
            "--speculative-adaptive",
            "--draft-model",
            "unused",
        ]
        .map(String::from);
        let config = Speculation::parse(&off, None, false, &[]).unwrap();
        assert!(config.adaptive && !config.ngram && config.draft.is_none());
    }

    #[test]
    fn off_and_ngram_never_forward_draft_weights() {
        for (mode, ngram) in [("off", false), ("ngram", true)] {
            let args = [
                "--draft-model",
                "draft.bin",
                "--speculative-ngram",
                "--speculative",
                mode,
            ]
            .map(String::from);
            let config = Speculation::parse(&args, Some("draft"), true, &[]).unwrap();
            assert_eq!(config.ngram, ngram);
            assert!(config.draft.is_none());
            let mut cmd = Command::new("oktin");
            config.configure(&mut cmd);
            assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["--speculative", mode]);
        }
    }

    #[test]
    fn draft_requires_an_explicit_path_and_excludes_ngram() {
        for args in [
            vec![],
            vec!["--draft-model"],
            vec!["--draft-model", "--speculative-ngram"],
        ] {
            let args = args.into_iter().map(String::from).collect::<Vec<_>>();
            assert!(Speculation::parse(&args, Some("draft"), false, &[]).is_err());
        }
        let args = ["--draft-model", "draft.bin", "--speculative-k", "5"].map(String::from);
        let config = Speculation::parse(&args, Some("draft"), true, &[]).unwrap();
        assert!(!config.ngram);
        let mut cmd = Command::new("oktin");
        config.configure(&mut cmd);
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            [
                "--speculative",
                "draft",
                "--draft-model",
                "draft.bin",
                "--speculative-k",
                "5"
            ]
        );
    }

    #[test]
    fn literal_prompts_do_not_enable_speculation() {
        let args = [
            "--system",
            "--draft-model",
            "prompt",
            "--",
            "--speculative-ngram",
        ]
        .map(String::from);
        let config = Speculation::parse(&args, None, false, &["--system"]).unwrap();
        assert!(!config.ngram && config.draft.is_none());
    }

    #[test]
    fn legacy_options_are_retained_only_without_a_mode() {
        let config = Speculation::parse(&[], None, false, &[]).unwrap();
        assert!(!config.ngram && config.draft.is_none());
        let args = ["--draft-model", "draft.bin"].map(String::from);
        for (args, old_env) in [
            (&args[..], true),
            (&["--speculative-ngram".into()][..], false),
        ] {
            let config = Speculation::parse(args, None, old_env, &[]).unwrap();
            assert!(config.ngram);
            assert_eq!(config.draft.is_some(), old_env);
        }
        for mode in ["mtp", "dflash2"] {
            assert!(Speculation::parse(&[], Some(mode), false, &[]).is_err());
        }
    }
}
