//! Offline fixed-width capture comparison, without model or GPU dependencies.
//! Usage: qwen4_compare REFERENCE_DIRECTORY NATIVE_DIRECTORY 35|38
//! Writes comparison.layers.csv, comparison.steps.jsonl, comparison.summary.json
//! in NATIVE_DIRECTORY. Step zero is prefill; steps 1 through 63 are decode.
use oktin_loader::json_min::parse_json;
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const STEPS: usize = 64;
const VOCAB: usize = 248320;
type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy)]
struct Geometry {
    layers: usize,
    hidden: usize,
    value: usize,
    experts: usize,
    top_k: usize,
}
impl Geometry {
    fn variant(name: &str) -> Result<Self> {
        let (layers, hidden, value, experts, top_k) = match name {
            "35" => (40, 2048, 4096, 256, 8),
            "38" => (48, 2560, 6144, 512, 10),
            _ => return Err("model variant must be 35 or 38".into()),
        };
        Ok(Self {
            layers,
            hidden,
            value,
            experts,
            top_k,
        })
    }
}
struct Boundary {
    name: &'static str,
    start: usize,
    rows: usize,
    width: usize,
    gdn: bool,
}
struct Layout {
    boundaries: Vec<Boundary>,
    bf16_bytes: usize,
}
impl Layout {
    fn new(g: Geometry) -> Self {
        let l = g.layers;
        let h = g.hidden;
        let mut start = 0;
        let boundaries = [
            ("a_res", l, 4 * h, false),
            ("attn_in", l, h, false),
            ("qkvz", 3 * l / 4, 4 * h + g.value, true),
            ("gdn_x", 3 * l / 4, g.value, true),
            ("gdn_y", 3 * l / 4, h, true),
            ("attn_out", l, h, false),
            ("m_res", l, 4 * h, false),
            ("mlp_in", l, h, false),
            ("router", l, g.experts, false),
            ("mlp_out", l, h, false),
            ("final", 1, 4 * h, false),
            ("head", 1, h, false),
            ("logits", 1, VOCAB, false),
        ]
        .into_iter()
        .map(|(name, rows, width, gdn)| {
            let b = Boundary {
                name,
                start,
                rows,
                width,
                gdn,
            };
            start += 2 * rows * width;
            b
        })
        .collect();
        Self {
            boundaries,
            bf16_bytes: start,
        }
    }
    fn validate(&self, bytes: &[u8], native: bool) -> Result<()> {
        if bytes.len() == self.bf16_bytes || (native && bytes.len() == self.bf16_bytes + 4 * VOCAB)
        {
            Ok(())
        } else {
            Err(format!(
                "expected {} BF16 bytes{}; got {}",
                self.bf16_bytes,
                if native {
                    format!(" or {} bytes with FP32 logits", self.bf16_bytes + 4 * VOCAB)
                } else {
                    String::new()
                },
                bytes.len()
            ))
        }
    }
}
impl Boundary {
    fn row<'a>(&self, bytes: &'a [u8], row: usize) -> &'a [u8] {
        let start = self.start + 2 * row * self.width;
        &bytes[start..start + 2 * self.width]
    }
    fn layer(&self, row: usize) -> Option<usize> {
        if matches!(self.name, "final" | "head" | "logits") {
            None
        } else if self.gdn {
            Some(row / 3 * 4 + row % 3)
        } else {
            Some(row)
        }
    }
}

#[derive(Clone, Copy)]
enum Encoding {
    Bf16,
    F32,
}
impl Encoding {
    fn width(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}
fn values(bytes: &[u8], encoding: Encoding) -> impl Iterator<Item = f32> + '_ {
    bytes
        .chunks_exact(encoding.width())
        .map(move |b| match encoding {
            Encoding::Bf16 => f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16),
            Encoding::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        })
}
#[derive(Clone, Default)]
struct Stats {
    samples: u64,
    elements: u64,
    exact: u64,
    reference_sq: f64,
    error_sq: f64,
    max_abs: f64,
}
impl Stats {
    fn measure(reference: &[u8], native: &[u8], encoding: Encoding) -> Result<Self> {
        if !reference.len().is_multiple_of(2)
            || native.len() != reference.len() / 2 * encoding.width()
        {
            return Err("incompatible comparison widths".into());
        }
        let mut s = Self {
            samples: 1,
            ..Self::default()
        };
        for (i, (a, b)) in values(reference, Encoding::Bf16)
            .zip(values(native, encoding))
            .enumerate()
        {
            if !a.is_finite() || !b.is_finite() {
                return Err(format!("nonfinite element {i}: reference={a}, native={b}"));
            }
            let a64 = f64::from(a);
            let error = f64::from(b) - a64;
            s.elements += 1;
            s.exact += u64::from(a.to_bits() == b.to_bits());
            s.reference_sq += a64 * a64;
            s.error_sq += error * error;
            s.max_abs = s.max_abs.max(error.abs());
        }
        Ok(s)
    }
    fn add(&mut self, o: &Self) {
        self.samples += o.samples;
        self.elements += o.elements;
        self.exact += o.exact;
        self.reference_sq += o.reference_sq;
        self.error_sq += o.error_sq;
        self.max_abs = self.max_abs.max(o.max_abs);
    }
    fn relative(&self) -> f64 {
        if self.reference_sq == 0. {
            if self.error_sq == 0. {
                0.
            } else {
                f64::INFINITY
            }
        } else {
            (self.error_sq / self.reference_sq).sqrt()
        }
    }
    fn json(&self) -> String {
        format!(
            r#"{{"samples":{},"elements":{},"exact_elements":{},"relative_l2":{},"reference_l2":{},"error_l2":{},"max_abs_error":{}}}"#,
            self.samples,
            self.elements,
            self.exact,
            number(self.relative()),
            self.reference_sq.sqrt(),
            self.error_sq.sqrt(),
            self.max_abs
        )
    }
}
fn number(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".into()
    }
}
fn ranked(scores: &[f32]) -> Vec<usize> {
    let mut ids = (0..scores.len()).collect::<Vec<_>>();
    ids.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    ids
}
struct Routes {
    matches: bool,
    overlap: usize,
    reference_tie: bool,
    native_tie: bool,
}
fn compare_routes(reference: &[f32], native: &[f32], k: usize) -> Routes {
    let r = ranked(reference);
    let n = ranked(native);
    let overlap = r[..k].iter().filter(|id| n[..k].contains(id)).count();
    Routes {
        matches: overlap == k,
        overlap,
        reference_tie: k < r.len() && reference[r[k - 1]] == reference[r[k]],
        native_tie: k < n.len() && native[n[k - 1]] == native[n[k]],
    }
}
fn argmax(scores: &[f32]) -> usize {
    scores
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0
}
fn margin(scores: &[f32]) -> f64 {
    let (a, b) =
        scores
            .iter()
            .copied()
            .fold((f32::NEG_INFINITY, f32::NEG_INFINITY), |(a, b), v| {
                if v > a {
                    (v, a)
                } else if v > b {
                    (a, v)
                } else {
                    (a, b)
                }
            });
    f64::from(a) - f64::from(b)
}
fn log_partition(scores: &[f32]) -> (f64, f64) {
    let max = f64::from(scores[argmax(scores)]);
    let shifted = scores
        .iter()
        .map(|&v| (f64::from(v) - max).exp())
        .sum::<f64>()
        .ln();
    (max, shifted)
}
fn kl(reference: &[f32], native: &[f32]) -> f64 {
    let (rmax, rsum) = log_partition(reference);
    let (nmax, nsum) = log_partition(native);
    reference
        .iter()
        .zip(native)
        .map(|(&a, &b)| {
            let log_p = (f64::from(a) - rmax) - rsum;
            log_p.exp() * (log_p - ((f64::from(b) - nmax) - nsum))
        })
        .sum::<f64>()
        .max(0.)
}

#[derive(Default)]
struct Aggregate {
    stats: Stats,
    route_rows: u64,
    route_matches: u64,
    route_overlap: u64,
    route_total: u64,
    reference_ties: u64,
    native_ties: u64,
}
impl Aggregate {
    fn add(&mut self, stats: &Stats, routes: Option<&Routes>, k: usize) {
        self.stats.add(stats);
        if let Some(r) = routes {
            self.route_rows += 1;
            self.route_matches += u64::from(r.matches);
            self.route_overlap += r.overlap as u64;
            self.route_total += k as u64;
            self.reference_ties += u64::from(r.reference_tie);
            self.native_ties += u64::from(r.native_tie);
        }
    }
    fn json(&self) -> String {
        format!(
            r#"{{"metrics":{},"router_layers":{},"router_set_matches":{},"router_overlap":{},"router_routes":{},"reference_cutoff_ties":{},"native_cutoff_ties":{}}}"#,
            self.stats.json(),
            self.route_rows,
            self.route_matches,
            self.route_overlap,
            self.route_total,
            self.reference_ties,
            self.native_ties
        )
    }
}
#[derive(Default)]
struct Phase {
    steps: u64,
    matches: u64,
    f32_steps: u64,
    f32_matches: u64,
    kl_sum: f64,
    kl_max: f64,
    f32_kl_sum: f64,
    f32_kl_max: f64,
}
impl Phase {
    fn json(&self) -> String {
        format!(
            r#"{{"steps":{},"top1_matches":{},"mean_kl_reference_to_native":{},"max_kl_reference_to_native":{},"fp32_steps":{},"fp32_top1_matches":{},"fp32_mean_kl_reference_to_native":{},"fp32_max_kl_reference_to_native":{}}}"#,
            self.steps,
            self.matches,
            self.kl_sum / self.steps.max(1) as f64,
            self.kl_max,
            self.f32_steps,
            self.f32_matches,
            number(self.f32_kl_sum / self.f32_steps as f64),
            self.f32_kl_max
        )
    }
}
fn read_ids(directory: &Path) -> Result<Vec<usize>> {
    let source = fs::read_to_string(directory.join("answer.ids")).map_err(|e| e.to_string())?;
    let json = parse_json(&source)?;
    let ids = json
        .as_array()
        .filter(|a| a.len() == STEPS)
        .ok_or("answer.ids must contain exactly 64 IDs")?;
    ids.iter()
        .map(|id| {
            id.as_f64()
                .filter(|&v| v >= 0. && v < VOCAB as f64 && v.fract() == 0.)
                .map(|v| v as usize)
                .ok_or_else(|| "invalid answer ID".into())
        })
        .collect()
}
fn capture(directory: &Path, step: usize, layout: &Layout, native: bool) -> Result<Vec<u8>> {
    let path = directory.join(format!("{step:03}.bin"));
    let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    layout
        .validate(&bytes, native)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(bytes)
}
fn output(path: &Path) -> Result<BufWriter<File>> {
    File::create(path)
        .map(BufWriter::new)
        .map_err(|e| format!("{}: {e}", path.display()))
}
fn phase(step: usize) -> &'static str {
    if step == 0 { "prefill" } else { "decode" }
}
fn csv_row(
    writer: &mut impl Write,
    step: usize,
    layer: Option<usize>,
    boundary: &str,
    stats: &Stats,
    routes: Option<&Routes>,
    k: usize,
) -> Result<()> {
    let phase = phase(step);
    let router = routes.map_or_else(
        || ",,,,".into(),
        |r| {
            format!(
                "{},{},{},{},{}",
                r.matches, r.overlap, k, r.reference_tie, r.native_tie
            )
        },
    );
    writeln!(
        writer,
        "{step},{phase},{},{boundary},{},{},{},{},{},{},{router}",
        layer.map_or_else(String::new, |v| v.to_string()),
        stats.elements,
        stats.exact,
        stats.relative(),
        stats.reference_sq.sqrt(),
        stats.error_sq.sqrt(),
        stats.max_abs
    )
    .map_err(|e| e.to_string())
}

fn compare(reference: &Path, native: &Path, variant: &str) -> Result<()> {
    let g = Geometry::variant(variant)?;
    let layout = Layout::new(g);
    let expected = read_ids(reference)?;
    let mut csv = output(&native.join("comparison.layers.csv"))?;
    writeln!(csv, "step,phase,layer,boundary,elements,exact_elements,relative_l2,reference_l2,error_l2,max_abs_error,router_set_match,router_overlap,router_top_k,reference_cutoff_tie,native_cutoff_tie").map_err(|e| e.to_string())?;
    let mut steps = output(&native.join("comparison.steps.jsonl"))?;
    let mut aggregates = BTreeMap::<(&str, &str), Aggregate>::new();
    let mut phases = BTreeMap::<&str, Phase>::new();
    for (step, &expected) in expected.iter().enumerate() {
        let phase = phase(step);
        let r = capture(reference, step, &layout, false)?;
        let n = capture(native, step, &layout, true)?;
        let mut total = Aggregate::default();
        for boundary in &layout.boundaries {
            for row in 0..boundary.rows {
                let a = boundary.row(&r, row);
                let b = boundary.row(&n, row);
                let stats = Stats::measure(a, b, Encoding::Bf16).map_err(|e| {
                    format!(
                        "step {step} {} layer {:?}: {e}",
                        boundary.name,
                        boundary.layer(row)
                    )
                })?;
                let routes = (boundary.name == "router").then(|| {
                    compare_routes(
                        &values(a, Encoding::Bf16).collect::<Vec<_>>(),
                        &values(b, Encoding::Bf16).collect::<Vec<_>>(),
                        g.top_k,
                    )
                });
                csv_row(
                    &mut csv,
                    step,
                    boundary.layer(row),
                    boundary.name,
                    &stats,
                    routes.as_ref(),
                    g.top_k,
                )?;
                total.add(&stats, routes.as_ref(), g.top_k);
                aggregates.entry((phase, boundary.name)).or_default().add(
                    &stats,
                    routes.as_ref(),
                    g.top_k,
                );
            }
        }
        let logits = layout.boundaries.last().unwrap();
        let rlogits = values(logits.row(&r, 0), Encoding::Bf16).collect::<Vec<_>>();
        let nlogits = values(logits.row(&n, 0), Encoding::Bf16).collect::<Vec<_>>();
        let reference_token = argmax(&rlogits);
        if reference_token != expected {
            return Err(format!(
                "reference step {step}: BF16 argmax {reference_token} disagrees with answer.ids {expected}"
            ));
        }
        let token = argmax(&nlogits);
        let divergence = kl(&rlogits, &nlogits);
        let p = phases.entry(phase).or_default();
        p.steps += 1;
        p.matches += u64::from(token == expected);
        p.kl_sum += divergence;
        p.kl_max = p.kl_max.max(divergence);
        let mut raw = "null".to_owned();
        if n.len() > layout.bf16_bytes {
            let tail = &n[layout.bf16_bytes..];
            let stats = Stats::measure(logits.row(&r, 0), tail, Encoding::F32)
                .map_err(|e| format!("step {step} FP32 logits: {e}"))?;
            csv_row(&mut csv, step, None, "logits_fp32", &stats, None, 0)?;
            aggregates
                .entry((phase, "logits_fp32"))
                .or_default()
                .add(&stats, None, 0);
            let scores = values(tail, Encoding::F32).collect::<Vec<_>>();
            let raw_token = argmax(&scores);
            let raw_kl = kl(&rlogits, &scores);
            p.f32_steps += 1;
            p.f32_matches += u64::from(raw_token == expected);
            p.f32_kl_sum += raw_kl;
            p.f32_kl_max = p.f32_kl_max.max(raw_kl);
            raw = format!(
                r#"{{"top1":{raw_token},"top1_match":{},"margin":{},"kl_reference_to_native":{},"metrics":{}}}"#,
                raw_token == expected,
                margin(&scores),
                raw_kl,
                stats.json()
            );
        }
        writeln!(steps, r#"{{"step":{step},"phase":"{phase}","expected_token":{expected},"reference_top1":{reference_token},"reference_margin":{},"native_top1":{token},"top1_match":{},"native_margin":{},"kl_reference_to_native":{divergence},"bf16":{},"fp32_logits":{raw}}}"#,
            margin(&rlogits), token == expected, margin(&nlogits), total.json()).map_err(|e| e.to_string())?;
    }
    csv.flush().map_err(|e| e.to_string())?;
    steps.flush().map_err(|e| e.to_string())?;
    let mut summary = format!(
        r#"{{"variant":"{variant}","steps":64,"kl_direction":"reference_to_native","layer_index_base":0,"router_tie_break":"lowest_expert_id","undefined_relative_l2":"null when reference norm is zero and error is nonzero","phases":{{"#
    );
    for (i, (phase, stats)) in phases.iter().enumerate() {
        if i > 0 {
            summary.push(',');
        }
        write!(summary, "\"{phase}\":{}", stats.json()).unwrap();
    }
    summary.push_str("},\"boundaries\":[");
    for (i, ((phase, name), stats)) in aggregates.iter().enumerate() {
        if i > 0 {
            summary.push(',');
        }
        write!(
            summary,
            r#"{{"phase":"{phase}","boundary":"{name}","comparison":{}}}"#,
            stats.json()
        )
        .unwrap();
    }
    summary.push_str("]}\n");
    fs::write(native.join("comparison.summary.json"), &summary).map_err(|e| e.to_string())?;
    print!("{summary}");
    Ok(())
}
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let result = if let [reference, native, variant] = args.as_slice() {
        compare(Path::new(reference), Path::new(native), variant)
    } else {
        Err("usage: qwen4_compare REFERENCE_DIRECTORY NATIVE_DIRECTORY 35|38".into())
    };
    if let Err(error) = result {
        eprintln!("qwen4_compare: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bf16(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }
    #[test]
    fn measures_relative_error_exact_bits_and_zero_reference() {
        let s = Stats::measure(&bf16(&[1., 2.]), &bf16(&[1., 3.]), Encoding::Bf16).unwrap();
        assert_eq!((s.elements, s.exact, s.max_abs), (2, 1, 1.));
        assert!((s.relative() - 1. / 5f64.sqrt()).abs() < 1e-12);
        let z = Stats::measure(&bf16(&[0.]), &bf16(&[1.]), Encoding::Bf16).unwrap();
        assert!(z.relative().is_infinite());
        assert!(z.json().contains("\"relative_l2\":null"));
        assert!(Stats::measure(&bf16(&[1.]), &bf16(&[f32::NAN]), Encoding::Bf16).is_err());
    }
    #[test]
    fn router_sets_use_lowest_id_and_expose_cutoff_ties() {
        let r = compare_routes(&[2., 1., 1., 0.], &[2., 0., 1., 1.], 2);
        assert!(!r.matches);
        assert_eq!(r.overlap, 1);
        assert!(r.reference_tie && r.native_tie);
        assert_eq!(argmax(&[2., 2., 1.]), 0);
    }
    #[test]
    fn kl_and_unrounded_logits_are_distinct() {
        let divergence = kl(&[0., 0.], &[3f32.ln(), 0.]);
        assert!((divergence - 0.5 * (4f64 / 3.).ln()).abs() < 1e-7);
        assert_eq!(kl(&[1., 2.], &[1., 2.]), 0.);
        let raw = [1.001f32, 1.002]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let rounded = bf16(&[1., 1.]);
        let stats = Stats::measure(&rounded, &raw, Encoding::F32).unwrap();
        assert_eq!(stats.exact, 0);
        assert_eq!(
            argmax(&values(&rounded, Encoding::Bf16).collect::<Vec<_>>()),
            0
        );
        assert_eq!(argmax(&values(&raw, Encoding::F32).collect::<Vec<_>>()), 1);
    }
    #[test]
    fn layouts_map_gdn_rows_and_check_optional_fp32_tail() {
        for name in ["35", "38"] {
            let g = Geometry::variant(name).unwrap();
            let l = Layout::new(g);
            let qkv = &l.boundaries[2];
            assert_eq!(qkv.rows, 3 * g.layers / 4);
            assert_eq!(qkv.layer(3), Some(4));
            assert_eq!(qkv.layer(qkv.rows - 1), Some(g.layers - 2));
            assert_eq!(l.boundaries[3].width, g.value);
            assert_eq!(l.boundaries[4].width, g.hidden);
            assert!(l.boundaries.last().unwrap().layer(0).is_none());
            assert!(l.validate(&vec![0; l.bf16_bytes], false).is_ok());
            assert!(l.validate(&vec![0; l.bf16_bytes + 4 * VOCAB], true).is_ok());
            assert!(l.validate(&vec![0; l.bf16_bytes + 2], true).is_err());
        }
    }

    #[test]
    fn compares_a_complete_offline_fixture_and_emits_valid_artifacts() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("qwen4-compare-{}-{unique}", std::process::id()));
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        let reference = root.join("ref");
        let native = root.join("run");
        fs::create_dir_all(&reference).unwrap();
        fs::create_dir_all(&native).unwrap();
        let layout = Layout::new(Geometry::variant("35").unwrap());
        let mut bytes = vec![0; layout.bf16_bytes];
        let offset = layout.boundaries.last().unwrap().start;
        bytes[offset..offset + 4].copy_from_slice(&bf16(&[1., 1.]));
        fs::write(reference.join("base.bin"), &bytes).unwrap();
        let mut raw = vec![0f32; VOCAB];
        raw[..2].copy_from_slice(&[1.001, 1.002]);
        bytes.extend(raw.into_iter().flat_map(f32::to_le_bytes));
        fs::write(native.join("base.bin"), bytes).unwrap();
        fs::write(
            reference.join("answer.ids"),
            format!("[{}]", vec!["0"; STEPS].join(",")),
        )
        .unwrap();
        for step in 0..STEPS {
            for directory in [&reference, &native] {
                fs::hard_link(
                    directory.join("base.bin"),
                    directory.join(format!("{step:03}.bin")),
                )
                .unwrap();
            }
        }
        compare(&reference, &native, "35").unwrap();
        let summaries = fs::read_to_string(native.join("comparison.steps.jsonl")).unwrap();
        assert_eq!(summaries.lines().count(), STEPS);
        for line in summaries.lines() {
            let json = parse_json(line).unwrap();
            let row = json.as_object().unwrap();
            assert_eq!(row["top1_match"].as_bool(), Some(true));
            let raw = row["fp32_logits"].as_object().unwrap();
            assert_eq!(raw["top1"].as_u64(), Some(1));
            assert_eq!(raw["top1_match"].as_bool(), Some(false));
        }
        let summary =
            parse_json(&fs::read_to_string(native.join("comparison.summary.json")).unwrap())
                .unwrap();
        let phases = summary.as_object().unwrap()["phases"].as_object().unwrap();
        assert_eq!(
            phases["prefill"].as_object().unwrap()["steps"].as_u64(),
            Some(1)
        );
        assert_eq!(
            phases["decode"].as_object().unwrap()["steps"].as_u64(),
            Some(63)
        );
        let csv = fs::read_to_string(native.join("comparison.layers.csv")).unwrap();
        assert!(csv.lines().all(|line| line.split(',').count() == 15));
        fs::write(
            reference.join("answer.ids"),
            format!("[{}]", vec!["1"; STEPS].join(",")),
        )
        .unwrap();
        assert!(
            compare(&reference, &native, "35")
                .unwrap_err()
                .contains("reference step 0")
        );
    }
}
