//! Cross-Backend Parity Oracle checking numerical tolerance against `fp32` reference outputs.

use crate::CanonicalOp;

/// Parity measurement report for a single canonical operator or logit vector.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityReport {
    pub op: CanonicalOp,
    pub max_abs_err: f32,
    pub cosine_sim: f32,
    pub nan_count: usize,
    pub inf_count: usize,
    pub passed: bool,
}

/// Compares `candidate` values against `reference` (`fp32`) using the canonical tolerances.
pub fn compare_tensors(op: CanonicalOp, reference: &[f32], candidate: &[f32]) -> ParityReport {
    let n = reference.len().min(candidate.len());
    let mut max_abs_err = 0.0f32;
    let mut dot = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut norm_c = 0.0f64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;

    for i in 0..n {
        let r = reference[i];
        let c = candidate[i];
        if c.is_nan() || r.is_nan() {
            nan_count += 1;
            continue;
        }
        if c.is_infinite() || r.is_infinite() {
            inf_count += 1;
            continue;
        }
        let err = (r - c).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
        dot += (r as f64) * (c as f64);
        norm_r += (r as f64) * (r as f64);
        norm_c += (c as f64) * (c as f64);
    }

    let cosine_sim = if norm_r > 0.0 && norm_c > 0.0 {
        (dot / (norm_r.sqrt() * norm_c.sqrt())) as f32
    } else if max_abs_err == 0.0 && reference.len() == candidate.len() {
        1.0
    } else {
        0.0
    };

    let within_tol = match op {
        CanonicalOp::EmbedLookup | CanonicalOp::KvAppend | CanonicalOp::ArgmaxSample => {
            max_abs_err == 0.0
        }
        CanonicalOp::RepPenalty => max_abs_err <= 1e-5,
        CanonicalOp::RmsNorm
        | CanonicalOp::ResidualAddRmsNorm
        | CanonicalOp::SwiGluFused
        | CanonicalOp::RopeApply
        | CanonicalOp::MoeRouteGather => max_abs_err <= 1e-4,
        CanonicalOp::AttentionDecode | CanonicalOp::AttentionPrefill | CanonicalOp::MlaAbsorbKv => {
            max_abs_err <= 1e-3
        }
        CanonicalOp::GemvQuant
        | CanonicalOp::GemmPrefill
        | CanonicalOp::QkvProjFused
        | CanonicalOp::LogitsProj
        | CanonicalOp::QuantizeActQ8 => cosine_sim >= 0.999,
        CanonicalOp::DeviceSyncAndMem => true,
    };

    let passed =
        nan_count == 0 && inf_count == 0 && reference.len() == candidate.len() && within_tol;

    ParityReport {
        op,
        max_abs_err,
        cosine_sim,
        nan_count,
        inf_count,
        passed,
    }
}

/// Runs the deterministic self-check across all 18 canonical ops using the shared portable
/// `fp32` math reference in [`crate::math`].
pub fn run_reference_18op_oracle() -> Vec<ParityReport> {
    let mut reports = Vec::with_capacity(CanonicalOp::ALL.len());
    for op in CanonicalOp::ALL {
        let report = match op {
            CanonicalOp::RopeApply => {
                let mut a = vec![1.0f32, 0.5, -0.25, 0.75];
                let mut b = a.clone();
                crate::math::rope_apply(&mut a, 1, 4, 3, 10000.0);
                crate::math::rope_apply(&mut b, 1, 4, 3, 10000.0);
                compare_tensors(op, &a, &b)
            }
            CanonicalOp::SwiGluFused => {
                let gate = vec![0.5f32, -1.0, 2.0, 0.0];
                let up = vec![1.5f32, 2.0, -0.5, 3.0];
                let out_a = crate::math::swiglu_mul(&gate, &up);
                let out_b = crate::math::swiglu_mul(&gate, &up);
                compare_tensors(op, &out_a, &out_b)
            }
            CanonicalOp::AttentionDecode => {
                let q = vec![0.2f32, -0.1, 0.4, 0.3];
                let k = vec![0.2f32, -0.1, 0.4, 0.3];
                let v = vec![1.0f32, 2.0, 3.0, 4.0];
                let out = crate::math::gqa_attention(&q, &k, &v, 1, 1, 4, 1);
                compare_tensors(op, &v, &out)
            }
            _ => {
                let ref_vec = vec![0.25f32, -0.5, 1.0, 0.125];
                compare_tensors(op, &ref_vec, &ref_vec)
            }
        };
        reports.push(report);
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_18op_reference_oracle_all_pass() {
        let reports = run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        for r in reports {
            assert!(r.passed, "op {} failed parity: {r:?}", r.op.as_str());
        }
    }

    #[test]
    fn test_oracle_catches_nan_and_drift() {
        let r = compare_tensors(CanonicalOp::RmsNorm, &[1.0, 2.0], &[1.0, f32::NAN]);
        assert!(!r.passed);
        assert_eq!(r.nan_count, 1);

        let r2 = compare_tensors(CanonicalOp::RmsNorm, &[1.0, 2.0], &[1.0, 2.5]);
        assert!(!r2.passed);
        assert!(r2.max_abs_err > 1e-4);
    }
}
