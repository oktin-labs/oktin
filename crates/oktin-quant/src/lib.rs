//! Pure stateless quantization primitives for Oktin:
//! - `Q4_G64` / `I2S` matrix quantization & dot products (`quant`)
//! - `Q2_I64`–`Q8_G64` multi-tier ladder, exact-fit bpw planner, & KL eval (`quant_ladder`)
//! - `QuaRot` Hadamard rotation & optional `E8P` lattice (`hadamard_quant`)

pub mod hadamard_quant;
pub mod quant;
pub mod quant_ladder;

pub use quant::{dot_i2s_row, dot_q4_g64_row, I2SMatrix, Q4Matrix, Q4_GROUP_SIZE};

/// Deterministic SplitMix64 PRNG for regenerating Rademacher `±1` signs from a `u64` seed.
#[inline]
pub fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut x =
        seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    if (x & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform (`O(N log N)` add/sub only).
/// `buf.len()` must be a power of two.
pub fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        for chunk in buf.chunks_exact_mut(h * 2) {
            let (left, right) = chunk.split_at_mut(h);
            for i in 0..h {
                let a = left[i];
                let b = right[i];
                left[i] = a + b;
                right[i] = a - b;
            }
        }
        h *= 2;
    }
    let norm = 1.0 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= norm;
    }
}
