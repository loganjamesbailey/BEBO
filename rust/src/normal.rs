// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

//! Standard normal density and distribution function.
//!
//! Φ(z) = 1/2 (1 + erf(z / √2)), φ(z) = exp(−z²/2) / √(2π).

/// Density φ(z) of the standard normal distribution.
pub fn standard_normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Cumulative distribution Φ(z) of the standard normal distribution.
pub fn standard_normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + libm::erf(z * std::f64::consts::FRAC_1_SQRT_2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64) {
        let scale = 1.0_f64.max(expected.abs());
        assert!(
            (actual - expected).abs() <= 1e-12 * scale,
            "actual {actual} expected {expected}"
        );
    }

    #[test]
    fn pdf_at_zero_is_one_over_sqrt_two_pi() {
        close(
            standard_normal_pdf(0.0),
            1.0 / (2.0 * std::f64::consts::PI).sqrt(),
        );
    }

    #[test]
    fn cdf_at_zero_is_one_half() {
        close(standard_normal_cdf(0.0), 0.5);
    }

    #[test]
    fn cdf_symmetry() {
        // Φ(−z) = 1 − Φ(z). Published value Φ(1) ≈ 0.8413447460685429.
        close(standard_normal_cdf(1.0), 0.8413447460685429);
        close(standard_normal_cdf(-1.0), 1.0 - 0.8413447460685429);
    }

    #[test]
    fn pdf_at_one() {
        close(standard_normal_pdf(1.0), 0.24197072451914337);
    }
}
