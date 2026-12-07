// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

//! KL regularizer of a diagonal Gaussian embedding.
//!
//! `GaussianEmbedder` in `src/models.py` penalizes each latent coordinate
//! by `KL(N(μ, σ²) || N(0, 1))` and sums over coordinates and distinct
//! categorical inputs. For one coordinate the closed form is
//!
//! ```text
//! KL = ½ (μ² + σ² − 1 − ln(σ²))
//! ```
//!
//! which is `log(1/σ) + (σ² + μ²) / 2 − 1/2`, the KL between univariate
//! normals specialized to a standard normal prior.

use crate::error::NumericalError;

/// Sum of `KL(N(μ_d, σ_d²) || N(0, 1))` over latent coordinates.
///
/// `mean` and `std_dev` are the variational parameters of one categorical
/// input. Callers that mirror `_kl_xg_gaussian` sum this function over the
/// distinct inputs of each embedder.
pub fn kl_diag_vs_standard_normal(mean: &[f64], std_dev: &[f64]) -> Result<f64, NumericalError> {
    if mean.len() != std_dev.len() {
        return Err(NumericalError::DimensionMismatch {
            name: "std_dev",
            expected: mean.len(),
            actual: std_dev.len(),
        });
    }
    let mut total = 0.0;
    for (&mu, &sigma) in mean.iter().zip(std_dev.iter()) {
        if !mu.is_finite() || !sigma.is_finite() {
            return Err(NumericalError::NonFinite);
        }
        if sigma <= 0.0 {
            return Err(NumericalError::NonPositiveStdDev);
        }
        let variance = sigma * sigma;
        total += 0.5 * (mu * mu + variance - 1.0 - variance.ln());
    }
    Ok(total)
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
    fn standard_normal_has_zero_kl() {
        close(kl_diag_vs_standard_normal(&[0.0], &[1.0]).unwrap(), 0.0);
    }

    #[test]
    fn unit_variance_mean_shift_is_half_mu_squared() {
        // σ = 1 ⇒ KL = μ² / 2. For μ = 1 this is exactly 1/2.
        close(kl_diag_vs_standard_normal(&[1.0], &[1.0]).unwrap(), 0.5);
        close(kl_diag_vs_standard_normal(&[-2.0], &[1.0]).unwrap(), 2.0);
    }

    #[test]
    fn matches_univariate_formula() {
        let mu = 0.5_f64;
        let sigma = 2.0_f64;
        let variance = sigma * sigma;
        let by_formula = 0.5 * (mu * mu + variance - 1.0 - variance.ln());
        close(
            kl_diag_vs_standard_normal(&[mu], &[sigma]).unwrap(),
            by_formula,
        );
        close(by_formula, 0.9318528194400547);
    }

    #[test]
    fn sums_independent_coordinates() {
        let total = kl_diag_vs_standard_normal(&[0.5, -1.0], &[2.0, 0.5]).unwrap();
        let first = kl_diag_vs_standard_normal(&[0.5], &[2.0]).unwrap();
        let second = kl_diag_vs_standard_normal(&[-1.0], &[0.5]).unwrap();
        close(total, first + second);
    }

    #[test]
    fn empty_embedding_is_zero() {
        close(kl_diag_vs_standard_normal(&[], &[]).unwrap(), 0.0);
    }

    #[test]
    fn rejects_non_positive_scale_and_length_mismatch() {
        assert_eq!(
            kl_diag_vs_standard_normal(&[0.0], &[0.0]),
            Err(NumericalError::NonPositiveStdDev)
        );
        assert!(matches!(
            kl_diag_vs_standard_normal(&[0.0, 1.0], &[1.0]),
            Err(NumericalError::DimensionMismatch { .. })
        ));
    }
}
