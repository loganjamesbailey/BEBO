// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

//! ARD squared-exponential kernel used by `BayesianGP`.
//!
//! `src/bayesian_gp.py` `_rbf` evaluates
//!
//! ```text
//! k(x, x′) = σ² exp(− Σ_d ((x_d − x′_d) / ℓ_d)² )
//! ```
//!
//! Lengthscales are applied before the square, and there is no factor of
//! 1/2 inside the exponential. Squared distances that come out slightly
//! negative from cancellation are clamped to zero, matching
//! `_squared_distance`.

use crate::error::NumericalError;

/// Squared distance after dividing each coordinate by its lengthscale.
///
/// The result is at least zero.
pub fn scaled_squared_distance(
    x1: &[f64],
    x2: &[f64],
    scales: &[f64],
) -> Result<f64, NumericalError> {
    if x1.len() != scales.len() {
        return Err(NumericalError::DimensionMismatch {
            name: "x1",
            expected: scales.len(),
            actual: x1.len(),
        });
    }
    if x2.len() != scales.len() {
        return Err(NumericalError::DimensionMismatch {
            name: "x2",
            expected: scales.len(),
            actual: x2.len(),
        });
    }
    let mut distance = 0.0;
    for ((&a, &b), &scale) in x1.iter().zip(x2.iter()).zip(scales.iter()) {
        if !a.is_finite() || !b.is_finite() || !scale.is_finite() {
            return Err(NumericalError::NonFinite);
        }
        if scale <= 0.0 {
            return Err(NumericalError::NonPositiveScale);
        }
        let delta = (a - b) / scale;
        distance += delta * delta;
    }
    Ok(distance.max(0.0))
}

/// Scalar ARD squared-exponential covariance.
pub fn rbf(x1: &[f64], x2: &[f64], scales: &[f64], variance: f64) -> Result<f64, NumericalError> {
    if !variance.is_finite() {
        return Err(NumericalError::NonFinite);
    }
    if variance < 0.0 {
        return Err(NumericalError::NegativeVariance);
    }
    let distance = scaled_squared_distance(x1, x2, scales)?;
    Ok(variance * (-distance).exp())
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
    fn diagonal_equals_variance() {
        let x = [0.3, -1.5, 4.0];
        let scales = [0.5, 2.0, 1.25];
        close(rbf(&x, &x, &scales, 1.7).unwrap(), 1.7);
    }

    #[test]
    fn unit_separation_is_exp_minus_one() {
        // k(0, 1) = exp(−1) with ℓ = 1, σ² = 1.
        close(rbf(&[0.0], &[1.0], &[1.0], 1.0).unwrap(), (-1.0_f64).exp());
        close(
            rbf(&[0.0], &[1.0], &[1.0], 1.0).unwrap(),
            0.36787944117144233,
        );
    }

    #[test]
    fn ard_scales_each_coordinate() {
        // Δ = (1, 2), ℓ = (1, 2) ⇒ scaled distance squared = 1 + 1 = 2
        // k = 2 exp(−2)
        let value = rbf(&[0.0, 0.0], &[1.0, 2.0], &[1.0, 2.0], 2.0).unwrap();
        close(value, 2.0 * (-2.0_f64).exp());
        close(value, 0.2706705664732254);
    }

    #[test]
    fn kernel_is_symmetric() {
        let x1 = [0.2, 0.8];
        let x2 = [-0.4, 1.5];
        let scales = [0.3, 1.1];
        close(
            rbf(&x1, &x2, &scales, 0.8).unwrap(),
            rbf(&x2, &x1, &scales, 0.8).unwrap(),
        );
    }

    #[test]
    fn identical_points_have_zero_scaled_distance() {
        close(
            scaled_squared_distance(&[1.0, 2.0], &[1.0, 2.0], &[0.5, 3.0]).unwrap(),
            0.0,
        );
    }
}
