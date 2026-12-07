// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

//! Expected improvement.
//!
//! For maximization, Jones, Schonlau, and Welch (Journal of Global
//! Optimization, 1998) and the routine cited in
//! `src/bayesian_optimization.py` (Krasser, 2018,
//! <https://krasserm.github.io/2018/03/21/bayesian-optimization>):
//!
//! ```text
//! imp = μ − f* − ξ
//! z   = imp / σ
//! EI  = imp · Φ(z) + σ · φ(z)     if σ > 0
//! EI  = 0                          if σ = 0
//! ```
//!
//! Minimization uses the same expression on the negated objective
//! (μ′ = −μ, f*′ = −f*), so the returned value is always an improvement
//! of the chosen sense: larger is a better candidate. The Python helper
//! instead returns the negation of that value when `mode="min"`, because
//! `scipy.optimize.minimize` consumes it, and it also passes `xi=-xi`.
//! See REVIEW.md.

use crate::error::NumericalError;
use crate::normal::{standard_normal_cdf, standard_normal_pdf};

/// Which direction of the black-box objective is an improvement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Larger objective values are better.
    Maximize,
    /// Smaller objective values are better.
    Minimize,
}

/// Expected improvement of one Gaussian posterior marginal.
///
/// `best` is the incumbent: the largest observation so far when
/// `objective` is [`Objective::Maximize`], and the smallest when it is
/// [`Objective::Minimize`]. `xi` is the exploration offset ξ. `xi = 0`
/// is analytic EI. A positive `xi` withholds credit from tiny improvements.
pub fn expected_improvement(
    mean: f64,
    std_dev: f64,
    best: f64,
    xi: f64,
    objective: Objective,
) -> Result<f64, NumericalError> {
    if objective == Objective::Minimize {
        return expected_improvement(-mean, std_dev, -best, xi, Objective::Maximize);
    }
    if ![mean, std_dev, best, xi].iter().all(|v| v.is_finite()) {
        return Err(NumericalError::NonFinite);
    }
    if std_dev < 0.0 {
        return Err(NumericalError::NegativeStdDev);
    }
    if std_dev == 0.0 {
        // Krasser (2018), the reference named in the Python docstring:
        // a noiseless duplicate has σ = 0 and contributes no improvement.
        return Ok(0.0);
    }
    let improvement = mean - best - xi;
    let z = improvement / std_dev;
    Ok(improvement * standard_normal_cdf(z) + std_dev * standard_normal_pdf(z))
}

/// Elementwise expected improvement. `mean` and `std_dev` must have the same length.
pub fn expected_improvement_slice(
    mean: &[f64],
    std_dev: &[f64],
    best: f64,
    xi: f64,
    objective: Objective,
) -> Result<Vec<f64>, NumericalError> {
    if mean.len() != std_dev.len() {
        return Err(NumericalError::DimensionMismatch {
            name: "std_dev",
            expected: mean.len(),
            actual: std_dev.len(),
        });
    }
    mean.iter()
        .zip(std_dev.iter())
        .map(|(&m, &s)| expected_improvement(m, s, best, xi, objective))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NumericalError;
    use crate::normal::{standard_normal_cdf, standard_normal_pdf};

    fn close(actual: f64, expected: f64) {
        let scale = 1.0_f64.max(expected.abs());
        assert!(
            (actual - expected).abs() <= 1e-12 * scale,
            "actual {actual} expected {expected}"
        );
    }

    #[test]
    fn matches_jones_formula_with_published_normal_constants() {
        // μ = 1, σ = 1, f* = 0, ξ = 0 ⇒ z = 1
        // EI = Φ(1) + φ(1)
        let ei = expected_improvement(1.0, 1.0, 0.0, 0.0, Objective::Maximize).unwrap();
        close(ei, 0.8413447460685429 + 0.24197072451914337);
    }

    #[test]
    fn zero_mean_unit_noise_is_standard_density() {
        // z = 0, EI = φ(0) = 1/√(2π)
        let ei = expected_improvement(0.0, 1.0, 0.0, 0.0, Objective::Maximize).unwrap();
        close(ei, standard_normal_pdf(0.0));
        close(ei, 0.3989422804014327);
    }

    #[test]
    fn formula_with_exploration_offset() {
        let mean = 0.2;
        let std_dev = 0.5;
        let best = 0.0;
        let xi = 0.01;
        let improvement = mean - best - xi;
        let z = improvement / std_dev;
        let by_formula = improvement * standard_normal_cdf(z) + std_dev * standard_normal_pdf(z);
        let ei = expected_improvement(mean, std_dev, best, xi, Objective::Maximize).unwrap();
        close(ei, by_formula);
        close(ei, 0.308_702_125_240_323_9);
    }

    #[test]
    fn minimization_is_maximization_of_the_negated_objective() {
        // Incumbent best = 1, predictive mean = 0, so a minimizer is ahead.
        // EI = Φ(1) + φ(1), the same constant as the unit maximization case.
        let ei = expected_improvement(0.0, 1.0, 1.0, 0.0, Objective::Minimize).unwrap();
        close(ei, 0.8413447460685429 + 0.24197072451914337);
        let flipped = expected_improvement(-0.0, 1.0, -1.0, 0.0, Objective::Maximize).unwrap();
        close(ei, flipped);
    }

    #[test]
    fn zero_std_dev_contributes_nothing() {
        let ei = expected_improvement(5.0, 0.0, 0.0, 0.0, Objective::Maximize).unwrap();
        close(ei, 0.0);
    }

    #[test]
    fn hopeless_prediction_has_negligible_improvement() {
        let ei = expected_improvement(-10.0, 0.1, 0.0, 0.0, Objective::Maximize).unwrap();
        assert!(ei.abs() < 1e-12);
    }

    #[test]
    fn rejects_negative_std_dev_and_non_finite_input() {
        assert_eq!(
            expected_improvement(0.0, -0.1, 0.0, 0.0, Objective::Maximize),
            Err(NumericalError::NegativeStdDev)
        );
        assert_eq!(
            expected_improvement(f64::NAN, 1.0, 0.0, 0.0, Objective::Maximize),
            Err(NumericalError::NonFinite)
        );
    }

    #[test]
    fn slice_matches_scalar_calls() {
        let means = [0.0, 1.0];
        let stds = [1.0, 1.0];
        let batch =
            expected_improvement_slice(&means, &stds, 0.0, 0.0, Objective::Maximize).unwrap();
        assert_eq!(batch.len(), 2);
        close(
            batch[0],
            expected_improvement(0.0, 1.0, 0.0, 0.0, Objective::Maximize).unwrap(),
        );
        close(
            batch[1],
            expected_improvement(1.0, 1.0, 0.0, 0.0, Objective::Maximize).unwrap(),
        );
    }
}
