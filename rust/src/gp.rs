// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

//! Conditional GP posterior at fixed kernel hyperparameters.
//!
//! This is the predictive step of `BayesianGP._posterior_model` in
//! `src/bayesian_gp.py`, without the Pyro NUTS loop that samples those
//! hyperparameters. Training covariance is the ARD squared exponential
//! plus observation jitter on the diagonal. With a constant mean `bias`:
//!
//! ```text
//! K = k(X, X) + jitter · I
//! L = chol(K)                         (jitter retries, as in `_jitchol`)
//! mean(x*) = k(x*, X) K⁻¹ (y − bias) + bias
//! var_f(x*) = k(x*, x*) − k(x*, X) K⁻¹ k(X, x*)
//! var_y(x*) = var_f(x*) + jitter
//! ```
//!
//! Negative variances from cancellation are clamped to zero after the
//! optional observation-noise term, matching the Python guard.

use crate::error::NumericalError;
use crate::kernel::rbf;

/// Diagonal predictive distribution at a set of test locations.
#[derive(Debug, Clone, PartialEq)]
pub struct GpPrediction {
    pub mean: Vec<f64>,
    pub variance: Vec<f64>,
}

/// Fixed hyperparameters of the squared-exponential GP.
///
/// `scales` are per-coordinate lengthscales ℓ. `variance` is the kernel
/// amplitude σ². `jitter` is the Gaussian observation noise. `bias` is the
/// constant mean.
#[derive(Debug, Clone, Copy)]
pub struct GpHyperparameters<'a> {
    pub scales: &'a [f64],
    pub variance: f64,
    pub jitter: f64,
    pub bias: f64,
}

/// Predictive mean and marginal variance of an RBF GP.
///
/// `train_x` and `test_x` are row-major, with `input_dim` columns.
/// `train_y` has one scalar output per training row.
///
/// `include_observation_noise` selects `predict_y` (true) or `predict_f`
/// (false) from `BayesianGP`: observation jitter is added to the variance
/// only when predicting observations.
pub fn gp_posterior_diagonal(
    train_x: &[f64],
    train_y: &[f64],
    test_x: &[f64],
    input_dim: usize,
    hyper: GpHyperparameters<'_>,
    include_observation_noise: bool,
) -> Result<GpPrediction, NumericalError> {
    let GpHyperparameters {
        scales,
        variance,
        jitter,
        bias,
    } = hyper;
    if input_dim == 0 {
        return Err(NumericalError::ZeroInputDimension);
    }
    if scales.len() != input_dim {
        return Err(NumericalError::DimensionMismatch {
            name: "scales",
            expected: input_dim,
            actual: scales.len(),
        });
    }
    if !variance.is_finite() {
        return Err(NumericalError::NonFinite);
    }
    if variance < 0.0 {
        return Err(NumericalError::NegativeVariance);
    }
    if !jitter.is_finite() || !bias.is_finite() {
        return Err(NumericalError::NonFinite);
    }
    if jitter < 0.0 {
        return Err(NumericalError::NegativeJitter);
    }
    if train_x.len() % input_dim != 0 {
        return Err(NumericalError::DimensionMismatch {
            name: "train_x",
            expected: input_dim,
            actual: train_x.len(),
        });
    }
    if test_x.len() % input_dim != 0 {
        return Err(NumericalError::DimensionMismatch {
            name: "test_x",
            expected: input_dim,
            actual: test_x.len(),
        });
    }
    let n_train = train_x.len() / input_dim;
    let n_test = test_x.len() / input_dim;
    if train_y.len() != n_train {
        return Err(NumericalError::DimensionMismatch {
            name: "train_y",
            expected: n_train,
            actual: train_y.len(),
        });
    }
    if !train_y.iter().all(|y| y.is_finite()) {
        return Err(NumericalError::NonFinite);
    }

    if n_train == 0 {
        let prior_var = if include_observation_noise {
            variance + jitter
        } else {
            variance
        };
        return Ok(GpPrediction {
            mean: vec![bias; n_test],
            variance: vec![prior_var; n_test],
        });
    }

    let mut covariance = vec![0.0; n_train * n_train];
    for i in 0..n_train {
        let row_i = &train_x[i * input_dim..(i + 1) * input_dim];
        for j in 0..=i {
            let row_j = &train_x[j * input_dim..(j + 1) * input_dim];
            let mut value = rbf(row_i, row_j, scales, variance)?;
            if i == j {
                value += jitter;
            }
            covariance[i * n_train + j] = value;
            covariance[j * n_train + i] = value;
        }
    }
    let factor = cholesky_with_jitter(&covariance, n_train)?;

    let centered: Vec<f64> = train_y.iter().map(|y| y - bias).collect();
    let beta = solve_lower(&factor, &centered, n_train);
    let alpha = solve_transpose(&factor, &beta, n_train);

    let mut mean = Vec::with_capacity(n_test);
    let mut pred_variance = Vec::with_capacity(n_test);
    for t in 0..n_test {
        let row_t = &test_x[t * input_dim..(t + 1) * input_dim];
        let mut cross = vec![0.0; n_train];
        for i in 0..n_train {
            let row_i = &train_x[i * input_dim..(i + 1) * input_dim];
            cross[i] = rbf(row_i, row_t, scales, variance)?;
        }
        let mut pred_mean = bias;
        for i in 0..n_train {
            pred_mean += cross[i] * alpha[i];
        }
        let solved = solve_lower(&factor, &cross, n_train);
        let explained = solved.iter().map(|v| v * v).sum::<f64>();
        // k(x*, x*) = variance for this kernel. See `_rbf_diag`.
        let mut pred_var = variance - explained;
        if include_observation_noise {
            pred_var += jitter;
        }
        if pred_var < 0.0 {
            pred_var = 0.0;
        }
        mean.push(pred_mean);
        pred_variance.push(pred_var);
    }

    Ok(GpPrediction {
        mean,
        variance: pred_variance,
    })
}

/// Lower-triangular Cholesky. On failure, add the same geometric jitter
/// schedule as `_jitchol` in `src/bayesian_gp.py`.
fn cholesky_with_jitter(covariance: &[f64], n: usize) -> Result<Vec<f64>, NumericalError> {
    if let Ok(factor) = cholesky_lower(covariance, n) {
        return Ok(factor);
    }
    let diag_mean = (0..n).map(|i| covariance[i * n + i]).sum::<f64>() / n as f64;
    for step in 0..10 {
        let extra = diag_mean * 2.0_f64.powi(-9 + step);
        let mut nudged = covariance.to_vec();
        for i in 0..n {
            nudged[i * n + i] += extra;
        }
        if let Ok(factor) = cholesky_lower(&nudged, n) {
            return Ok(factor);
        }
    }
    Err(NumericalError::NotPositiveDefinite)
}

fn cholesky_lower(covariance: &[f64], n: usize) -> Result<Vec<f64>, NumericalError> {
    let mut factor = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = covariance[i * n + j];
            for k in 0..j {
                sum -= factor[i * n + k] * factor[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(NumericalError::NotPositiveDefinite);
                }
                factor[i * n + j] = sum.sqrt();
            } else {
                factor[i * n + j] = sum / factor[j * n + j];
            }
        }
    }
    Ok(factor)
}

fn solve_lower(factor: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    let mut solution = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= factor[i * n + k] * solution[k];
        }
        solution[i] = sum / factor[i * n + i];
    }
    solution
}

fn solve_transpose(factor: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    let mut solution = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for k in (i + 1)..n {
            sum -= factor[k * n + i] * solution[k];
        }
        solution[i] = sum / factor[i * n + i];
    }
    solution
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hyper(
        scales: &[f64],
        variance: f64,
        jitter: f64,
        bias: f64,
    ) -> GpHyperparameters<'_> {
        GpHyperparameters {
            scales,
            variance,
            jitter,
            bias,
        }
    }

    fn close(actual: f64, expected: f64) {
        let scale = 1.0_f64.max(expected.abs());
        assert!(
            (actual - expected).abs() <= 1e-9 * scale,
            "actual {actual} expected {expected}"
        );
    }

    #[test]
    fn empty_training_set_is_the_prior() {
        let pred = gp_posterior_diagonal(
            &[],
            &[],
            &[0.2, 0.7],
            1,
            hyper(&[1.0], 1.5, 0.25, -0.4),
            true,
        )
        .unwrap();
        assert_eq!(pred.mean, vec![-0.4, -0.4]);
        close(pred.variance[0], 1.75);
        close(pred.variance[1], 1.75);

        let latent =
            gp_posterior_diagonal(&[], &[], &[0.2], 1, hyper(&[1.0], 1.5, 0.25, -0.4), false)
                .unwrap();
        close(latent.variance[0], 1.5);
    }

    #[test]
    fn one_point_posterior_matches_scalar_formula() {
        // K = variance + jitter = 1.1, y = 1, bias = 0.
        // At the training input, k* = 1.
        // mean = k* y / K, var_f = variance − k*² / K.
        let pred = gp_posterior_diagonal(
            &[0.0],
            &[1.0],
            &[0.0, 1.0],
            1,
            hyper(&[1.0], 1.0, 0.1, 0.0),
            false,
        )
        .unwrap();
        close(pred.mean[0], 1.0 / 1.1);
        close(pred.variance[0], 1.0 - 1.0 / 1.1);
        let cross = (-1.0_f64).exp();
        close(pred.mean[1], cross / 1.1);
        close(pred.variance[1], 1.0 - cross * cross / 1.1);

        let noisy = gp_posterior_diagonal(
            &[0.0],
            &[1.0],
            &[0.0],
            1,
            hyper(&[1.0], 1.0, 0.1, 0.0),
            true,
        )
        .unwrap();
        close(noisy.variance[0], 0.1 / 1.1 + 0.1);
    }

    #[test]
    fn two_point_posterior_matches_explicit_inverse() {
        // Rasmussen & Williams (2006), Eq. 2.25–2.26, constant mean.
        // X = {0, 1}, y = {0, 1}, ℓ = 1, σ² = 1, jitter = 0.2, bias = 0.5.
        // Test x* = 0.5. Symmetry makes the mean equal the bias.
        let variance = 1.0;
        let jitter = 0.2;
        let bias = 0.5;
        let kernel_off = (-1.0_f64).exp();
        let a = variance + jitter;
        let det = a * a - kernel_off * kernel_off;
        let y0 = 0.0 - bias;
        let y1 = 1.0 - bias;
        let alpha0 = (a * y0 - kernel_off * y1) / det;
        let alpha1 = (-kernel_off * y0 + a * y1) / det;
        let cross = (-0.25_f64).exp();
        let mean = cross * alpha0 + cross * alpha1 + bias;
        let w0 = (a * cross - kernel_off * cross) / det;
        let w1 = (-kernel_off * cross + a * cross) / det;
        let var_f = variance - (cross * w0 + cross * w1);

        let pred = gp_posterior_diagonal(
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[0.5],
            1,
            hyper(&[1.0], variance, jitter, bias),
            false,
        )
        .unwrap();
        close(pred.mean[0], mean);
        close(pred.mean[0], 0.5);
        close(pred.variance[0], var_f);
        close(pred.variance[0], 0.2263044673135537);

        let noisy = gp_posterior_diagonal(
            &[0.0, 1.0],
            &[0.0, 1.0],
            &[0.5],
            1,
            hyper(&[1.0], variance, jitter, bias),
            true,
        )
        .unwrap();
        close(noisy.variance[0], var_f + jitter);
    }

    #[test]
    fn duplicate_inputs_recover_via_jitchol() {
        // Two copies of the same input make K singular when jitter is 0.
        // `_jitchol` adds a geometric diagonal nudge and still returns a prediction.
        let pred = gp_posterior_diagonal(
            &[0.25, 0.25],
            &[0.0, 1.0],
            &[0.25],
            1,
            hyper(&[1.0], 1.0, 0.0, 0.0),
            false,
        )
        .unwrap();
        assert!(pred.mean[0].is_finite());
        assert!(pred.variance[0].is_finite());
        assert!(pred.variance[0] >= 0.0);
    }

    #[test]
    fn rejects_bad_shapes_and_negative_jitter() {
        assert!(matches!(
            gp_posterior_diagonal(
                &[0.0, 1.0],
                &[0.0],
                &[],
                1,
                hyper(&[1.0], 1.0, 0.1, 0.0),
                false,
            ),
            Err(NumericalError::DimensionMismatch { .. })
        ));
        assert_eq!(
            gp_posterior_diagonal(
                &[0.0],
                &[0.0],
                &[0.0],
                1,
                hyper(&[1.0], 1.0, -0.1, 0.0),
                false,
            ),
            Err(NumericalError::NegativeJitter)
        );
    }
}
