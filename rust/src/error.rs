// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

use std::fmt;

/// Failure of a ported numerical routine.
#[derive(Debug, Clone, PartialEq)]
pub enum NumericalError {
    /// An input was NaN or infinite.
    NonFinite,
    /// A standard deviation was negative.
    NegativeStdDev,
    /// A standard deviation was not strictly positive where the formula requires it.
    NonPositiveStdDev,
    /// A kernel lengthscale was not strictly positive.
    NonPositiveScale,
    /// Kernel variance was negative.
    NegativeVariance,
    /// Observation-noise jitter was negative.
    NegativeJitter,
    /// Two arrays that must share a length did not.
    DimensionMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Covariance Cholesky failed, including the jitter retries.
    NotPositiveDefinite,
    /// Input dimension was zero.
    ZeroInputDimension,
}

impl fmt::Display for NumericalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => write!(f, "non-finite input"),
            Self::NegativeStdDev => write!(f, "standard deviation is negative"),
            Self::NonPositiveStdDev => write!(f, "standard deviation must be positive"),
            Self::NonPositiveScale => write!(f, "lengthscale must be positive"),
            Self::NegativeVariance => write!(f, "kernel variance is negative"),
            Self::NegativeJitter => write!(f, "observation jitter is negative"),
            Self::DimensionMismatch {
                name,
                expected,
                actual,
            } => write!(f, "{name} has length {actual}, expected {expected}"),
            Self::NotPositiveDefinite => {
                write!(f, "covariance is not positive definite")
            }
            Self::ZeroInputDimension => write!(f, "input dimension is zero"),
        }
    }
}

impl std::error::Error for NumericalError {}
