// Copyright (c) 2020 Steven Atkinson
//
// Closed-form numerical core ported from this repository's Python sources.
// MIT License; the copyright notice in LICENSE is unchanged.

//! Closed-form numerical core of BEBO.
//!
//! This crate ports formulas that do not require PyTorch, Pyro, or gptorch:
//! expected improvement, the diagonal-Gaussian embedding KL, the ARD squared
//! exponential kernel, the conditional GP posterior at fixed hyperparameters,
//! and the Forrester and synthetic benchmark functions.
//!
//! What is not ported, and why, is recorded in `PORT.md`.

#![deny(unsafe_code)]

mod error;
mod expected_improvement;
mod gp;
mod kernel;
mod kl;
mod normal;
mod systems;

pub use error::NumericalError;
pub use expected_improvement::{expected_improvement, expected_improvement_slice, Objective};
pub use gp::{gp_posterior_diagonal, GpHyperparameters, GpPrediction};
pub use kernel::{rbf, scaled_squared_distance};
pub use kl::kl_diag_vs_standard_normal;
pub use normal::{standard_normal_cdf, standard_normal_pdf};
pub use systems::{forrester, forrester_fidelity, synthetic};
