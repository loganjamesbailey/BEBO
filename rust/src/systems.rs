// Copyright (c) 2020 Steven Atkinson
// MIT License; see LICENSE.

//! Benchmark objectives from `src/systems`.
//!
//! The high-fidelity Forrester function and its affine low-fidelity sibling
//! are the one-dimensional multi-fidelity example of Forrester, Sóbester,
//! and Keane (Proceedings of the Royal Society A, 2008):
//!
//! ```text
//! f_h(x) = (6x − 2)² sin(12x − 4)
//! f(x; a, b, c) = a f_h(x) + b (x − 0.5) + c
//! ```
//!
//! On the unit interval the published low-fidelity coefficients are
//! `a = 0.5`, `b = 10`, `c = −5`. `Forrester._cache_fidelity_params` stores
//! exactly those coefficients for task 1, and `(1, 0, 0)` for task 0, which
//! is `f_h`. The remaining 998 tasks are draws from NumPy's legacy random
//! generator and are not reproduced here.
//!
//! `synthetic` is the algebraic toy objective in `src/systems/synthetic.py`.

/// High-fidelity Forrester function. The usual domain is the unit interval.
pub fn forrester(x: f64) -> f64 {
    let centered = 6.0 * x - 2.0;
    centered * centered * (12.0 * x - 4.0).sin()
}

/// Affine multi-fidelity wrapper `a f_h(x) + b (x − 0.5) + c`.
pub fn forrester_fidelity(x: f64, a: f64, b: f64, c: f64) -> f64 {
    a * forrester(x) + b * (x - 0.5) + c
}

/// Toy objective from `src/systems/synthetic.py`.
///
/// ```text
/// y = a + 4x − 4
/// f = 0.1 y⁴ − y² + (2 + b) sin(2y)
/// ```
pub fn synthetic(x: f64, a: f64, b: f64) -> f64 {
    let y = a + 4.0 * x - 4.0;
    0.1 * y.powi(4) - y * y + (2.0 + b) * (2.0 * y).sin()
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
    fn forrester_matches_the_published_expression_at_known_points() {
        // Independent evaluation of (6x−2)² sin(12x−4).
        close(forrester(0.0), 4.0 * (-4.0_f64).sin());
        close(forrester(0.5), (2.0_f64).sin());
        close(forrester(1.0), 16.0 * (8.0_f64).sin());
        close(forrester(0.0), 3.027_209_981_231_713);
        close(forrester(0.5), 0.9092974268256817);
        close(forrester(1.0), 15.829731945974109);
        // Reported global minimum on [0, 1] sits near x = 0.75725.
        close(forrester(0.757248757841856), -6.0207400557670825);
    }

    #[test]
    fn task_zero_is_the_high_fidelity_function() {
        let x = 0.3;
        close(forrester_fidelity(x, 1.0, 0.0, 0.0), forrester(x));
    }

    #[test]
    fn published_low_fidelity_coefficients() {
        // Forrester et al. (2008): A = 0.5, B = 10, C = −5.
        // Also the second row of `Forrester._fidelity_matrix`.
        let x = 0.25;
        let low = forrester_fidelity(x, 0.5, 10.0, -5.0);
        let by_formula = 0.5 * forrester(x) + 10.0 * (x - 0.5) - 5.0;
        close(low, by_formula);
        close(low, -7.605_183_873_100_987);
    }

    #[test]
    fn synthetic_matches_its_algebraic_definition() {
        let x = 0.0_f64;
        let a = 1.0_f64;
        let b = 0.0_f64;
        let y = a + 4.0 * x - 4.0;
        let by_formula = 0.1 * y.powi(4) - y * y + (2.0 + b) * (2.0 * y).sin();
        close(synthetic(x, a, b), by_formula);
        close(synthetic(x, a, b), -0.34116900360214863);

        let x = 0.5_f64;
        let a = 0.3_f64;
        let b = 0.7_f64;
        let y = a + 4.0 * x - 4.0;
        let by_formula = 0.1 * y.powi(4) - y * y + (2.0 + b) * (2.0 * y).sin();
        close(synthetic(x, a, b), by_formula);
        close(synthetic(x, a, b), -1.3648290245275545);
    }
}
