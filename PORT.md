# PORT

Partial Rust port of BEBO (Bayesian embeddings for Bayesian optimization), the code accompanying Atkinson et al., 2020. The Python research tree is still in this branch. The Rust crate is the closed-form numerical core that can be checked against published formulas without PyTorch, Pyro, or gptorch.

## Identity

- Origin repository: `https://origin.cursor.com/nebulaaudio/BEBO`. VERIFIED by `origin` repository metadata (`nebulaaudio/BEBO`, default branch `master`, visibility private).
- Group: AI/ML tooling. VERIFIED as the task classification for this port. UNVERIFIED as an Origin-side topic label; the repository metadata returned for this repo did not include a topic field.
- Third-party fork: yes. VERIFIED. GitHub read-only source is `https://github.com/loganjamesbailey/BEBO`, MIT, copyright (c) 2020 Steven Atkinson (`LICENSE`). This branch does not relicense and does not replace that copyright notice.
- Original language: Python. VERIFIED by the sources under `src/`, `experiments/`, and `tests/`.
- Branch: `rust-port`, created from `master`. VERIFIED by the local git history. `master` was not rewritten.
- GitHub: not pushed, deleted, archived, or rewritten. VERIFIED for this workspace: the only configured remote is the Origin URL. No GitHub remote was added and no push to GitHub was attempted.

## Rust status

Partial. VERIFIED by the crate layout: `Cargo.toml` builds library `bebo` from `rust/src/lib.rs`. The port covers formulas. It does not cover training, MCMC, or the experiment runners.

Ported, each checked by `cargo test` against the formula written in the test:

- Expected improvement for a Gaussian marginal. Maximization matches Jones, Schonlau, and Welch (1998) and the routine cited in `src/bayesian_optimization.py` (Krasser, 2018, fetched this session): `EI = (μ − f* − ξ) Φ(z) + σ φ(z)` for `σ > 0`, and `EI = 0` for `σ = 0`. VERIFIED against that page and against the Python expression for `mode="max"`. Minimization is the same formula on the negated objective, so the returned value is non-negative and larger means a better candidate. The Python helper returns the negation of that value and passes `xi=-xi` (`src/bayesian_optimization.py:47`); the Rust function does not copy that sign flip. See REVIEW.md.
- Diagonal-Gaussian KL against a standard normal, summed over latent coordinates. This is the embedding regularizer in `src/models.py` (`_kl_xg_gaussian`). Closed form `½ (μ² + σ² − 1 − ln σ²)`. VERIFIED by expanding the univariate KL and by the unit tests (including `KL = 0` for `N(0,1)` and `KL = 1/2` for `N(1,1)`).
- ARD squared-exponential kernel from `src/bayesian_gp.py` `_rbf`: `σ² exp(−Σ_d ((x_d − x′_d) / ℓ_d)²)`, with negative roundoff distances clamped to zero. VERIFIED against that function. This parameterization has no factor of `1/2` in the exponent.
- Conditional GP posterior at fixed hyperparameters, including `_jitchol`'s geometric diagonal retries. Mean and marginal variance follow `BayesianGP._posterior_model`. An empty training set returns the prior (`bias`, kernel variance, plus jitter when predicting observations). VERIFIED against a one-point scalar solution and a two-point explicit inverse of `K = k(X,X) + jitter I`.
- Forrester high-fidelity function `(6x − 2)² sin(12x − 4)` and the affine fidelity map `a f_h(x) + b (x − 0.5) + c`. VERIFIED against Forrester, Sóbester, and Keane (Proceedings of the Royal Society A, 2008) as quoted by public references fetched this session, and against `src/systems/forrester.py`. Task 0 in that file is `(a,b,c) = (1, 0, 0)`. Task 1 is the published low-fidelity triple `(0.5, 10, −5)`.
- Synthetic toy objective from `src/systems/synthetic.py`. VERIFIED against that algebraic expression. It is not a separately published benchmark.

## Not ported

The rest of the research code needs libraries this crate does not vendor, and several entry points are incomplete in the Python tree itself.

- Embedding GP classes (`EGP` / `BEGP` in `src/models.py`) and both embedders (`src/embedders.py`). They are PyTorch modules on top of gptorch (`environment.yml` installs `git+https://github.com/cics-nd/gptorch.git@master`). VERIFIED by reading those files. UNVERIFIED that a current gptorch checkout still matches the 2019 call pattern; the GPR constructor read from current gptorch `master` only forwards to `GPModel`, which is compatible with the keyword arguments in `src/models.py`.
- `BayesianGP.fit` (Pyro NUTS over kernel hyperparameters, `src/bayesian_gp.py`). The Rust posterior evaluates one hyperparameter setting. It does not sample the posterior or apply the law of total variance across samples. VERIFIED by reading `fit` and `_predict`.
- Bayesian optimization outer loop: multi-start L-BFGS-B (`WithFunction`) and Monte Carlo probability-of-best (`StaticDataset`). The acquisition value is ported. The restart optimizer and the sampler are not. VERIFIED by reading `src/bayesian_optimization.py`.
- Experiment drivers, plotting, and design-of-experiments (`experiments/`). VERIFIED by reading `experiments/optimization/main.py` and `experiments/regression/main.py`.
- NumPy legacy MT19937 fidelity library. `Forrester._cache_fidelity_params` draws 998 tasks after the two analytic rows. Reproducing that stream is a NumPy runtime dependency, not the benchmark formula. VERIFIED by reading `src/systems/forrester.py`.
- `systems.Static`. `experiments/experiment_utils.py:57` constructs it, and `src/systems/__init__.py` does not define or export it. VERIFIED by reading both files. There is no dataset in the tree to port.
- sklearn splits and scalers (`src/util.py`, `src/systems/base.py`). VERIFIED by reading those files.

## Tests

Command, from the repository root:

```
cargo test
```

Result on this branch after the numerical core and the two critical Python fixes: 32 passed, 0 failed, 0 ignored. VERIFIED by running that command in this workspace (rustc 1.83.0, libm 0.2.16). The Python experiment scripts were not executed. UNVERIFIED at runtime: they import torch, pyro, gptorch, and matplotlib, which are not installed here, and `systems.Static` is missing.

`cargo clippy --all-targets -- -D warnings` completed with no warnings. VERIFIED by running it in this workspace.

## Critical fixes on this branch

Both are in the original Python, which the Rust crate does not replace. Details and line numbers are in REVIEW.md.

- `experiments/experiment_utils.py`: full predictive covariance of a BEGP mixture divided by the number of test points instead of the number of posterior samples. A single test point divided by zero. The divisor is now the sample count (`m3.shape[0] - 1`), matching `src/bayesian_gp.py`.
- `experiments/regression/main.py`: regression MNLP and the ±2σ plots treated predictive variance as a standard deviation. The call site now takes the square root. GP, BGP, EGP, and BEGP return variance in the second slot. VERIFIED by reading `src/bayesian_gp.py` (`predict_y` returns the covariance), `experiments/experiment_utils.py` (`predict_function_begp` names the second tensor `v` and combines mixture variances), and current gptorch `GPModel.predict_y` (it calls `predict_mean_variance` / `predict_mean_covariance`). UNVERIFIED against the 2019 gptorch snapshot pinned only as `@master`.

## Mirror

Inbound GitHub mirror was attached when this port started. VERIFIED: Origin metadata reported `mirror.source = github`, `mirror.status = inbound`.

Detach was attempted before any push:

```
origin repo mirror detach -R nebulaaudio/BEBO --yes --json org,name,detached
```

It failed. VERIFIED by the command's non-zero exit. The error text was:

```
Error: Your Origin token is not scoped for nebulaaudio/BEBO. This is a limit on the token, not on your account's access to the repository.
```

No sync toward GitHub was performed. The push of `rust-port`, if it succeeds, goes only to the Origin remote already configured in this clone.

## License

MIT. Copyright (c) 2020 Steven Atkinson. VERIFIED by reading `LICENSE`. The notice was not edited. `Cargo.toml` sets `license = "MIT"` and `publish = false` so this crate is not published to crates.io from this metadata. That flag does not change the license.
