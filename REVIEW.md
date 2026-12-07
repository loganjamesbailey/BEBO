# Review

Review of `rust-port` for nebulaaudio/BEBO. Findings are defects in this branch, including the original Python research code. Each item names a file and line. Claims about what the code does are marked VERIFIED when they follow from reading that line in this workspace, and UNVERIFIED when they depend on a library that was not executed here.

No open critical findings. Two critical defects were fixed on this branch and are listed first so the line of the correction is recorded.

## Critical

1. Fixed. Mixture covariance divided by the test-point count. `experiments/experiment_utils.py:179`. VERIFIED. In `predict_function_begp`, full-covariance predictions (`diag=False`, more than one sample) divide the covariance of the sampled means by `m3.shape[0] - 1`. Before the fix the divisor was `m.shape[0] - 1`. `m` is the mean over samples, so its leading dimension is the number of test points. One test point raised `ZeroDivisionError`. Any other count scaled the covariance by `(S-1)/(N-1)` instead of leaving the unbiased sample covariance. The parallel formula in `src/bayesian_gp.py` already divides by the sample count. The Python experiments that hit this path were not re-run. UNVERIFIED at runtime.

2. Fixed. Regression metrics used variance as a standard deviation. `experiments/regression/main.py:234`. VERIFIED. `predict` returns a mean and a variance for GP (`gptorch` `predict_y`, read from current gptorch `master`), BGP (`src/bayesian_gp.py` `predict_y`), EGP (`predict_function_egp` → `predict_y`), and BEGP (`predict_function_begp`, second return is mixture variance). `get_performance` passes that second value to `scipy.stats.norm.logpdf(..., scale=stds)` at `experiments/regression/main.py:188`, and `show_results` draws `±2 * stds` at line 197. The call site now stores the square root. UNVERIFIED against the 2019 gptorch commit the environment file does not pin, and UNVERIFIED by executing the regression script (torch, pyro, and gptorch are not installed here).

## High

1. Minimization expected improvement flips the sign of `ξ`. `src/bayesian_optimization.py:47`. VERIFIED. For `mode="min"` the function returns `-EI_max(-μ, σ, -best, xi=-ξ)`. The cited Krasser implementation (fetched this session) and the maximization branch at line 50 use `ξ` without that extra negation. With `ξ = 0`, which is the default and the only value the BO loop passes (`src/bayesian_optimization.py:206`), the flip is a no-op and the returned value is the negation of ordinary EI, which is what `scipy.optimize.minimize` then minimizes. With `ξ ≠ 0` the exploration term points the wrong way. The Rust port (`rust/src/expected_improvement.rs:50`) implements minimization as maximization of the negated objective and keeps `ξ`. It returns a non-negative EI, so it is not a drop-in replacement for the value `scipy.optimize.minimize` consumes.

2. Dead second training schedule for EGP. `experiments/experiment_utils.py:105`. VERIFIED. `pre_train` handles both `BEGP` and `EGP` in the first branch (line 98). The following `elif model_type == "EGP"` never runs, so the 500-iteration L-BFGS schedule under it is unreachable. Whether that branch was meant to be `GP` is UNVERIFIED. As written, `GP` and `BGP` also fall out of `pre_train` with no update.

## Medium

1. Probability-of-best is indexed by the full dataset while the samples cover only `x_test`. `src/bayesian_optimization.py:298`. VERIFIED. `_get_p_best` loops `range(self.x_all.shape[0])` even when the caller passes the not-yet-chosen subset (`_get_next_point`). Argmin indices refer to rows of that subset. `_evaluate_dataset` passes the full `x_all`, so the stored history is aligned. The next-point selector uses `argmax` on the prefix and still lands on a remaining candidate when some probability is positive. The returned vector does not match the docstring ("for each input in `x_test`") once any point has been consumed.

2. Expected improvement does not guard `σ = 0`. `src/bayesian_optimization.py:50`. VERIFIED. `z = (mean - best - xi) / std` is unguarded. The Krasser routine cited in the docstring sets EI to 0 when `σ = 0` (fetched this session). A noise-free GP at a training input can report a zero predictive standard deviation and produce a non-finite acquisition. The Rust function returns 0 in that case.

3. Diagonal mixture variance uses each library's default Bessel correction. `experiments/experiment_utils.py:169`. VERIFIED that the numpy branch calls `.var(axis=0)` and the torch branch calls `.var(dim=0)`, with no `ddof` or `unbiased` argument. NumPy's default `ddof=0` is VERIFIED here (NumPy 1.26.4: `var` of `[1, 3]` is 1, the population value). Torch's default `unbiased=True` was not executed in this workspace. UNVERIFIED locally. At the default 32 BEGP samples the two estimators differ by the factor `32/31`.

4. `systems.Static` is constructed and not defined. `experiments/experiment_utils.py:57`. VERIFIED. `get_system("static", ...)` returns `systems.Static(task_0=task_0)`. `src/systems/__init__.py:18` imports `System`, `Forrester`, and `Synthetic` only. The optimization and regression CLIs do not offer `static` in their choices, so the documented `forrester` and `synthetic` commands do not hit this line. A direct call does.

5. Optimization helpers close over script globals, and the unused BGP append path names the wrong attributes. `experiments/optimization/main.py:123` and `experiments/optimization/main.py:138`. VERIFIED. `append_function_egp` reads `model` and `system`, which exist as module globals only after `__main__` assigns them. `append_function_bgp` concatenates `model.X` and `model.Y`, while `BayesianGP` stores `x` and `y` (`src/bayesian_gp.py`). `get_bo_functions` does not call `append_function_bgp`; BGP uses `model.append_data`. The wrong helper is dead. `train_function_gpr` at line 112 has the same unbound-`model` pattern and is also unused by `get_bo_functions`.

6. README run instructions point at directories that are not in the tree. `README.md:18` and `README.md:30`. VERIFIED. Both examples `cd` into `examples\regression` and `examples\optimization`. The scripts are `experiments/regression/run.bat` and `experiments/optimization/run.bat`.

## Low

1. `leave_one_in` reports the wrong action in its error. `src/util.py:29`. VERIFIED. The function keeps index `seed` in the training split. The message says "Tried to leave out entry".

2. Zero-shot `train_test_split` returns a list. `src/util.py:55`. VERIFIED. The `train_size == 0` branch returns `outputs`, a list. The one-shot branch and sklearn's splitter return tuples. Unpacking still works. A type check against `tuple` does not.

3. Conda file header names a different filename. `environment.yml:1`. VERIFIED. The comment says `# File: requirements.txt`.

4. Source header names a different module. `src/models.py:1`. VERIFIED. The comment says `# File: model.py`.

5. Static-data error string misspells the flag. `experiments/experiment_utils.py:218`. VERIFIED. The message tells the user to set `--data-pet-legacy`. The argument defined in the experiment parsers is `--data-per-legacy`.

6. Initialization test has no assertion. `tests/test_bayesian_optimization.py:60`. VERIFIED. `test_init` constructs a `StaticDataset` and returns. The following `test_get_p_best` does assert.

7. Rust minimization EI is not the quantity the Python optimizer minimizes. `rust/src/expected_improvement.rs:50`. VERIFIED. The function returns non-negative EI for both objectives. Wiring it into a minimizer without negating it would reverse the search. This is the documented correction of finding High 1, not a second copy of the Python sign bug.
