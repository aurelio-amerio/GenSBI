# Changelog

All notable changes to GenSBI are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) with a pre-1.0 caveat: minor
releases may contain breaking changes, and they are listed under
**Breaking** when they do.

The changelog starts at 0.5.0. Breaking changes from earlier releases that
still bite code written against the first tutorials are collected in
[Migration notes](#migration-notes).

## [Unreleased]

### Added

- Resumable training ([#61]): a training can be split across several jobs.
  - `checkpoint_training` (config key and `train` argument, off by default):
    save everything needed to continue the training under
    `<checkpoint_dir>/training/<experiment_id>/`, and continue from the newest
    checkpoint there. A new `experiment_id` starts a new training.
  - `train(extend_from=...)`: train an existing `experiment_id` further under a
    new one, which gets its own checkpoints and final model. It is not a config
    key: `parse_training_config` raises a `ValueError` if a file has it.
  - `checkpoint_every` (config key): interval of the intermediate checkpoints,
    in weight updates. `save_every` is its old name and still works.
  - `train(stop_at=...)`: stop after this many weight updates in total.
  - `pipeline.train_state`: the state of the last training (step, finished,
    loss history; with `checkpoint_training` also the optimizers).
  - `gensbi.recipes.latest_training_step`: step of the newest training
    checkpoint of an `experiment_id` in a `checkpoint_dir`.
  - For subclasses with their own `train`: `_init_train_state`,
    `_load_train_state`, `_save_train_state` and the module
    `gensbi.recipes.training_checkpoint` (`TrainState` and related names).
- Global conditioning vector ([#66]): `cond_vec`, of shape
  `(batch, vec_in_dim)`, in `Flux1`, `Flux1Joint` and `ConditionalWrapper`. It
  is added to the time embedding, so it is the same for every token. Setting
  `vec_in_dim` alone, also in a YAML config, builds the layer for it in `Flux1`
  and `Flux1Joint`. The experimental `FieldDiT`, glue embedders and
  `FieldConditionalWrapper` take the argument too.
- `sample_batched` takes one `cond_vec` per condition in `model_extras`
  ([#66]): with shape `(n_conditions, vec_in_dim)`, condition `i` is sampled
  with row `i`. Other extras are still passed unchanged to every condition.

### Breaking

- Step counts are weight updates. This changes runs with `multistep > 1` only.
  - `nsteps` and `val_every` in a dict `training_config`, and
    `train(nsteps=...)`, used to count mini-batches. The same numbers now give
    `multistep` times more mini-batches, and `multistep` times more
    mini-batches between validations.
  - `save_every`, in dict and YAML configs, used to count mini-batches.
    Intermediate (`wip`) checkpoints are now `multistep` times further apart,
    and their labels, which `restore_intermediate(step=...)` takes, are
    weight-update indices.
  - YAML configs keep the same run length and validation frequency.
    `parse_training_config` (also the VAE one) no longer multiplies `nsteps`
    and `val_every` by `multistep`, so `training_config` holds the values as
    written.
- `Flux1` and `Flux1Joint` with `vec_in_dim` set and `guidance_embed=False`
  now build the vector layer and require `cond_vec` ([#66]). This changes the
  parameter tree, so old weights of such a model do not load.
- A `cond_vec` / `guidance` given to a model without the layer is now an error
  ([#66]); `guidance` used to be ignored. So is a vector whose batch is neither
  1 nor that of `obs`. This holds in the experimental models too.
- `cond_vec` sits before `guidance` in the signatures ([#66]): the 7th
  positional argument of `ConditionalWrapper` is now `cond_vec`, and a
  positional `encoder_key` of the experimental glue embedders moves by one.

### Changed

- TARP (`run_tarp`): the box used for rescaling and for the default reference
  points now covers all truths and, in each parameter, the 0.1% to 99.9%
  quantile range of the finite posterior samples. sbi uses their plain minimum
  and maximum, which a single far sample can stretch until miscalibration in
  that parameter is hidden. Numbers change where the samples reach beyond the
  truths, and hardly at all otherwise.
- TARP: a parameter whose truth is constant over the test set is left out of
  the distance, with a `UserWarning`. `run_tarp` raises a `ValueError` if every
  parameter is constant, which includes a test set of a single case.
- TARP: `run_tarp` warns when the truths of a parameter span less than the
  typical posterior width. The result is not changed.
- `get_tarp_references` takes an optional `posterior_samples`; if given, the
  references are drawn from the box that `run_tarp` uses.
- Early stopping puts the best weights back into the model that was passed to
  the pipeline, instead of building a new model object. While it is on, it
  keeps one extra copy of the model and EMA weights in memory.
- `save_safetensors` and `export_safetensors` create the parent folder of the
  file if it is missing.
- The intermediate weights of `checkpoint_every` / `save_every` are written to
  `wip/<experiment_id>/` and `wip_ema/<experiment_id>/` instead of `wip/` and
  `wip_ema/`. A new training clears only those of its own `experiment_id`. It
  raises a `ValueError` if that folder is an old checkpoint whose step equals
  the `experiment_id`.
- `restore_intermediate` reads the checkpoints of the current `experiment_id`:
  the training checkpoints first, and `wip` only if there are none. Weights that
  earlier versions wrote directly into `wip/` are read if there is neither.
- `save_model` can save the `experiment_id`s in any order; one below the highest
  was silently not saved. If the `experiment_id` exists, in `checkpoint_dir` or
  in `ema/`, it keeps the old checkpoint and gives a `UserWarning` instead of
  printing that the model was saved. `train()` gives the warning also before the
  training. The experimental VAE pipelines have their own `save_model`, which is
  unchanged and still skips an id below the highest.
- `train()` raises a `ValueError` if `checkpoint_training` is off and the
  `experiment_id` has training checkpoints.

### Deprecated

- The `guidance` argument, now an alias of `cond_vec`, and `guidance_embed` of
  `Flux1Params` and `Flux1JointParams` ([#66]). Both are removed in the release
  after next.

### Fixed

- The learning rate schedule was stretched by `multistep` ([#59]): warm-up
  ended `multistep` times too late, and with the default `decay_transition`
  the cosine decay was never reached.
- With `multistep > 1` the EMA was updated on the first mini-batch of each
  group, so it lagged by one weight update and never saw the last one.
- Early stopping restored the latest weights instead of those with the best
  validation loss.
- Early stopping had no effect if its condition was met at the last validation
  of a run: the last weights were kept.
- Building a pipeline no longer creates `checkpoint_dir` ([#58]). It is created
  when something is first saved, or when training starts if `checkpoint_every`
  (or `save_every`) or `checkpoint_training` is set.
- A relative `checkpoint_dir`, such as `./checkpoints`, failed when the weights
  were saved, which without intermediate checkpoints was after the whole
  training. It now works for saving and restoring. The experimental VAE pipelines
  still need an absolute path.
- `restore_intermediate` failed if a job was killed between the saves of the
  model and of the EMA model. It now uses the newest step that has both.
- With a URL as `checkpoint_dir`, such as `gs://bucket/run`, a new training
  clears the intermediate checkpoints of an earlier attempt, and saving no
  longer leaves an empty local folder named after the URL. This is not tested
  against a real bucket. `checkpoint_training` needs a folder on a file system.
- TARP could be decided by a parameter that never varies in the test set
  ([#60]).

[#58]: https://github.com/aurelio-amerio/GenSBI/issues/58
[#59]: https://github.com/aurelio-amerio/GenSBI/issues/59
[#60]: https://github.com/aurelio-amerio/GenSBI/issues/60
[#61]: https://github.com/aurelio-amerio/GenSBI/issues/61
[#66]: https://github.com/aurelio-amerio/GenSBI/issues/66

## [0.5.4] - 2026-11-24

### Added

- Pipelines can be built without data loaders (`train_dataset=None`,
  `val_dataset=None`) for inference only: build the pipeline, call
  `import_safetensors` (or `restore_model`), then `sample`. `train()` raises
  a `ValueError` on such a pipeline.
- `load_safetensors` takes `wrt`, the filter the file was saved with, so a
  file saved with e.g. `wrt=nnx.Param` loads with `strict=True`.
  `export_safetensors` and `import_safetensors` take `wrt` too.

### Changed

- `save_safetensors` and `load_safetensors` never write or read RNG state
  (`RngKey` / `RngCount`), whatever `wrt` is. Files written by earlier
  versions are unaffected: a model with RNG state could not be saved.

### Fixed

- `save_safetensors` / `export_safetensors` raised `TypeError: JAX array with
  PRNGKey dtype cannot be converted to a NumPy array` for any model holding
  RNG state, i.e. any model with dropout or drop-path built with `rngs=`.
- `import_safetensors` left the pipeline unable to sample unless it had been
  trained or restored before: the models were not wrapped
  (`AttributeError: 'NoneType' object has no attribute 'get_vector_field'`)
  and stayed in training mode, so dropout was active and sampling raised
  `TraceContextError`. It now ends like `restore_model`: both models in eval
  mode, re-placed on the mesh, and wrapped.

### Docs

- `docs/basics/inference.md`: "Sampling from a Weights File" section.

## [0.5.3] - 2026-11-24

### Added

- `plot_marginal_coverage` takes `parameter_labels` for the panel titles, as
  `sbc_rank_plot` does. The default stays "Dim 1", "Dim 2", ...
- `plot_marginal_coverage` takes `num_posterior_samples`. If given, the curve
  is dashed above the confidence level that this many samples can resolve (a
  tail mass of `1 / (N + 1)`, z = 3.3 for 1000 samples), where it is an
  extrapolation.
- `TARPResult` carries `coverage_values`, the TARP coverage value of every
  (theta, posterior) pair, and `num_posterior_samples`.

### Changed

- `check_tarp`'s second return value is now the p-value of a KS test of the
  per-pair coverage values against Uniform(0, 1). It used to compare the
  points of the binned ECP curve with the alpha grid, as `sbi` does, which
  cannot detect miscalibration: it returned p > 0.6 for posteriors 30% too
  narrow or 50% too wide. **Low p-values are now meaningful**, and a
  calibrated posterior no longer returns p close to 1 every time. `check_tarp`
  takes a `seed` for the jitter that makes the discrete values continuous.
- The confidence (z-score) panel of `plot_tarp` is computed from the per-pair
  coverage values instead of the binned ECP curve. With the default 30 bins
  the old panel had no grid point between z = 2.1 and an endpoint clipped at
  z = 4.9, so everything above 2 sigma, including the 3 sigma label, was an
  interpolation that understated miscalibration. **The panel changes above
  z = 2.** The values are jittered to remove their discreteness (`seed`
  argument), the band is the 95% Jeffreys interval also with
  `bootstrap=True`, and the curve is dashed above the level the posterior
  samples can resolve. The credibility panel is unchanged.

- `gensbi.diagnostics.marginal_coverage.compute_marginal_coverage` uses a new
  estimator for both `method="histogram"` and `method="KDE"`. The old ones
  reported calibrated posteriors as overconfident (about 7 points low at the
  68% level for a Gaussian marginal with 1000 samples and the histogram
  method, far more for flat or bounded marginals), so **coverage values and
  plots change**. The true value is now pooled with the posterior samples
  before the density is estimated, and the credibility is the rank of its
  density among the samples', with ties split at random. This is exactly
  uniform for a calibrated posterior. Consequences:
  - results depend on a new `seed` argument (default `0`);
  - credibilities are strictly inside `(0, 1)`: a true value far outside the
    samples no longer returns exactly `1.0`;
  - non-finite samples or true values give `NaN` with one summary warning
    (the histogram method used to raise), and `estimate_hat_z` /
    `plot_marginal_coverage` exclude `NaN` values instead of counting them as
    misses;
  - a single progress bar replaces the per-dimension prints, and
    `show_progress_bar=False` silences it;
  - mismatched input shapes raise `ValueError`.
- Diagnostics synced with fixes made upstream in `sbi`. These change numbers:
  - `check_tarp` returns the area-to-curve as an area. It was a plain sum
    over the grid, so it grew with `num_bins`; values are now smaller by a
    factor of `num_bins`.
  - `LC2ST.p_value` counts the observed statistic among the null ones,
    `(1 + #{T_null >= T_obs}) / (1 + num_trials_null)`, so it is never 0.
  - `LC2ST` builds its null samples by swapping the two labels within each
    pair that shares an observation, instead of shuffling all rows, and the
    null trials now depend on `seed`.
  - `check_sbc`: the KS test jitters the integer ranks and the C2ST compares
    them with uniform integers. Both used a continuous uniform before, which
    is wrong for discrete ranks and rejected calibrated posteriors when the
    number of posterior samples was small.
  - `sbc_rank_plot` bins the ranks over `[0, num_posterior_samples]` and
    labels the CDF axis in rank units. It used the range of the observed
    ranks, which hid ranks that never reach the extremes.
  - `run_sbc` validates its inputs again: it raises if `thetas` and `xs`
    differ in length (the missing rows used to get rank 0) and warns below
    100 SBC or posterior samples.
- The minimum `grain` version is now 0.2.19, which fixes upstream the
  `UnparsedFlagAccessError` crash in `mp_prefetch` on jax >= 0.11. The
  workaround GenSBI applied on import (`gensbi._compat`) is removed, and
  `import gensbi` no longer imports `grain`.

### Fixed

- `LC2ST(z_score=True)` normalised the null-hypothesis training data twice
  and re-normalised the observation on every null trial, so the null
  statistics were evaluated at a wrong observation and the test could not
  reject. Data is now normalised exactly once. Constant features no longer
  produce `NaN`.
- `run_tarp(num_bins=None)` raised `TypeError`; it now uses
  `num_tarp_samples // 10` bins as documented.
- `sbc_rank_plot` raised `AttributeError` on JAX arrays.
- `c2st` raised `UnboundLocalError` for a classifier class or instance and
  `TypeError` when `classifier_kwargs` contained `random_state`; an unknown
  classifier name now raises `ValueError`.
- `lc2st.EnsembleClassifier` works with estimators that have no
  `random_state`.

### Docs

- `docs/basics/validation.md`: TARP snippet fixed (`run_tarp` returns a
  `TARPResult`), marginal coverage section added.

## [0.5.2] - 2026-10-27

### Changed

- The sampler and log-probability builders of `FlowMatchingMethod`,
  `DiffusionEDMMethod` and `ScoreMatchingMethod` no longer accept arbitrary
  keyword arguments. An argument that the method does not support (for
  example `time_grid=` on a diffusion pipeline, or a model keyword such as
  `encoder_key=` passed bare to `sample`/`sample_batched`) now raises
  `TypeError` instead of being silently ignored. This is a bug fix, but it
  can break code that passed such arguments: they never had an effect, so
  remove them, or pass model keyword arguments through
  `model_extras={...}`.

### Fixed

- `AbstractPipeline.sample_batched` forwards the caller's `model_extras` to
  the model for every condition. Previously they were validated and then
  dropped, so models that need an extra at inference (e.g. a VAE-embedded
  condition needing an `encoder_key`) fell back to their defaults.
- `JointPipeline.sample` no longer warns "x_o has batch dimension N > 1" for a
  single 1-D observation of shape `(dim_cond,)`.

### Docs

- `CHANGELOG.md` added.
- Batched-sampling snippets in `docs/basics/inference.md` and
  `docs/basics/validation.md` fixed (`x_o`/`nsamples` argument names, output
  shape).
- Example notebooks refreshed: small bugs and typos fixed, and the
  gravitational-wave and lensing examples pass the VAE encoder key via
  `model_extras`.

## [0.5.1] - 2026-10-25

### Added

- Multi-device training and sampling via `gensbi.sharding` (#54).

## [0.5.0] - 2026-10-22

### Breaking

- JAX floor raised to 0.11.1 (JAX 0.12 supported); dependency floors
  refreshed (#52).

### Added

- Chunked sampling: `chunk_size` on `sample` and `sample_batched` for every
  pipeline bounds the number of samples per device call.
- Periodic intermediate checkpoints via `training.save_every`.
- Mixed precision: fp32 master weights with a per-model bf16 compute knob
  (Flux1, Flux1Joint, Simformer, MAF, TarFlow, PixelDiT, FieldDiT,
  autoencoders).
- HEALPix RoPE ids: `init_ids_healpix` and the `HealpixRope` `IdStrategy`;
  `ConditionalPipeline` accepts `IdStrategy` objects.
- `gensbi.models.healswin` mirror of `heal-swin-nnx`.

### Fixed

- `training.save_every` exposed in `parse_training_config`.
- Stale work-in-progress checkpoint clearing and restore path.

## Migration notes

Code written against the early tutorials (≤ 0.3) fails on 0.5 in three
places. None of these has a compatibility alias; update the call sites.

| Was | Now | Since |
|---|---|---|
| `UnconditionalFlowPipeline(...)` | `UnconditionalPipeline(..., method=FlowMatchingMethod())` | 0.2.1 (#43) |
| `ecp, alpha = run_tarp(...)` | `result = run_tarp(...)`; `plot_tarp(result)`; fields `result.ecp`, `result.alpha`, … (`TARPResult`) | 0.1.0 |
| `pipeline.sample(key, x_o=xs, nsamples=len(xs))` for a batch of conditions | `pipeline.sample_batched(key, xs, nsamples=1)[0]`; `sample` conditions on a single observation and raises on a batch | 0.4.0 (#51) |

The last replacement is a per-condition Python loop; a vectorized path for
many conditions × few samples is an open design item
(`docs/superpowers/specs/2026-10-26-sample-batched-vectorized-handout.md`).
