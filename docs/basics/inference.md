# Inference Guide

Once your model is trained, the primary goal of Simulation-Based Inference is to generate samples from the posterior distribution $p(\theta | x)$ given a specific observation $x$.

## Basic Sampling

The `AbstractPipeline` provides a unified `sample` method for all generative methods — Flow Matching, EDM Diffusion, and Score Matching.

```python
import jax

# 1. Prepare your observation
# Ensure it has the shape (1, dim_cond, ch_cond)
x_observed = ... 

# 2. Generate samples
key = jax.random.PRNGKey(42)

samples = pipeline.sample(
    key=key, 
    x_o=x_observed, 
    nsamples=10_000
)

# samples shape: (10_000, dim_obs, ch_obs)
```

## Understanding Flow Matching Inference

If you are using a Flow Matching model (e.g., `Flux1FlowPipeline`), the sampling process involves solving an Ordinary Differential Equation (ODE).

1.  **Prior Sampling**: The process starts by sampling noise from a standard Normal distribution $\theta_0 \sim N(0, I)$.
2.  **ODE Integration**: The model predicts a velocity field $v_t(\theta | x)$. An ODE solver integrates this field from time $t=0$ to $t=1$ to transform the noise into samples from the posterior.

### Controlling Precision vs. Speed

The numerical integration requires discretizing the time interval $[0, 1]$. You can often control the number of steps to balance inference speed and sample quality.

```{tip}
By default, the pipeline uses a robust solver configuration (e.g., `step_size=0.01` or an adaptive solver). Reducing the number of steps by increasing the `step_size` will speed up inference but may reduce the accuracy of the posterior density.
```

## Understanding Diffusion Inference

GenSBI provides two diffusion implementations. Both use the same `pipeline.sample()` interface, but the underlying process differs.

### EDM Diffusion (Recommended)

If you are using an EDM model (e.g., `Flux1DiffusionPipeline`), the model has learned a **denoiser** $D_\theta(x; \sigma)$ that predicts the clean signal from noisy input. Sampling iterates through a decreasing noise schedule in $\sigma$-space, applying the denoiser at each step.

### Score Matching (Classical)

If you are using a Score Matching model (e.g., `Flux1SMPipeline`), the model has learned the **score function** $\nabla \log p_t(x)$. Sampling solves the reverse SDE from $t{=}T$ to $t{=}\varepsilon$ for stochastic samples (default `SMSDESolver`), or the probability flow ODE for deterministic samples (`SMODESolver`).

```{tip}
You can override the solver at sample time without retraining. For details on available solvers and how to pass custom ones, see [Samplers and Solvers](/advanced/samplers).
```

## Efficient Sampling

### JIT Compilation

The `sample` method internally calls `get_sampler` to obtain a JIT-compiled sampling function, and then executes it to generate the specified number of samples. If you intend to sample multiple times separately given the same condition observation, it is recommended to call `get_sampler` directly and reuse the returned function.

```python
sampler_fn = pipeline.get_sampler(x_observed)
samples1 = sampler_fn(jax.random.PRNGKey(1), nsamples=5000)
samples2 = sampler_fn(jax.random.PRNGKey(2), nsamples=5000)
```

### Dynamic Model Extras

Samplers accept `model_extras` at **call time**, which means the sampler can be compiled once and reused for different conditions without recompilation. The pipeline methods (`sample`, `sample_batched`) handle this automatically, but if you are building custom sampling loops, you can pass extras directly:

```python
sampler = pipeline.get_sampler(x_observed_1)

# Reuse the same compiled sampler with different conditioning:
samples_1 = sampler(jax.random.PRNGKey(1), nsamples=5000)
samples_2 = sampler(
    jax.random.PRNGKey(2), nsamples=5000,
    model_extras={"cond": x_observed_2, "obs_ids": obs_ids, "cond_ids": cond_ids},
)
```

```{tip}
This is exactly how `sample_batched` works internally: it compiles the sampler once using the first condition, then loops over all conditions, passing different `model_extras` for each.
```

Extras other than the protected `cond`/`obs_ids`/`cond_ids` are for the model itself (for example an `encoder_key` for a model that embeds its condition with a VAE). Pass them as `model_extras={...}` to `sample`, `sample_batched` or `get_sampler`; they are forwarded to the model for every condition. The one extra that `sample_batched` splits is the [global conditioning vector](/basics/model_cards) `cond_vec`: with one row per observation, each observation is sampled with its own row. Any other unknown keyword argument raises a `TypeError`, so a typo or a method-specific argument (such as `time_grid`, which only flow matching accepts) is never silently ignored.

## Batched Inference
To perform inference efficiently on a batch of different observations (e.g., $N$ diverse inputs), use the `sample_batched` method. This handles internal batching and chunking to manage memory usage.

```python
# xs: Batch of conditions with shape (B, dim_cond, ch_cond)
xs = ... 

# Generate samples
posterior_samples = pipeline.sample_batched(
    jax.random.PRNGKey(42),
    xs,
    nsamples=1000,
    chunk_size=20, # draw at most 20 samples per device call
)

# Returns: (num_posterior_samples, B, dim_obs, ch_obs)
# e.g. (1000, B, dim_obs, 1)
```

## Sampling from a Weights File

Trained weights can be exported to a single `.safetensors` file and loaded
into a pipeline built from scratch, without the training data or the
checkpoint folder. This is the path to use when you share a model.

```python
# After training (or restore_model): one file per set of weights
pipeline.export_safetensors("ema.safetensors")                # EMA weights
pipeline.export_safetensors("final.safetensors", ema=False)   # primary weights
```

On the receiving side, rebuild the same architecture and pass `None` for the
two data loaders. `import_safetensors` puts the models in eval mode and
wraps them, so the pipeline can sample right away:

```python
pipeline = ConditionalPipeline(
    model,            # same architecture and params as the exported model
    None, None,       # no data loaders: inference only
    dim_obs, dim_cond,
    method=FlowMatchingMethod(),
)
pipeline.import_safetensors("ema.safetensors")
samples = pipeline.sample(key, x_observed, nsamples=10_000)
```

Things to know:

- The file holds the weights only. It does not describe the architecture, so
  ship the model configuration with it, together with any pre-processing
  statistics your data needs.
- Each call loads one model. `use_ema=False` samples from the primary model,
  which keeps its initial weights unless you also import a file with
  `ema=False`.
- All variables are saved (parameters, batch statistics, buffers) except RNG
  state such as dropout keys, which only matters in training. Pass
  `wrt=nnx.Param` to both `export_safetensors` and `import_safetensors` to
  store the trainable parameters only.
- A pipeline built without loaders cannot be trained: `train()` raises a
  `ValueError`.

## Exact-Likelihood Inference with Normalizing Flows (experimental)

GenSBI also ships discrete normalizing flows (`MAFlow`, `TarFlow`) whose
log-density is exact and available in a single forward pass — no ODE solve.
They expose the same `sample`/`sample_batched`/`log_prob` surface through
`ConditionalFlowPipeline`, and enable neural likelihood estimation (NLE)
with MCMC posterior sampling via `gensbi.inference.NLEPosterior`. See the
[Normalizing Flows guide](/advanced/normalizing_flows).
