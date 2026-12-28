# Training Guide

This guide details how the training pipeline works in `GenSBI`, best practices for training flow matching and diffusion models, and how to customize the training loop.

## Training 101

Training a flow matching model is extremely easy using the default pipeline. 
For detailed parameter initialization arguments, see the [Model Cards](/basics/model_cards).
The basic training pipeline is as follows:

```python
from flax import nnx
from gensbi.recipes import Flux1FlowPipeline
from gensbi.models import Flux1Params

train_dataset = ... # define a training dataset (infinite iterator)
val_dataset = ...   # define a validation dataset (infinite iterator)
dim_obs = ...       # dimension of the parameters (theta)
dim_cond = ...      # dimension of the simulator observations (x)

params = Flux1Params(...) # parameters require specific arguments (see Model Cards)

# Instantiate the pipeline
pipeline = Flux1FlowPipeline(
    train_dataset,
    val_dataset,
    dim_obs,
    dim_cond,
    params=params,
)

# Train the model
# Note: GenSBI uses Flax NNX, so we pass a random key generator
pipeline.train(rngs=nnx.Rngs(0))
```

For a full example, see the [5-minute guide](/getting_started/quick_start) or the [full notebook example](/notebooks/my_first_model).

```{note}
GenSBI uses the tensor convention `(batch, dim, channels)`.

- `dim_obs` (a.k.a. `dim_obs`) is the number of parameters to infer (tokens in $\theta$).
- `dim_cond` (a.k.a. `dim_cond`) is the number of conditioning observables (tokens in $x$).
- `ch_obs` and `ch_cond` are the number of values carried by each token.

Most SBI problems use `ch_obs = 1` (one scalar per parameter), while `ch_cond` is often > 1 (e.g., multiple detectors or multiple features per measurement).
See [Troubleshooting: Shape Mismatch Errors](/basics/troubleshooting#shape-mismatch-errors) for a concrete example.
```

## Pipeline Overview

The default training pipelines (e.g., `Flux1FlowPipeline`, `SimformerFlowPipeline`) are built on the `AbstractPipeline` class. It manages the entire training lifecycle. For the default `Flux1` model, use the `Flux1FlowPipeline`. GenSBI also provides `SimformerFlowPipeline` (for low-dim) and `Flux1JointFlowPipeline`. Diffusion variants (`*DiffusionPipeline`) and Score Matching variants (`*SMPipeline`) are also available for each model. See [Model Cards](/basics/model_cards) for details.

For advanced use cases, you can use the unified pipelines (`ConditionalPipeline`, `JointPipeline`, `UnconditionalPipeline`) with any custom model and generative method. See [Custom Models](/advanced/custom_models).

- **State Management**: Uses **Flax NNX** for managing model parameters and optimizer states.
- **Steps vs. Epochs**: Training runs for a fixed number of weight updates (`nsteps`), not epochs. This is common in generative modeling where datasets (like simulation outputs) might be effectively infinite.
- **EMA (Exponential Moving Average)**: The pipeline maintains a shadow copy of the model weights using EMA. This version is smoother and often yields better generation results. It is saved in a separate `checkpoints/ema` folder.
- **Early Stopping**: Validation runs every `val_every` weight updates. If the validation loss is above `val_error_ratio` times the best validation loss at 11 validations in a row, training stops early and the weights (model and EMA) with the best validation loss are restored. This also applies if the 11th one is the last validation of the run. The model you passed to the pipeline is updated in place. While early stopping is on, one extra copy of the model and EMA weights is kept in memory.
- **Checkpointing**: At the end of a training, the weights of the model and of its EMA copy are saved to the `checkpoints` directory. To share a trained model as a single file, see [Sampling from a Weights File](/basics/inference). To continue a training in a later job, see [Splitting a training across jobs](#splitting-a-training-across-jobs).

## Data Preprocessing

To ensure efficient training, especially when your simulator is computationally expensive or when training on GPUs, it is highly advisable to use an optimized data loader. We recommend using `grain`, a high-performance data loader for JAX, with multiprocessing pre-fetching.

However, using multiprocessing in a Python script alongside JAX requires careful handling to prevent subprocesses from attempting to initialize GPU resources, which can lead to errors or hangs.

Here is a step-by-step example of how to guard your script and set up a performant data loader:

### 1. Guarding GPU Initialization

The very first lines of your script must control the `JAX_PLATFORMS` environment variable. This ensures that only the main process attempts to use the GPU (CUDA), while worker subprocesses (spawned by the data loader) are forced to use the CPU.

```python
import os

if __name__ != "__main__":
    # Worker processes must not touch the GPU
    os.environ["JAX_PLATFORMS"] = "cpu"
else:
    # Main process uses the GPU (change to 'cpu' if you don't have one)
    os.environ["JAX_PLATFORMS"] = "cuda"

import grain.python as grain # Import after setting env vars
import numpy as np
import jax
from jax import numpy as jnp
from numpyro import distributions as dist
```

### 2. Defining the Simulator

Next, define your simulator logic. In this example, we create a simple simulator that takes parameters ($\theta$) and generates observations ($x$).

```python
def _simulator(key, thetas):
    # Simulate data: x depends on theta with some noise
    xs = thetas + 1 + jax.random.normal(key, thetas.shape) * 0.1

    # Ensure correct shapes for concatenation
    thetas = thetas[..., None]
    xs = xs[..., None]

    # For Joint Pipelines, concatenating theta and x is common
    # Typically: data = [parameters, observations]
    data = jnp.concatenate([thetas, xs], axis=1)
    return data

# Define a prior distribution for parameters
theta_prior = dist.Uniform(
    low=jnp.array([-2.0, -2.0, -2.0]), high=jnp.array([2.0, 2.0, 2.0])
)

def simulator(key, nsamples):
    theta_key, sample_key = jax.random.split(key, 2)
    # Sample parameters from the prior
    thetas = theta_prior.sample(theta_key, (nsamples,))
    # Run simulation
    return _simulator(sample_key, thetas)
```

   

### 3. Setting up the Data Loader

In your main execution block, generate your dataset and configure the `grain` loader. We use `grain.MapDataset` for simple array-based data, shuffle it, and then use `mp_prefetch` to load batches in parallel.

```python
def main():
    # --- 1. Define Dimensions ---
    dim_obs = 3   # Dimension of simulator input (theta)
    dim_cond = 3  # Dimension of simulator output (x)
    
    # --- 2. Generate Data ---
    # In a real scenario, you might load this from disk
    train_data = jnp.asarray(simulator(jax.random.PRNGKey(0), 10_000), dtype=jnp.bfloat16)
    val_data = jnp.asarray(simulator(jax.random.PRNGKey(1), 2_000), dtype=jnp.bfloat16)

    # Helper to split the joint data back into (obs, cond) for the pipeline
    def split_obs_cond(data):
        # Assuming first 'dim_obs' columns are observations (theta)
        # and remaining columns are conditions (x)
        return data[:, :dim_obs], data[:, dim_obs:]

    batch_size = 1024
    
    # --- 3. Create Training Pipeline with Grain ---
    # Create basic source dataset
    train_ds = grain.MapDataset.source(np.array(train_data))
    train_ds = train_ds.shuffle(seed=42).repeat() # Infinite iterator
    
    # Convert to iter dataset for batching and prefetching
    train_iter_ds = train_ds.to_iter_dataset()

    # Automatically determine optimal multiprocessing settings
    performance_config = grain.experimental.pick_performance_config(
        ds=train_iter_ds,
        ram_budget_mb=1024 * 4, # Adjust based on available RAM
        max_workers=None,       # Defaults to CPU count
        max_buffer_size=None,
    )
    
    # Apply batching, splitting, and multiprocessing
    train_dataset_grain = (
        train_iter_ds
        .batch(batch_size)
        .map(split_obs_cond)
        .mp_prefetch(performance_config.multiprocessing_options)
    )

    # --- 4. Create Validation Pipeline ---
    # Validation usually doesn't need complex prefetching
    val_dataset_grain = (
        grain.MapDataset.source(np.array(val_data))
        .to_iter_dataset()
        .batch(batch_size)
        .map(split_obs_cond)
    )
    
    # ... Initialize and run your GenSBI pipeline here ...
    print("Data loaders ready. Starting training...")
    # ....

# Run main only if this is the entry point
if __name__ == "__main__":
    main()
```

To see a complete runnable script that puts all of this together, check out the [first_model.py example](https://github.com/aurelio-amerio/GenSBI-examples/blob/main/examples/getting_started/first_model.py).

## Configuration & Hyperparameters

You can control most training behaviors via the `training_config` dictionary without subclassing the pipeline.

### Default Configuration Keys

These are the standard hyperparameters available in `AbstractPipeline`:

| Key              | Default         | Description                                                  |
| ---------------- | --------------- | ------------------------------------------------------------ |
| `nsteps`         | `50,000`        | Length of the training run.                                  |
| `max_lr`         | `1e-4`          | Maximum learning rate.                                       |
| `warmup_steps`   | `500`           | Length of the linear learning rate warm-up.                  |
| `decay_transition` | `0.80`        | Point where the cosine learning rate decay starts.           |
| `multistep`      | `1`             | **Gradient Accumulation**. Averages gradients over $N$ mini-batches for each weight update. |
| `ema_decay`      | `0.999`         | Decay rate for the Exponential Moving Average.               |
| `val_every`      | `100`           | How often to run validation.                                 |
| `checkpoint_every` | unset (off)   | How often to save an intermediate checkpoint: weights only under `checkpoint_dir/wip/<experiment_id>`, or the full training state under `checkpoint_dir/training/<experiment_id>` with `checkpoint_training`. |
| `save_every`     | unset (off)     | The old name of `checkpoint_every`. Setting both to different values is an error. |
| `checkpoint_training` | `False`    | Save what is needed to continue the training, and continue from it. See [Splitting a training across jobs](#splitting-a-training-across-jobs). |
| `early_stopping` | `True`          | Whether to enable early stopping.                            |
| `val_error_ratio` | `1.3`          | Threshold ratio of validation loss to best validation loss for incrementing the early-stopping counter. |
| `experiment_id` | `1`             | Integer label of the training. Each one has its own final model, training checkpoints and intermediate weights in `checkpoint_dir`. |
| `checkpoint_dir` | `./checkpoints` | Directory to save model states. Created when something is first saved, or when training starts if `checkpoint_every` or `checkpoint_training` is set. A URL such as `gs://...` is passed on to orbax for the final and the intermediate weights, which is not tested against a real bucket; `checkpoint_training` needs a folder on a file system. |

These are the defaults of the `training_config` dictionary. A YAML config that leaves out a key gets the same value, except for `nsteps` (`30,000`), `max_lr` (`1e-3`), `min_lr` (`0` instead of `1e-6`) and `decay_transition` (`0.85`).

The step counts have these units, the same in a `training_config` dictionary and in a YAML config:

- `nsteps` (also `train(nsteps=...)`): weight updates.
- `warmup_steps`: weight updates.
- `val_every`: weight updates.
- `checkpoint_every` (and `save_every`): weight updates. Intermediate checkpoints are labelled with the weight update (`wip`: its index, counted from 0; `training`: the number of updates completed).
- `decay_transition`: fraction of `nsteps`.
- `multistep`: mini-batches per weight update.

The learning rate schedule always follows `training_config["nsteps"]`, also when `train(nsteps=...)` is given a different value.

### Modifying the Configuration

To change parameters from the default training configuration, you can pass a customized dictionary to the pipeline constructor. A common use case is changing the checkpoint directory or the number of training steps.

```python
from gensbi.recipes.flux1 import Flux1FlowPipeline

# 1. Retrieve the default configuration
training_config = Flux1FlowPipeline.get_default_training_config()

# 2. Modify specific settings
training_config["checkpoint_dir"] = "/path/to/custom/checkpoints"
training_config["nsteps"] = 50_000 # Train for longer

# 3. Instantiate the pipeline with the custom config
pipeline = Flux1FlowPipeline(
    ..., # Pass standard arguments (model, datasets, etc.) here
    training_config=training_config, # Pass the modified config here
)
```

### Example Configuration Files

GenSBI ships with example YAML configuration files that demonstrate complete setups for different model and strategy combinations. These can be found in the [`docs/examples/config_examples/`](https://github.com/aurelio-amerio/GenSBI/tree/main/docs/examples/config_examples) directory:

| File | Model | Strategy |
|---|---|---|
| `config_flow_flux.yaml` | Flux1 | Flow Matching |
| `config_flow_flux1joint.yaml` | Flux1Joint | Flow Matching |
| `config_flow_simformer.yaml` | Simformer | Flow Matching |
| `config_diffusion_flux.yaml` | Flux1 | Diffusion (EDM) |
| `config_diffusion_flux1joint.yaml` | Flux1Joint | Diffusion (EDM) |
| `config_diffusion_simformer.yaml` | Simformer | Diffusion (EDM) |

Each file includes model architecture parameters, optimizer settings, and training hyperparameters. Use them as a starting point when configuring your own pipelines.

## Splitting a training across jobs

A batch system caps the length of a job and can kill it at any moment. With `checkpoint_training` on, the pipeline saves everything needed to continue a training, and a later job that runs the same script continues it. It is off by default.

Set these keys in the `training` section of the config file:

```yaml
training:
  nsteps: 400000
  checkpoint_every: 2000      # weight updates; `save_every` stays as an alias
  checkpoint_training: true   # the switch
```

Give every training its own `experiment_id`: the same id continues its training, a new id starts a new one. Several trainings can share a `checkpoint_dir`. The script needs nothing else:

```python
from flax import nnx
from gensbi.recipes import Flux1FlowPipeline

train_dataset = ...  # as above
val_dataset = ...
dim_obs = ...
dim_cond = ...

pipeline = Flux1FlowPipeline.init_pipeline_from_config(
    train_dataset,
    val_dataset,
    dim_obs,
    dim_cond,
    config_path="config.yaml",
    checkpoint_dir="./checkpoints",
)

# The first job starts the training, later jobs continue it
pipeline.train(rngs=nnx.Rngs(0))
```

With a `training_config` dictionary, set the same keys in it. `train(..., checkpoint_training=True)` overrides the config value.

A killed job loses at most `checkpoint_every` weight updates. Without `checkpoint_every`, the state is saved only at a planned stop and at the end of the training, so a killed job loses everything since the last of these. Set it.

Keep the switch on in every job. With it off, `train()` raises a `ValueError` if the `experiment_id` has training checkpoints, because it would start again from step 0. The `wip` checkpoints of a run without the switch hold only weights and cannot be continued. The experimental VAE pipelines have their own loop and do not support `checkpoint_training`: they warn if it is on.

### What is saved

Training checkpoints are written to `<checkpoint_dir>/training/<experiment_id>/`, one folder per step, labelled with the number of weight updates completed. The two newest are kept. Each holds:

- the weights of the model and of the EMA model;
- the state of the optimizer and of the EMA optimizer, including the position in the learning rate schedule;
- the state of the random number generators;
- with early stopping, the best weights so far;
- the loss history, the early-stopping bookkeeping, the compared settings (see below) and, if the training loader can tell it, its position.

A training checkpoint is about 4-5 times the size of the model weights, and about 7 times with early stopping (`multistep > 1` adds one more, for the accumulated gradients). Plan disk space for three of them, as a new one is written before the oldest is removed. The last two stay there after the end of the training. Once the final checkpoint exists and you plan no extension, you can delete the folder.

A trained model is still weights only: the final checkpoint and the safetensors export do not change. With `experiment_id` 1 and 2, `checkpoint_dir` looks like this:

```
checkpoints/
    1/  2/                      final models
    ema/1/  ema/2/              final EMA models
    training/1/  training/2/    training checkpoints, one folder per step
    wip/1/  wip_ema/1/          intermediate weights, without checkpoint_training
```

### What is exact after a resume

A resumed training ends like an uninterrupted one: the same weights, EMA weights, optimizer state, loss history and early-stopping result, up to the usual run-to-run differences of the hardware. This holds if the code, the config and the data are the same, and if the loaders give the same batches:

- **Training loader.** The position of a `grain` iterator (any iterator with `get_state` and `set_state`) is saved and set again. For any other loader the order of the data is up to you. You can seed its shuffle with the step at which the job starts:

  ```python
  from gensbi.recipes import latest_training_step

  # None if there is no training checkpoint yet
  start = latest_training_step("./checkpoints", experiment_id=1) or 0
  train_dataset = make_loader(seed=start)  # your own loader
  ```

  The run then does not repeat the data of the first job, but it is not identical to an uninterrupted run.
- **Validation loader.** Its first batch is the validation batch. If it differs from the one of the checkpoint, you get a warning: the best validation loss and the early-stopping counter refer to the old batch.
- **Random keys.** The saved state of the generators replaces that of the `rngs` you pass, so the seed of a later job has no effect.

A non-finite training loss at the time of a save raises a `RuntimeError`. Nothing is written, so the earlier checkpoints are kept. Check the data or lower the learning rate, then run the script again to continue from the last checkpoint.

### Changing settings between jobs

The settings of the current job are used. If the number of weight updates of the run, `nsteps`, `warmup_steps`, `decay_transition`, `max_lr`, `min_lr`, `ema_decay`, `multistep`, `val_every`, `val_error_ratio` or `early_stopping` differs from the checkpoint, you get one warning that lists the differences.

On a finished run (see the next section) nothing is trained, so changed settings have no effect. The warning then says so. If only the length of the run changed, there is no warning.

`early_stopping` can be switched on between jobs. The best weights are then counted from the resume on.

A change to the model, to the kind of optimizer (including `multistep` from 1 to more than 1, or back) or to the streams of `rngs` cannot be continued: `train()` raises a `ValueError` and leaves the checkpoints in place. To keep the trained weights, load them with `restore_intermediate()`, then set a new `experiment_id` in `pipeline.training_config` and call `train()`.

### Finished runs and extensions

A run is finished when it has reached `nsteps` (the argument of `train()`, else the config value) or when it stopped early. Calling `train()` on a finished run trains nothing: it loads the weights, writes the final checkpoint if it is missing (with `save_model=True`) and returns the loss history. So the same script can be resubmitted safely.

To extend a run that reached its end, for example from 300k to 460k updates, raise `nsteps`, set a new `experiment_id` and name the old one in `extend_from`:

```yaml
training:
  nsteps: 460000       # was 300000
  experiment_id: 2     # was 1
  checkpoint_every: 2000
  checkpoint_training: true
```

```python
pipeline.train(rngs=nnx.Rngs(0), extend_from=1)
```

The training continues from the newest training checkpoint of experiment 1. Its new checkpoints and its final model are saved under experiment 2, and nothing of experiment 1 is changed. The warning about the changed settings is expected.

- **Resubmit the same script.** Once experiment 2 has a training checkpoint of its own, it is continued from there and `extend_from` is ignored, with a line in the log. If experiment 2 is a training that did not start from experiment 1, you get a warning: use another `experiment_id`. Keep `extend_from` in the script: without it, a job killed before the first checkpoint of experiment 2 would start a new training.
- **Not in the config file.** `extend_from` is an argument of `train()`. A config file with this key raises a `ValueError`.
- **Data.** If you seed your own loader with `latest_training_step`, use the step of experiment 1 as long as experiment 2 has none.
- **Branches.** Experiment 1 may also be unfinished. Both can then be trained on.
- **What cannot be extended.** `train()` raises a `ValueError` if experiment 1 has no training checkpoint, stopped early, or has already reached `nsteps`. In the first two cases, load its weights and start a new training. So keep its `training/1/` folder until you have extended it.

**The learning rate jumps back up.** The schedule is laid out from `training_config["nsteps"]`. A run that has reached the end of its schedule has decayed to `min_lr`, but in the schedule of 460k updates, step 300k is still before the decay (with `decay_transition: 0.8`, the decay starts at 368k). So the extension goes back to `max_lr` and decays again. The loss may rise at first, and the result is not that of a 460k run trained in one go. If you want to stay at `min_lr`, leave `training_config["nsteps"]` as it was and give the new length to the call instead: `pipeline.train(rngs, nsteps=460_000)`. Every later job of the extension must pass the same value.

A run that stopped early is finished for good, also if the patience ran out on its last update. Neither a larger `nsteps` nor `extend_from` continues it. To train it further, load its weights (`restore_model()` or `restore_intermediate()`), set a new `experiment_id` in `pipeline.training_config` and call `train()` without `extend_from`. This starts a new run from these weights.

**Final models are never overwritten.** If there is already a final model under the `experiment_id`:

- With `checkpoint_training` on, `train()` raises a `ValueError` before it trains, unless the run is finished or you pass `save_model=False`. Use a new `experiment_id` (with `extend_from` for an extension), or remove the old model, also under `ema/`. A finished run prints that the existing model is kept. If a job was killed between saving the model and the EMA model, the finished run adds the missing one, but only if the other one holds its own weights; otherwise it warns and writes nothing.
- With it off, you get a warning before the training. The training runs, but its model is not saved at the end, with a second warning.
- `save_model()` keeps the old model and warns. The ids can be saved in any order.

### Stopping at a chosen step

`stop_at` stops the training after that many weight updates in total, counting those of earlier jobs, for example to look at the partly trained model:

```python
pipeline.train(nnx.Rngs(0), stop_at=100_000)
```

The pipeline is then ready for sampling, and no final checkpoint is written. Call `train()` without `stop_at` to continue. `stop_at` needs `checkpoint_training`, must be below the length of the run and cannot be below the step already reached. An extension with `stop_at` equal to the step already reached trains nothing and writes nothing for the new `experiment_id`.

After `train()`, `pipeline.train_state` holds the state of the training; its `step`, `finished` and `stopped_early` tell a planned stop from a finished run. With `checkpoint_training` on, it keeps the optimizer (and with early stopping the best weights) in memory. Set `pipeline.train_state = None` to free that memory, for example before sampling a large model. Without the switch these are dropped when `train()` ends, also if it is interrupted.

With the switch on, the pipeline also keeps the validation batch in memory and uses the same one in every later call. A validation loader that you replace in the same pipeline object is therefore ignored: build a new pipeline to validate on other data.

### Loading the weights of an unfinished run

```python
pipeline.restore_intermediate()           # the newest intermediate checkpoint
pipeline.export_safetensors("model.safetensors")
```

`restore_intermediate` loads the model and EMA weights of the current `experiment_id` from `training/<experiment_id>/`, or from `wip/<experiment_id>/` if there is no training checkpoint. It works on a pipeline built without data loaders. A step that a killed job saved only in `wip/` and not in `wip_ema/` is skipped.

Earlier GenSBI versions wrote the intermediate weights of all experiments directly into `wip/` and `wip_ema/`. These are read if the `experiment_id` has no others, and a line is printed, as they do not tell their `experiment_id`. A new training leaves them alone. If the step of one of them equals the `experiment_id`, a training with `checkpoint_every` and without `checkpoint_training` raises a `ValueError`: move the old checkpoint away or use another id.

### Unreadable checkpoints

If the newest training checkpoint cannot be read, the training continues from the one before it. The unreadable one is not deleted: it is moved to `<checkpoint_dir>/training_damaged/<experiment_id>/`, with a warning. Nothing cleans that folder, and each entry is a full checkpoint, so delete what you do not need.

The read error may have been temporary, for example a file system problem or not enough memory. If an entry turns out to be readable and you want to continue from it, remove the newer checkpoints in `training/<experiment_id>/` and move it back there under its step number.

An extension moves nothing: if it has to use an older checkpoint of the training in `extend_from`, you get a warning and the unreadable one stays where it is.

If no checkpoint can be read, `train()` raises a `ValueError` and nothing is moved.

## Best Practices

### 1. Prefer Flow Matching over Diffusion

**Flow Matching models are the recommended default in GenSBI.** While the library supports both EDM Diffusion and Score Matching, Flow Matching models are generally easier to train (straighter paths in latent space) and faster to sample from. Use `Flux1FlowPipeline` or similar classes unless you have a specific research need for Diffusion.

Within diffusion, **EDM is preferred over Score Matching** for its improved training stability (the denoiser-based parameterization avoids score singularities at low noise levels).

### 2. Use Large Effective Batch Sizes

Generative models benefit significantly from seeing many different time steps ($t \in [0, 1]$) in a single update.

- **Target:** 1,000 to 10,000 samples per batch (start at 1024).
- **Why:** Small batches lead to high variance gradients because they cover only a tiny slice of the time interval.

### 3. Gradient Accumulation (`multistep`)

If your GPU cannot fit a batch size of 1024+, use the `multistep` configuration to achieve a large **effective batch size**.

For example, if your GPU fits a batch of 128:

- Set physical `batch_size=128` in your DataLoader.
- Set `training_config["multistep"] = 8`.
- **Effective Batch Size** = $128 \times 8 = 1024$.

Nothing else in the config needs changing. `nsteps`, `warmup_steps`, `val_every` and `checkpoint_every` count weight updates, so `multistep=8` gives the same number of weight updates and the same learning rate schedule on 8 times the data. The loop draws `nsteps * multistep` mini-batches from the training loader, and the progress bar counts mini-batches.

## Multi-device Training

GenSBI can train and sample on several devices (GPUs, TPUs, or simulated CPU devices) by passing a mesh to the pipeline. With `mesh=None` (the default) nothing changes.

```python
from gensbi.sharding import make_mesh

mesh = make_mesh()                      # all local devices on the 'data' axis
pipeline = Flux1FlowPipeline(train_ds, val_ds, dim_obs, dim_cond,
                             mesh=mesh)  # sharding_rule defaults to "replicated"
pipeline.train(rngs)
samples = pipeline.sample(key, x_o, nsamples=100_000)
```

- **Config keys:** `mesh` and `sharding_rule` can also be set in `training_config`, or in a YAML recipe under the `training:` section:

  ```yaml
  training:
    mesh: auto
    sharding_rule: replicated
  ```

  `mesh` also accepts a dict of `make_mesh` keyword arguments. From Python that can include `devices` (a list of `jax.Device`); YAML cannot express devices, so there the dict form is only useful for `model_axis` (e.g. `mesh: {model_axis: 2}`).
- **Batch size:** the batch size of both the training and validation loaders must be divisible by the number of data-parallel devices. Otherwise a `ValueError` names the offending loader.
- **Sampling:** `nsamples` is padded to a multiple of the device count and trimmed afterwards, so it has no constraint. The condition `x_o` may live on any device; it is replicated over the mesh.
- **Rules:** `"replicated"` (default) is plain data parallelism. An unknown rule raises `ValueError`; a non-default rule without a mesh has no effect and warns. `"fsdp"` shards parameters and optimizer state over the mesh; it is *experimental* and its memory benefit is not yet measured. `"tensor"` is *experimental* and untuned. Both emit a warning.
- **Custom models:** your own `nnx.Module` needs no annotations for data parallelism. For FSDP, annotate parameters with `gensbi.sharding.axes`; unannotated parameters stay replicated and a single warning lists them.
- **Testing without hardware:** simulate 8 CPU devices with `XLA_FLAGS=--xla_force_host_platform_device_count=8` (already set for the test suite).

## Advanced Customization

If the options provided by `training_config` aren’t enough, you can subclass the pipeline to modify internal logic.

### Customizing the Optimizer

Override `_get_optimizer` to change the optimization algorithm or schedule. [Resuming a training](#splitting-a-training-across-jobs) works unchanged.

```python
import optax
from flax import nnx
from gensbi.recipes.flux1 import Flux1FlowPipeline

class CustomFluxPipeline(Flux1FlowPipeline):
    def _get_optimizer(self):
        """
        Overrides the default optimizer to use a linear schedule with AdamW.
        """
        # Retrieve config values
        lr = self.training_config["max_lr"]
        steps = self.training_config["nsteps"]  # weight updates
        multistep = self.training_config["multistep"]
        
        # Example: Linear decay schedule
        schedule = optax.linear_schedule(
            init_value=lr,
            end_value=0.0,
            transition_steps=steps
        )
        
        # Use AdamW with the schedule
        opt = optax.adamw(learning_rate=schedule, weight_decay=1e-4)

        # Keep gradient accumulation: the schedule then advances once per weight update
        if multistep > 1:
            opt = optax.MultiSteps(opt, multistep)
        
        # Return nnx.Optimizer wrapping the model
        return nnx.Optimizer(self.model, opt, wrt=nnx.Param)
```

### Writing a New Training Loop

If you need to change how batches are processed or add custom logging, override the `train` method. [Custom Training](/advanced/custom_training) shows a short loop that can be resumed, built on the same methods as `AbstractPipeline.train`; the full loop is in [`recipes/pipeline.py`](https://github.com/aurelio-amerio/GenSBI/blob/main/src/gensbi/recipes/pipeline.py).

The step counts are weight updates, not mini-batches, so validation, EMA updates and checkpoints run only after the last mini-batch of each group of `multistep`. Keep the best weights with `_snapshot_state`: `nnx.state(self.model)` alone returns the live variables, which keep changing as the model trains. For early stopping, `_run_validation` does a validation step and updates the best weights and the patience counter, and `_restore_best_state` puts the best weights back into the models.

## Further Help

If you have any questions not covered in this guide or encounter bugs while training your models, please feel free to open an issue on the [GitHub page](https://github.com/aurelio-amerio/GenSBI/issues).