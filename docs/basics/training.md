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
- **Checkpointing**: Models are automatically saved to the `checkpoints` directory. Both the latest training state and the EMA state are preserved. To share a trained model as a single file, see [Sampling from a Weights File](/basics/inference).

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
| `save_every`     | unset (off)     | How often to save an intermediate checkpoint under `checkpoint_dir/wip`. |
| `early_stopping` | `True`          | Whether to enable early stopping.                            |
| `val_error_ratio` | `1.3`          | Threshold ratio of validation loss to best validation loss for incrementing the early-stopping counter. |
| `checkpoint_dir` | `./checkpoints` | Directory to save model states. Created when something is first saved, or when training starts if `save_every` is set. |

These are the defaults of the `training_config` dictionary. A YAML config that leaves out a key gets the same value, except for `nsteps` (`30,000`), `max_lr` (`1e-3`), `min_lr` (`0` instead of `1e-6`) and `decay_transition` (`0.85`).

The step counts have these units, the same in a `training_config` dictionary and in a YAML config:

- `nsteps` (also `train(nsteps=...)`): weight updates.
- `warmup_steps`: weight updates.
- `val_every`: weight updates.
- `save_every`: weight updates. Intermediate checkpoints are labelled with the weight-update index.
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

Nothing else in the config needs changing. `nsteps`, `warmup_steps`, `val_every` and `save_every` count weight updates, so `multistep=8` gives the same number of weight updates and the same learning rate schedule on 8 times the data. The loop draws `nsteps * multistep` mini-batches from the training loader, and the progress bar counts mini-batches.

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

Override `_get_optimizer` to change the optimization algorithm or schedule.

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

If you need to change how batches are processed or add custom logging, override the `train` method. The code below is the loop of `AbstractPipeline.train`, with some comments shortened.

The step counts are weight updates, while `j` counts mini-batches, so validation, EMA updates and intermediate checkpoints run only on the last mini-batch of each group of `multistep`. Keep the best weights with `_snapshot_state`: `nnx.state(self.model)` alone returns the live variables, which keep changing as the model trains.

```python
import os
import shutil
from typing import Optional, Tuple

import orbax.checkpoint as ocp
from flax import nnx
from tqdm import tqdm

from gensbi.recipes.pipeline import _snapshot_state, ema_step
from gensbi.recipes.utils import get_colored_value
from gensbi.sharding import mesh_context

def train(
    self, rngs: nnx.Rngs, nsteps: Optional[int] = None, save_model=True
) -> Tuple[list, list]:
    """
    Run the training loop for the model.
    """
    if self.train_dataset_iter is None or self.val_dataset_iter is None:
        raise ValueError(
            "train() needs data loaders, but this pipeline was built with "
            "train_dataset=None or val_dataset=None (inference only)."
        )

    optimizer = self._get_optimizer()
    ema_optimizer = self._get_ema_optimizer()
    if self.mesh is not None:
        # Optimizer state normally inherits the parameters' placement
        # (optax zeros_like); this catches transforms that allocate with
        # jnp.zeros(shape) instead.
        self._shard(optimizer)
        self._shard(ema_optimizer)

    # The best weights so far. Only early stopping uses them, and they keep a
    # second copy of the parameters in memory.
    early_stopping = self.training_config["early_stopping"]
    best_state = best_state_ema = None
    if early_stopping:
        best_state = _snapshot_state(self.model)
        best_state_ema = _snapshot_state(self.ema_model)

    loss_fn = self.get_loss_fn()

    train_step = self.get_train_step_fn(loss_fn)
    val_step = self.get_val_step_fn(loss_fn)

    rng_val = rngs.val_step()
    batch_val = self._prepare_batch(next(self.val_dataset_iter), "validation")
    # Same mesh context as the loop below, so val_step compiles once.
    with mesh_context(self.mesh):
        min_val = val_step(self.model, batch_val, rng_val)

    val_error_ratio = self.training_config.get("val_error_ratio", 1.3)
    counter = 0
    cmax = 10

    loss_array = []
    val_loss_array = []

    self.model.train()
    self.ema_model.train()

    if nsteps is None:
        nsteps = self.training_config["nsteps"]
    val_every = self.training_config["val_every"]

    experiment_id = self.training_config["experiment_id"]

    # Periodic intermediate checkpoints, in `wip` / `wip_ema` (off by default)
    save_every = self.training_config.get("save_every") or 0
    intermediate_manager = None
    intermediate_manager_ema = None
    if save_every:
        wip_dir = os.path.join(self.training_config["checkpoint_dir"], "wip")
        wip_dir_ema = os.path.join(self.training_config["checkpoint_dir"], "wip_ema")

        # Clear intermediates left by an earlier attempt
        stale_steps = (
            [d for d in os.listdir(wip_dir) if d.isdigit()]
            if os.path.isdir(wip_dir) else []
        )
        if stale_steps:
            shutil.rmtree(wip_dir)
            if os.path.isdir(wip_dir_ema):
                shutil.rmtree(wip_dir_ema)
            tqdm.write(
                f"clearing {len(stale_steps)} stale intermediate "
                "checkpoints from a previous attempt"
            )

        os.makedirs(wip_dir, exist_ok=True)
        os.makedirs(wip_dir_ema, exist_ok=True)
        intermediate_manager = ocp.CheckpointManager(
            wip_dir,
            options=ocp.CheckpointManagerOptions(
                max_to_keep=2,
                keep_checkpoints_without_metrics=True,
                create=True,
            ),
        )
        intermediate_manager_ema = ocp.CheckpointManager(
            wip_dir_ema,
            options=ocp.CheckpointManagerOptions(
                max_to_keep=2,
                keep_checkpoints_without_metrics=True,
                create=True,
            ),
        )

    multistep = self.training_config["multistep"]
    pbar = tqdm(range(nsteps * multistep))  # counts mini-batches
    l_train = None
    ratio = 0  # initialize ratio
    l_val = min_val  # initialize l_val

    try:
        # The loop runs under the mesh (jax.set_mesh) so sharding
        # constraints inside jitted steps resolve; a no-op without one.
        with mesh_context(self.mesh):
            for j in pbar:
                u = j // multistep  # weight update this iteration belongs to
                end_of_group = (j + 1) % multistep == 0  # the update is applied now

                batch = self._prepare_batch(next(self.train_dataset_iter), "train")

                loss = train_step(self.model, optimizer, batch, rngs.train_step())
                # update the parameters ema
                if end_of_group:
                    ema_step(self.ema_model, self.model, ema_optimizer)

                decay = 0.99

                if j == 0:
                    l_train = loss
                else:
                    l_train = decay * l_train + (1 - decay) * loss

                if end_of_group and u > 0 and u % val_every == 0:
                    l_val, ratio, min_val, best_state, best_state_ema, counter = (
                        self._run_validation(
                            val_step, batch_val, rng_val, min_val,
                            best_state, best_state_ema, counter, val_error_ratio,
                            loss_array, val_loss_array, l_train,
                        )
                    )

                if end_of_group and save_every and u > 0 and u % save_every == 0:
                    self._save_intermediate_checkpoint(
                        intermediate_manager, intermediate_manager_ema, u
                    )

                # print stats
                if j > 0 and j % 10 == 0:
                    pbar.set_postfix(
                        loss=f"{l_train:.4f}",
                        ratio=get_colored_value(ratio, thresholds=(1.1, 1.3)),
                        counter=counter,
                        val_loss=f"{l_val:.4f}",
                    )

                if counter > cmax and early_stopping:
                    print("Early stopping")
                    self._restore_best_state(best_state, best_state_ema)
                    break
    finally:
        # Runs on normal completion, early-stopping break, and any
        # exception raised out of the loop, so a long-lived manager is
        # never left open (and its writer thread pending) on a crash.
        if intermediate_manager is not None:
            intermediate_manager.close()
            intermediate_manager_ema.close()

    self.model.eval()
    self.ema_model.eval()

    if save_model:
        self.save_model(experiment_id)

    self._wrap_model()

    return loss_array, val_loss_array
```

## Further Help

If you have any questions not covered in this guide or encounter bugs while training your models, please feel free to open an issue on the [GitHub page](https://github.com/aurelio-amerio/GenSBI/issues).