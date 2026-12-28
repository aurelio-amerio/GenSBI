# Custom Training

A training is customized by subclassing a pipeline. This page shows what a subclass has to do so that its training can still be [split across jobs](/basics/training.md#splitting-a-training-across-jobs).

## A custom optimizer

Override `_get_optimizer`. Nothing else is needed: a training checkpoint holds the whole optimizer state, whatever it contains.

```python
import optax
from flax import nnx
from gensbi.recipes import ConditionalPipeline


class AdamPipeline(ConditionalPipeline):
    def _get_optimizer(self):
        tx = optax.adam(self.training_config["max_lr"])
        if self.training_config["multistep"] > 1:
            tx = optax.MultiSteps(tx, self.training_config["multistep"])
        return nnx.Optimizer(self.model, tx, wrt=nnx.Param)
```

A checkpoint can only be continued with the kind of optimizer that wrote it.

## A custom `train`

A subclass with its own loop keeps everything that changes during the training in one `TrainState` object, and uses these methods:

- `_init_train_state(rngs, target)` creates the state, with new optimizers. `target` is the number of weight updates of the run.
- `_load_train_state(state, extend_from=None)` fills the state, the model and the training loader in place from the newest readable checkpoint of the current `experiment_id`. If there is none and `extend_from` is given, it loads the training of that `experiment_id` instead, and raises a `ValueError` if that one cannot be extended. It returns `None` if nothing was loaded, else a `LoadedCheckpoint` with the stored bookkeeping (`progress`) and the steps that could not be read (`damaged`).
- `_save_train_state(state, manager)` writes a checkpoint at `state.step`. The manager comes from `open_training_manager`. Set `state.step`, `state.l_train` (the smoothed training loss) and `state.min_val` before you call it.

Your loop has to do these itself:

- move the damaged steps aside with `move_training_steps_aside(checkpoint_dir, experiment_id, loaded.damaged)`, before it opens the manager;
- measure `state.min_val` when it is `None`;
- close the manager (here with a `with` block).

The following loop trains, validates and saves. It always writes training checkpoints, whatever `checkpoint_training` says. It has no early stopping, so it raises a `ValueError` if `early_stopping` is on, which is the default: set it to `False` in the config.

```python
import jax.numpy as jnp
from gensbi.recipes import ConditionalPipeline
from gensbi.recipes.pipeline import ema_step
from gensbi.recipes.training_checkpoint import (
    move_training_steps_aside,
    open_training_manager,
)
from gensbi.sharding import mesh_context


class MyPipeline(ConditionalPipeline):
    def train(self, rngs, nsteps=None):
        if self.training_config["early_stopping"]:
            raise ValueError("this loop has no early stopping: set it to False")
        if nsteps is None:
            nsteps = self.training_config["nsteps"]  # weight updates
        checkpoint_dir = self.training_config["checkpoint_dir"]
        experiment_id = self.training_config["experiment_id"]
        checkpoint_every = self._checkpoint_every()
        multistep = self.training_config["multistep"]
        val_every = self.training_config["val_every"]

        state = self.train_state = self._init_train_state(rngs, nsteps)
        loss_fn = self.get_loss_fn()
        train_step = self.get_train_step_fn(loss_fn)
        val_step = self.get_val_step_fn(loss_fn)
        # the same batch in every job, and checked against the checkpoint
        batch_val = self._get_validation_batch(keep=True)

        loaded = self._load_train_state(state)  # None: start at step 0

        self.model.train()
        self.ema_model.train()
        with mesh_context(self.mesh):
            if state.min_val is None:
                state.min_val = val_step(self.model, batch_val, state.rng_val)

            if state.step < nsteps:
                if loaded is not None:
                    move_training_steps_aside(
                        checkpoint_dir, experiment_id, loaded.damaged
                    )
                with open_training_manager(checkpoint_dir, experiment_id) as manager:
                    for step in range(state.step, nsteps):
                        for _ in range(multistep):
                            batch = self._prepare_batch(
                                next(self.train_dataset_iter), "train"
                            )
                            loss = train_step(
                                self.model, state.optimizer, batch,
                                state.rngs.train_step(),
                            )
                            if state.l_train is None:
                                state.l_train = loss
                            else:
                                state.l_train = 0.99 * state.l_train + 0.01 * loss
                        ema_step(self.ema_model, self.model, state.ema_optimizer)
                        state.step = step + 1

                        if step > 0 and step % val_every == 0:
                            l_val = val_step(self.model, batch_val, state.rng_val)
                            state.min_val = jnp.minimum(state.min_val, l_val)
                            state.loss_array.append(float(state.l_train))
                            state.val_loss_array.append(float(l_val))

                        if state.step == nsteps or (
                            checkpoint_every and state.step % checkpoint_every == 0
                        ):
                            self._save_train_state(state, manager)

        self.model.eval()
        self.ema_model.eval()
        self._wrap_model()  # ready for sampling
        return state.loss_array, state.val_loss_array
```

Call `pipeline.save_model()` after the training to write the final checkpoint.

The other rules of `AbstractPipeline.train` live in that method and do not come with these three: a finished run is not recognised beyond the loop bounds above, a run that stopped early is not kept from training on, an existing final checkpoint is not noticed before the training (`save_model` then warns and keeps the old one), and changed settings are not noticed. Add the ones you need.
