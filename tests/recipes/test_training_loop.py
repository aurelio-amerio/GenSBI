"""Tests for the training loop and checkpointing of the pipelines."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import sys
from pathlib import Path

import grain
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from gensbi.core import FlowMatchingMethod
from gensbi.recipes import JointPipeline
from gensbi.recipes.pipeline import _snapshot_state

sys.path.append(str(Path(__file__).parent))
from mock_models import DropoutConditionalModel, MockJointModel

nsamples = 1000
dim_obs = 2
dim_cond = 7
data = np.asarray(
    jax.random.normal(jax.random.PRNGKey(0), (nsamples, dim_obs + dim_cond, 2))
)


def _make_dataset(samples):
    return grain.MapDataset.source(samples).shuffle(42).repeat().to_iter_dataset().batch(32)


class TrainableJointModel(MockJointModel):
    """``MockJointModel`` with an output that depends on its weights, so they train."""

    def __init__(self):
        super().__init__()
        self.scale = nnx.Param(jnp.ones(1))
        self.shift = nnx.Param(jnp.zeros(1))

    def __call__(self, t, obs, node_ids, condition_mask, guidance=None, edge_mask=None):
        return obs * self.scale[...] + self.shift[...]


def _make_pipeline(tmp_path, **config_overrides):
    """Build a fresh mock ``JointPipeline``.

    ``config_overrides`` are applied on top of the default training config.
    ``checkpoint_dir`` is ``tmp_path / "ckpt"``, which is not created here.
    """
    training_config = JointPipeline.get_default_training_config()
    training_config["checkpoint_dir"] = str(tmp_path / "ckpt")
    training_config.update(config_overrides)

    return JointPipeline(
        model=TrainableJointModel(),
        train_dataset=_make_dataset(data[:800]),
        val_dataset=_make_dataset(data[800:]),
        dim_obs=dim_obs,
        dim_cond=dim_cond,
        method=FlowMatchingMethod(),
        ch_obs=2,
        training_config=training_config,
    )


def test_build_does_not_create_checkpoint_dir(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    assert not (tmp_path / "ckpt").exists()
    pipeline.train(nnx.Rngs(0), nsteps=2, save_model=False)
    assert not (tmp_path / "ckpt").exists()


def test_restore_from_missing_checkpoint_dir_raises(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    with pytest.raises(FileNotFoundError):
        pipeline.restore_model()
    with pytest.raises(FileNotFoundError):
        pipeline.restore_intermediate()
    assert not (tmp_path / "ckpt").exists()


def test_save_model_creates_checkpoint_dir(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    pipeline.train(nnx.Rngs(0), nsteps=2, save_model=True)
    assert (tmp_path / "ckpt" / "ema").is_dir()


def _params(model):
    """NumPy copy of the model's trainable parameters."""
    return jax.tree.map(np.array, nnx.to_pure_dict(nnx.state(model, nnx.Param)))


def _assert_trees_equal(a, b):
    jax.tree.map(np.testing.assert_array_equal, a, b)


def _trees_equal(a, b):
    return all(jax.tree.leaves(jax.tree.map(np.array_equal, a, b)))


def _make_early_stopping_pipeline(tmp_path, early_stopping=True):
    """Pipeline validating at every step, with weights that move visibly per step."""
    return _make_pipeline(
        tmp_path,
        val_every=1,
        early_stopping=early_stopping,
        max_lr=1e-2,
        warmup_steps=1,
        ema_decay=0.9,
    )


def _scripted_validation(pipeline, losses):
    """Make validation return ``losses[i]`` on call ``i`` (the last value repeats).

    Returns two lists, filled during training with the model's and the EMA
    model's parameters at each call.
    """
    recorded, recorded_ema = [], []

    def get_val_step_fn(loss_fn):
        def val_step(model, batch, key):
            loss = losses[min(len(recorded), len(losses) - 1)]
            recorded.append(_params(model))
            recorded_ema.append(_params(pipeline.ema_model))
            return jnp.asarray(loss)

        return val_step

    pipeline.get_val_step_fn = get_val_step_fn
    return recorded, recorded_ema


def test_snapshot_state_is_detached_from_the_live_model(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    before = _params(pipeline.model)
    snap = _snapshot_state(pipeline.model)
    pipeline.train(nnx.Rngs(0), nsteps=3, save_model=False)  # mutates the model in place
    assert not _trees_equal(_params(pipeline.model), before)
    restored = nnx.merge(nnx.graphdef(pipeline.model), snap)
    _assert_trees_equal(_params(restored), before)


def test_snapshot_state_covers_rng_state_and_buffers():
    model = DropoutConditionalModel(0)
    snap = _snapshot_state(model)
    count = int(model.drop.rngs.count[...])
    obs = jnp.ones((4, 2, 2))
    model(jnp.ones(4), obs, None, obs, None)  # advances the dropout stream
    model.scale[...] = model.scale[...] + 1.0
    assert int(model.drop.rngs.count[...]) > count

    restored = nnx.merge(nnx.graphdef(model), snap)
    assert int(restored.drop.rngs.count[...]) == count
    assert float(restored.scale[...]) == 1.0


def test_early_stopping_restores_the_best_weights(tmp_path):
    # call 0 is the pre-training loss; call 1 is the best; then 11 bad ones trip cmax=10
    pipeline = _make_early_stopping_pipeline(tmp_path)
    recorded, recorded_ema = _scripted_validation(pipeline, [1.0, 0.5] + [5.0] * 20)
    pipeline.train(nnx.Rngs(0), nsteps=40, save_model=False)

    assert len(recorded) == 13
    final = _params(pipeline.model)
    _assert_trees_equal(final, recorded[1])
    assert not _trees_equal(final, recorded[-1])

    final_ema = _params(pipeline.ema_model)
    _assert_trees_equal(final_ema, recorded_ema[1])
    assert not _trees_equal(final_ema, recorded_ema[-1])
    assert not _trees_equal(final_ema, final)


def test_early_stopping_without_improvement_restores_the_initial_weights(tmp_path):
    pipeline = _make_early_stopping_pipeline(tmp_path)
    initial = _params(pipeline.model)
    initial_ema = _params(pipeline.ema_model)
    recorded, _ = _scripted_validation(pipeline, [1.0] + [5.0] * 20)
    pipeline.train(nnx.Rngs(0), nsteps=40, save_model=False)

    assert not _trees_equal(recorded[-1], initial)
    _assert_trees_equal(_params(pipeline.model), initial)
    _assert_trees_equal(_params(pipeline.ema_model), initial_ema)


def test_no_early_stopping_keeps_the_last_weights(tmp_path):
    pipeline = _make_early_stopping_pipeline(tmp_path, early_stopping=False)
    recorded, _ = _scripted_validation(pipeline, [1.0, 0.5] + [5.0] * 20)
    pipeline.train(nnx.Rngs(0), nsteps=15, save_model=False)

    assert not _trees_equal(_params(pipeline.model), recorded[1])
    _assert_trees_equal(_params(pipeline.model), recorded[-1])
