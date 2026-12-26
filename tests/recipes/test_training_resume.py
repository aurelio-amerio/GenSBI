"""Tests for the training state of the pipelines and the checkpoint settings."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import numpy as np
import pytest
from flax import nnx

from gensbi.core import FlowMatchingMethod
from gensbi.recipes import ConditionalPipeline

from tests.recipes.mock_models import DropoutConditionalModel
from tests.recipes.model_test_helpers import (
    dim_cond,
    dim_obs,
    train_dataset_cond,
    val_dataset_cond,
)


def _pipeline(
    tmp_path,
    cls=ConditionalPipeline,
    train_dataset=train_dataset_cond,
    val_dataset=val_dataset_cond,
    **overrides,
):
    """A small fresh pipeline with ``checkpoint_dir`` ``tmp_path / "ckpt"``."""
    cfg = cls.get_default_training_config()
    cfg.update(nsteps=12, val_every=3, warmup_steps=2, early_stopping=False,
               checkpoint_dir=str(tmp_path / "ckpt"))
    cfg.update(overrides)
    return cls(
        DropoutConditionalModel(0),
        train_dataset,
        val_dataset,
        dim_obs,
        dim_cond,
        method=FlowMatchingMethod(),
        ch_obs=2,
        ch_cond=2,
        training_config=cfg,
    )


def _host(leaf):
    """NumPy copy of a state leaf; a random key becomes its raw data."""
    if isinstance(leaf, jax.Array) and jax.numpy.issubdtype(
        leaf.dtype, jax.dtypes.prng_key
    ):
        leaf = jax.random.key_data(leaf)
    return np.array(leaf)


def _trees(pipeline):
    """NumPy copies of everything a training changes."""
    nodes = {
        "model": pipeline.model,
        "ema_model": pipeline.ema_model,
        "optimizer": pipeline.train_state.optimizer,
        "rngs": pipeline.train_state.rngs,
    }
    return {
        name: jax.tree.map(_host, nnx.to_pure_dict(nnx.state(node)))
        for name, node in nodes.items()
    }


def _assert_trees_equal(a, b):
    jax.tree.map(np.testing.assert_array_equal, a, b)


def _steps(folder):
    return sorted(int(d.name) for d in folder.iterdir() if d.name.isdigit())


def test_checkpoint_every_is_an_alias_of_save_every(tmp_path):
    for key in ("save_every", "checkpoint_every"):
        _pipeline(tmp_path / key, **{key: 4}).train(nnx.Rngs(0), save_model=False)
        for folder in ("wip", "wip_ema"):
            assert _steps(tmp_path / key / "ckpt" / folder) == [4, 8]


def test_equal_interval_keys_are_accepted(tmp_path):
    p = _pipeline(tmp_path, save_every=4, checkpoint_every=4)
    assert p._checkpoint_every() == 4


def test_conflicting_interval_keys_raise(tmp_path):
    rngs = nnx.Rngs(0)
    p = _pipeline(tmp_path, save_every=4, checkpoint_every=2)
    with pytest.raises(ValueError, match="checkpoint_every"):
        p.train(rngs, save_model=False)
    assert int(rngs.default.count[...]) == 0  # raised before drawing a key


def test_train_state_after_a_plain_run(tmp_path):
    p = _pipeline(tmp_path)
    assert p.train_state is None
    losses, val_losses = p.train(nnx.Rngs(0), save_model=False)
    s = p.train_state
    assert (s.step, s.target, s.finished, s.stopped_early) == (12, 12, True, False)
    assert int(s.optimizer.step[...]) == 12
    assert s.loss_array is losses and s.val_loss_array is val_losses
    assert set(_trees(p)) == {"model", "ema_model", "optimizer", "rngs"}


def test_two_identical_runs_end_in_identical_states(tmp_path):
    runs = []
    for name in ("a", "b"):
        p = _pipeline(tmp_path / name, multistep=2)
        p.train(nnx.Rngs(0), save_model=False)
        runs.append(_trees(p))
    _assert_trees_equal(*runs)


@pytest.mark.parametrize("nsteps", [20, 12])
def test_train_state_records_early_stopping(tmp_path, nsteps):
    # every validation counts against the patience, so the 11th one, after
    # update 12, exhausts it, also when that is the last update
    p = _pipeline(tmp_path, nsteps=nsteps, val_every=1, early_stopping=True,
                  val_error_ratio=0.0)
    _, val_losses = p.train(nnx.Rngs(0), save_model=False)
    s = p.train_state
    assert (s.step, s.target, s.stopped_early, s.finished) == (12, nsteps, True, True)
    assert s.counter == 11
    assert s.min_val < val_losses[-1]  # the last weights are not the best ones
    for model, best in ((p.model, s.best_state), (p.ema_model, s.best_state_ema)):
        _assert_trees_equal(jax.tree.map(_host, nnx.state(model)),
                            jax.tree.map(_host, best))
