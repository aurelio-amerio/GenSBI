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


def _make_early_stopping_pipeline(tmp_path, early_stopping=True, multistep=1):
    """Pipeline validating at every step, with weights that move visibly per step."""
    return _make_pipeline(
        tmp_path,
        val_every=1,
        early_stopping=early_stopping,
        multistep=multistep,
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


@pytest.mark.parametrize("multistep", [1, 2])
def test_early_stopping_covers_the_last_validation_of_a_run(tmp_path, multistep):
    # 13 weight updates validate 12 times: the 11th bad one is the last
    pipeline = _make_early_stopping_pipeline(tmp_path, multistep=multistep)
    recorded, recorded_ema = _scripted_validation(pipeline, [1.0, 0.5] + [5.0] * 20)
    pipeline.train(nnx.Rngs(0), nsteps=13, save_model=False)

    assert len(recorded) == 13
    _assert_trees_equal(_params(pipeline.model), recorded[1])
    _assert_trees_equal(_params(pipeline.ema_model), recorded_ema[1])


def test_early_stopping_restores_the_callers_model_in_place(tmp_path):
    pipeline = _make_early_stopping_pipeline(tmp_path)
    model, ema_model = pipeline.model, pipeline.ema_model
    recorded, recorded_ema = _scripted_validation(pipeline, [1.0, 0.5] + [5.0] * 20)
    pipeline.train(nnx.Rngs(0), nsteps=40, save_model=False)

    assert pipeline.model is model and pipeline.ema_model is ema_model
    _assert_trees_equal(_params(model), recorded[1])
    _assert_trees_equal(_params(ema_model), recorded_ema[1])


def test_no_snapshots_without_early_stopping(tmp_path, monkeypatch):
    taken = []
    monkeypatch.setattr("gensbi.recipes.pipeline._snapshot_state", taken.append)
    pipeline = _make_early_stopping_pipeline(tmp_path, early_stopping=False)
    _scripted_validation(pipeline, [1.0, 0.5, 0.25])  # validation improves
    pipeline.train(nnx.Rngs(0), nsteps=4, save_model=False)
    assert taken == []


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


# nsteps=20, warm-up of 2, decay from update 10 to update 20
_SCHEDULE_CONFIG = dict(
    nsteps=20, warmup_steps=2, decay_transition=0.5, max_lr=1e-3, min_lr=1e-5
)


@pytest.mark.parametrize("multistep", [1, 2])
def test_lr_schedule_is_laid_out_in_weight_updates(tmp_path, multistep):
    pipeline = _make_pipeline(tmp_path, multistep=multistep, **_SCHEDULE_CONFIG)
    lr = pipeline._get_lr_schedule()
    np.testing.assert_allclose(lr(1), 5.0005e-4, rtol=1e-4)  # half-way through warm-up
    for u in (2, 9, 10):
        np.testing.assert_allclose(lr(u), 1e-3, rtol=1e-6)  # constant until the decay
    np.testing.assert_allclose(lr(15), 5.05e-4, rtol=1e-4)  # cosine mid-point
    np.testing.assert_allclose(lr(20), 1e-5, rtol=1e-4)  # end of training


@pytest.mark.parametrize("multistep", [1, 2])
def test_optimizer_applies_the_schedule_once_per_weight_update(tmp_path, multistep):
    # Under a constant gradient AdamW moves a 1-D parameter (no weight decay) by
    # the learning rate, so each weight update shows the LR it was applied with.
    pipeline = _make_pipeline(tmp_path, multistep=multistep, **_SCHEDULE_CONFIG)
    optimizer = pipeline._get_optimizer()
    grads = jax.tree.map(
        lambda p: jnp.full_like(p, 1e-3),  # small enough not to be clipped
        nnx.state(pipeline.model, nnx.Param),
    )

    applied = []
    for _ in range(20):
        before = float(pipeline.model.shift[...][0])
        for _ in range(multistep):
            optimizer.update(pipeline.model, grads)
        applied.append(before - float(pipeline.model.shift[...][0]))

    lr = pipeline._get_lr_schedule()
    np.testing.assert_allclose(applied, [float(lr(u)) for u in range(20)], rtol=1e-3)


def _spy_optimizers(pipeline):
    """Record the optimizers ``train`` builds.

    Returns two callables giving the optimizer and the EMA optimizer.
    """
    built = {}

    def spy(name):
        build = getattr(pipeline, name)

        def wrapper():
            built[name] = build()
            return built[name]

        setattr(pipeline, name, wrapper)
        return lambda: built[name]

    return spy("_get_optimizer"), spy("_get_ema_optimizer")


@pytest.mark.parametrize("multistep", [1, 2, 3])
def test_train_runs_nsteps_weight_updates(tmp_path, multistep):
    pipeline = _make_pipeline(
        tmp_path, val_every=1, early_stopping=False, multistep=multistep
    )
    opt, ema = _spy_optimizers(pipeline)
    _, val_losses = pipeline.train(nnx.Rngs(0), nsteps=4, save_model=False)

    assert int(opt().step[...]) == 4 * multistep  # loop iterations
    assert int(ema().step[...]) == 4  # one EMA update per weight update
    assert len(val_losses) == 3  # updates 1, 2, 3, whatever multistep is
    if multistep > 1:
        assert int(opt().opt_state.gradient_step[...]) == 4


@pytest.mark.parametrize("multistep", [1, 2])
def test_ema_sees_every_weight_update(tmp_path, multistep):
    # without decay the EMA is a copy of the weights it was last updated from
    pipeline = _make_pipeline(tmp_path, multistep=multistep, ema_decay=0.0)
    pipeline.train(nnx.Rngs(0), nsteps=4, save_model=False)
    _assert_trees_equal(_params(pipeline.ema_model), _params(pipeline.model))


@pytest.mark.parametrize("multistep", [1, 2])
def test_intermediate_checkpoints_are_labelled_by_weight_update(tmp_path, multistep):
    pipeline = _make_pipeline(
        tmp_path, early_stopping=False, multistep=multistep, save_every=2
    )
    pipeline.train(nnx.Rngs(0), nsteps=7, save_model=False)
    wip = tmp_path / "ckpt" / "wip" / "1"
    steps = sorted(int(d.name) for d in wip.iterdir() if d.name.isdigit())
    assert steps == [4, 6]  # max_to_keep=2
    assert pipeline.restore_intermediate() == 6
