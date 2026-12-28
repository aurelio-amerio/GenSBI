"""Tests for the training state of the pipelines and the checkpoint settings."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import shutil
import warnings

import grain
import jax
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from flax import nnx

from gensbi.core import FlowMatchingMethod
from gensbi.recipes import ConditionalPipeline, latest_training_step
from gensbi.recipes.training_checkpoint import (
    COMPARED_KEYS,
    PROGRESS_VERSION,
    read_training_checkpoint,
)

from tests.recipes.mock_models import DropoutConditionalModel
from tests.recipes.model_test_helpers import (
    data,
    dim_cond,
    dim_obs,
    split_obs_cond,
    train_dataset_cond,
    val_dataset_cond,
)
from tests.recipes.test_training_loop import _params, _scripted_validation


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


def _trees(pipeline, optimizer=None):
    """NumPy copies of everything a training changes.

    Without ``checkpoint_training`` the optimizer is not kept: pass it.
    """
    nodes = {
        "model": pipeline.model,
        "ema_model": pipeline.ema_model,
        "optimizer": optimizer or pipeline.train_state.optimizer,
        "rngs": pipeline.train_state.rngs,
    }
    return {
        name: jax.tree.map(_host, nnx.to_pure_dict(nnx.state(node)))
        for name, node in nodes.items()
    }


def _record_optimizers(pipeline):
    """List that receives every optimizer the pipeline builds."""
    built = []
    build = pipeline._get_optimizer

    def recording():
        built.append(build())
        return built[-1]

    pipeline._get_optimizer = recording
    return built


def _assert_trees_equal(a, b):
    jax.tree.map(np.testing.assert_array_equal, a, b)


def _steps(folder):
    return sorted(int(d.name) for d in folder.iterdir() if d.name.isdigit())


def test_checkpoint_every_is_an_alias_of_save_every(tmp_path):
    for key in ("save_every", "checkpoint_every"):
        _pipeline(tmp_path / key, **{key: 4}).train(nnx.Rngs(0), save_model=False)
        for folder in ("wip", "wip_ema"):
            assert _steps(tmp_path / key / "ckpt" / folder / "1") == [4, 8]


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
    p = _pipeline(tmp_path, early_stopping=True)
    assert p.train_state is None
    optimizers = _record_optimizers(p)
    losses, val_losses = p.train(nnx.Rngs(0), save_model=False)
    s = p.train_state
    assert (s.step, s.target, s.finished, s.stopped_early) == (12, 12, True, False)
    assert int(optimizers[0].step[...]) == 12
    assert s.loss_array is losses and s.val_loss_array is val_losses
    # each of these is as large as the model or larger
    assert s.optimizer is None and s.ema_optimizer is None
    assert s.best_state is None and s.best_state_ema is None


def test_train_state_after_an_interrupted_run(tmp_path):
    p = _pipeline(tmp_path, early_stopping=True, train_dataset=_Loader(fail_at=8))
    with pytest.raises(KeyboardInterrupt):
        p.train(nnx.Rngs(0), save_model=False)
    s = p.train_state
    assert (s.step, s.finished) == (7, False)
    assert s.optimizer is None and s.ema_optimizer is None
    assert s.best_state is None and s.best_state_ema is None


def test_two_identical_runs_end_in_identical_states(tmp_path):
    runs = []
    for name in ("a", "b"):
        p = _pipeline(tmp_path / name, multistep=2)
        optimizers = _record_optimizers(p)
        p.train(nnx.Rngs(0), save_model=False)
        runs.append(_trees(p, optimizers[0]))
    _assert_trees_equal(*runs)


@pytest.mark.parametrize("nsteps", [20, 12])
def test_train_state_records_early_stopping(tmp_path, nsteps):
    # every validation counts against the patience, so the 11th one, after
    # update 12, exhausts it, also when that is the last update
    p = _pipeline(tmp_path, nsteps=nsteps, val_every=1, early_stopping=True,
                  val_error_ratio=0.0, checkpoint_training=True)
    _, val_losses = p.train(nnx.Rngs(0), save_model=False)
    s = p.train_state
    assert (s.step, s.target, s.stopped_early, s.finished) == (12, nsteps, True, True)
    assert s.counter == 11
    assert s.min_val < val_losses[-1]  # the last weights are not the best ones
    for model, best in ((p.model, s.best_state), (p.ema_model, s.best_state_ema)):
        _assert_trees_equal(jax.tree.map(_host, nnx.state(model)),
                            jax.tree.map(_host, best))


# ---------------------------------------------------------------------------
# checkpoint_training: save, resume and planned stop
# ---------------------------------------------------------------------------


def _resumable(folder, **kwargs):
    return _pipeline(folder, **{"checkpoint_training": True, **kwargs})


def _train(pipeline, seed=0, **kwargs):
    return pipeline.train(nnx.Rngs(seed), save_model=False, **kwargs)


def _progress(folder, pipeline):
    """Stored bookkeeping of the newest training checkpoint."""
    templates = {"model": nnx.state(pipeline.model)}
    return read_training_checkpoint(folder / "ckpt", 1, templates)[2]


def _gensbi_warnings(record):
    """The ``UserWarning``s in ``record`` that no third-party package gave."""
    return [
        str(w.message)
        for w in record
        if issubclass(w.category, UserWarning) and "site-packages" not in w.filename
    ]


class _Loader:
    """Forward an iterator and its position; optionally fail at one batch."""

    def __init__(self, dataset=train_dataset_cond, fail_at=None):
        self.iterator = iter(dataset)
        self.fail_at = fail_at
        self.drawn = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.drawn += 1
        if self.drawn == self.fail_at:
            raise KeyboardInterrupt("job killed")
        return next(self.iterator)

    def get_state(self):
        return self.iterator.get_state()

    def set_state(self, state):
        self.iterator.set_state(state)


@pytest.mark.parametrize("multistep", [1, 2])
def test_resumed_run_equals_uninterrupted(tmp_path, multistep):
    a = _resumable(tmp_path / "a", multistep=multistep)
    la = _train(a)
    b = _resumable(tmp_path / "b", multistep=multistep)
    _train(b, stop_at=5)
    c = _resumable(tmp_path / "b", multistep=multistep)
    lc = _train(c)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la and c.train_state.step == 12
    assert all(type(value) is float for values in lc for value in values)
    for name in ("l_train", "min_val"):
        ours, theirs = getattr(c.train_state, name), getattr(a.train_state, name)
        assert ours == theirs and ours.dtype == theirs.dtype
    assert c.train_state.counter == a.train_state.counter
    ema_steps = [int(p.train_state.ema_optimizer.step[...]) for p in (c, a)]
    assert ema_steps == [12, 12]
    # only early stopping needs a second copy of the weights
    assert c.train_state.best_state is None and c.train_state.best_state_ema is None


def test_switch_does_not_change_the_result(tmp_path):
    a = _pipeline(tmp_path / "a")
    optimizers = _record_optimizers(a)
    losses, val_losses = _train(a)
    b = _pipeline(tmp_path / "b")
    resumable = _train(b, checkpoint_training=True)  # the argument sets the switch
    _assert_trees_equal(_trees(b), _trees(a, optimizers[0]))
    assert resumable == ([float(x) for x in losses], [float(x) for x in val_losses])
    assert latest_training_step(tmp_path / "b" / "ckpt", 1) == 12


def test_stored_random_keys_win(tmp_path):
    a = _resumable(tmp_path / "a")
    la = _train(a)
    _train(_resumable(tmp_path / "b"), stop_at=5)
    c = _resumable(tmp_path / "b")
    lc = _train(c, seed=99)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la


def test_second_call_on_the_same_pipeline_continues(tmp_path):
    a = _resumable(tmp_path / "a")
    la = _train(a)
    b = _resumable(tmp_path / "b")
    model = b.model
    _train(b, stop_at=5)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        lb = _train(b)
    assert _gensbi_warnings(record) == []
    _assert_trees_equal(_trees(b), _trees(a))
    assert lb == la
    assert b.model is model  # filled in place


def test_kill_between_checkpoints(tmp_path):
    a = _resumable(tmp_path / "a", checkpoint_every=4)
    la = _train(a)
    b = _resumable(
        tmp_path / "b", checkpoint_every=4, train_dataset=_Loader(fail_at=7)
    )
    with pytest.raises(KeyboardInterrupt):
        _train(b)
    assert _steps(tmp_path / "b" / "ckpt" / "training" / "1") == [4]
    c = _resumable(tmp_path / "b", checkpoint_every=4)
    lc = _train(c)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la
    assert _steps(tmp_path / "b" / "ckpt" / "training" / "1") == [8, 12]


def test_progress_content(tmp_path):
    p = _resumable(tmp_path, max_lr=np.float32(1e-3), experiment_id=np.int64(1))
    del p.training_config["val_error_ratio"]
    losses, val_losses = _train(p, stop_at=7)
    progress = _progress(tmp_path, p)
    assert progress["version"] == PROGRESS_VERSION
    assert (progress["step"], progress["target"]) == (7, 12)
    assert progress["stopped_early"] is False
    assert "experiment_id" not in progress  # the folder tells it
    assert progress["extended_from"] is None
    assert progress["loss_array"] == losses and len(losses) == 2
    assert progress["val_loss_array"] == val_losses
    assert set(progress["config"]) == set(COMPARED_KEYS)
    assert progress["config"]["val_error_ratio"] == 1.3
    assert progress["config"]["max_lr"] == pytest.approx(1e-3)
    assert progress["items"] == [
        "ema_model", "ema_optimizer", "model", "optimizer", "rngs",
    ]


def test_planned_stop_writes_no_final_checkpoint(tmp_path):
    p = _resumable(tmp_path)
    p.train(nnx.Rngs(0), stop_at=5)
    assert (tmp_path / "ckpt" / "training" / "1" / "5").is_dir()
    assert not (tmp_path / "ckpt" / "1").exists()
    assert p.train_state.step == 5 and p.train_state.finished is False
    samples = p.sample(jax.random.PRNGKey(0), np.ones((1, dim_cond, 2)), nsamples=3)
    assert samples.shape == (3, dim_obs, 2)

    p.train(nnx.Rngs(0))
    assert p.train_state.finished is True
    assert (tmp_path / "ckpt" / "1").is_dir()


def test_stop_at_errors(tmp_path):
    rngs = nnx.Rngs(0)
    loader = _Loader()
    off = _pipeline(tmp_path, train_dataset=loader)
    with pytest.raises(ValueError, match="checkpoint_training"):
        off.train(rngs, stop_at=5)
    on = _resumable(tmp_path, train_dataset=loader)
    for stop_at in (0, 12):
        with pytest.raises(ValueError, match="stop_at"):
            on.train(rngs, stop_at=stop_at)
    # raised before anything was drawn or written
    assert int(rngs.default.count[...]) == 0 and loader.drawn == 0
    assert not (tmp_path / "ckpt").exists()

    _train(on, stop_at=5)
    with pytest.raises(ValueError, match="stop_at=3"):
        _train(_resumable(tmp_path), stop_at=3)
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [5]


def test_stop_at_the_step_reached_trains_nothing(tmp_path):
    b = _resumable(tmp_path)
    lb = _train(b, stop_at=5)
    c = _resumable(tmp_path)
    lc = c.train(nnx.Rngs(0), stop_at=5)
    _assert_trees_equal(_trees(c), _trees(b))
    assert lc == lb and c.train_state.step == 5
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [5]
    assert not (tmp_path / "ckpt" / "1").exists()


def test_stop_on_a_checkpoint_multiple(tmp_path):
    _train(_resumable(tmp_path, checkpoint_every=5), stop_at=5)
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [5]


def test_without_checkpoint_every_only_the_end_is_written(tmp_path):
    _train(_resumable(tmp_path))
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [12]


def test_early_stop_is_written_and_final(tmp_path):
    # as in test_train_state_records_early_stopping, the patience ends at update 12
    config = dict(nsteps=20, val_every=1, early_stopping=True, val_error_ratio=0.0)
    p = _resumable(tmp_path, **config)
    losses = _train(p)
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [12]
    assert _progress(tmp_path, p)["stopped_early"] is True

    again = _resumable(tmp_path, **config)
    assert _train(again) == losses
    assert again.train_state.finished and again.train_state.step == 12
    _assert_trees_equal(_trees(again), _trees(p))


def test_switch_off_is_unchanged(tmp_path):
    _train(_pipeline(tmp_path, save_every=4))
    assert _steps(tmp_path / "ckpt" / "wip" / "1") == [4, 8]
    assert _steps(tmp_path / "ckpt" / "wip_ema" / "1") == [4, 8]
    assert not (tmp_path / "ckpt" / "training").exists()


def test_switch_off_refuses_a_resumable_folder(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    rngs = nnx.Rngs(0)
    with pytest.raises(ValueError, match="checkpoint_training") as error:
        _pipeline(tmp_path).train(rngs)
    assert str(tmp_path / "ckpt" / "training" / "1") in str(error.value)
    assert "checkpoint_dir" in str(error.value)
    assert int(rngs.default.count[...]) == 0


def test_wip_checkpoints_are_left_alone(tmp_path, capsys):
    _train(_pipeline(tmp_path, save_every=4))
    capsys.readouterr()
    _train(_resumable(tmp_path, save_every=4), stop_at=5)
    assert "cannot be continued" in capsys.readouterr().out
    assert _steps(tmp_path / "ckpt" / "wip" / "1") == [4, 8]
    _train(_resumable(tmp_path, save_every=4))
    out = capsys.readouterr().out
    assert "cannot be continued" not in out and "step 5" in out


def test_non_finite_loss_writes_no_checkpoint(tmp_path):
    p = _resumable(tmp_path, checkpoint_every=2)
    get_train_step_fn = p.get_train_step_fn
    updates = []

    def diverging(loss_fn):
        train_step = get_train_step_fn(loss_fn)

        def step(*args):
            updates.append(1)
            return train_step(*args) * (np.nan if len(updates) >= 5 else 1.0)

        return step

    p.get_train_step_fn = diverging
    with pytest.raises(RuntimeError, match="step 6") as error:
        _train(p)
    folder = tmp_path / "ckpt" / "training" / "1"
    assert str(folder) in str(error.value)
    assert "learning rate" in str(error.value) and "again" in str(error.value)
    assert _steps(folder) == [2, 4]


def test_changed_validation_batch_warns(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    c = _resumable(tmp_path, val_dataset=train_dataset_cond)
    with pytest.warns(UserWarning, match="validation batch"):
        _train(c)
    assert c.train_state.step == 12


def test_loader_without_state_still_resumes(tmp_path):
    def batches():
        yield from train_dataset_cond

    b = _resumable(tmp_path, train_dataset=batches())
    _train(b, stop_at=5)
    assert "loader_state" not in _progress(tmp_path, b)
    c = _resumable(tmp_path, train_dataset=batches())
    _train(c)
    assert c.train_state.step == 12


class _Split(grain.transforms.Map):
    def map(self, batch):
        return split_obs_cond(batch)


def _data_loader():
    """A grain ``DataLoader``, whose iterator gives its position as bytes."""
    source = np.array(data)[:800]
    return grain.DataLoader(
        data_source=source,
        sampler=grain.samplers.IndexSampler(
            len(source), shuffle=True, seed=0, shard_options=grain.sharding.NoSharding()
        ),
        operations=[grain.transforms.Batch(32, drop_remainder=True), _Split()],
    )


def test_resume_with_a_position_in_bytes(tmp_path):
    assert isinstance(iter(_data_loader()).get_state(), bytes)
    a = _resumable(tmp_path / "a", train_dataset=_data_loader())
    la = _train(a)
    _train(_resumable(tmp_path / "b", train_dataset=_data_loader()), stop_at=5)
    c = _resumable(tmp_path / "b", train_dataset=_data_loader())
    lc = _train(c)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la


def test_loader_position_that_cannot_be_stored_warns_once(tmp_path):
    loader = _Loader()
    loader.get_state = lambda: {"position": object()}
    p = _resumable(tmp_path, checkpoint_every=2, train_dataset=loader)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _train(p)
    messages = _gensbi_warnings(record)
    assert len(messages) == 1 and "position" in messages[0]
    assert p.train_state.step == 12
    assert "loader_state" not in _progress(tmp_path, p)


def _finite_dataset(nsamples):
    """Batches of the first ``nsamples`` samples, in order and not repeated."""
    return (
        grain.MapDataset.source(np.array(data)[:nsamples])
        .to_iter_dataset()
        .batch(32)
        .map(split_obs_cond)
    )


def test_loader_position_out_of_range_warns_and_continues(tmp_path):
    _train(_resumable(tmp_path, train_dataset=_finite_dataset(800)), stop_at=10)
    # 8 batches: the stored position is past the end, and grain moves the
    # iterator there before it finds out
    dataset = _finite_dataset(256)
    c = _resumable(tmp_path, train_dataset=dataset)
    with pytest.warns(UserWarning, match="position .* could not be set"):
        _train(c)
    assert c.train_state.step == 12
    # the two remaining updates took the first two batches of the loader as given
    expected = iter(dataset)
    next(expected), next(expected)
    assert c.train_dataset_iter.get_state() == expected.get_state()


def test_loader_left_in_an_unknown_position_raises(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)

    def refuse(state):
        raise ValueError("another dataset")

    loader = _Loader()
    loader.set_state = refuse
    with pytest.raises(RuntimeError, match="another dataset"):
        _train(_resumable(tmp_path, train_dataset=loader))
    assert loader.drawn == 0
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [5]


def test_stored_position_without_a_loader_that_takes_it_warns(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    c = _resumable(tmp_path, train_dataset=(batch for batch in train_dataset_cond))
    with pytest.warns(UserWarning, match="position .* could not be set .*get_state"):
        _train(c)
    assert c.train_state.step == 12


class _MomentumPipeline(ConditionalPipeline):
    def _get_optimizer(self):
        return nnx.Optimizer(self.model, optax.sgd(1e-2, momentum=0.9), wrt=nnx.Param)


def test_subclass_with_its_own_optimizer_resumes(tmp_path):
    a = _resumable(tmp_path / "a", cls=_MomentumPipeline)
    la = _train(a)
    _train(_resumable(tmp_path / "b", cls=_MomentumPipeline), stop_at=5)
    c = _resumable(tmp_path / "b", cls=_MomentumPipeline)
    lc = _train(c)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la


# ---------------------------------------------------------------------------
# finished runs, extension, changed config
# ---------------------------------------------------------------------------


def _weights(model):
    return jax.tree.map(_host, nnx.to_pure_dict(nnx.state(model)))


def _forbid_save_model(pipeline):
    def save_model(experiment_id=None):
        raise AssertionError("save_model was called")

    pipeline.save_model = save_model


def test_finished_run_is_not_trained_again(tmp_path, capsys):
    a = _resumable(tmp_path)
    la = a.train(nnx.Rngs(0))
    capsys.readouterr()

    b = _resumable(tmp_path)
    _forbid_save_model(b)  # the final checkpoint is there
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        lb = b.train(nnx.Rngs(0))
    assert _gensbi_warnings(record) == []
    out = capsys.readouterr().out
    assert "reached its target of 12" in out
    assert "existing final checkpoint of experiment_id=1 is kept" in out
    assert lb == la and b.train_state.step == 12
    assert int(b.train_state.optimizer.step[...]) == 12
    _assert_trees_equal(_trees(b), _trees(a))
    assert (tmp_path / "ckpt" / "1").is_dir()
    samples = b.sample(jax.random.PRNGKey(0), np.ones((1, dim_cond, 2)), nsamples=3)
    assert samples.shape == (3, dim_obs, 2)


def test_finished_run_saves_through_save_model(tmp_path):
    _train(_resumable(tmp_path))
    p = _resumable(tmp_path)
    saved = []
    p.save_model = saved.append  # as a subclass that saves more
    p.train(nnx.Rngs(0))
    assert saved == [1]


@pytest.mark.parametrize("missing", ["1", "ema/1"])
def test_finished_run_writes_a_missing_final_checkpoint(tmp_path, missing):
    # a job may be killed before the final checkpoint, or between its two halves
    a = _resumable(tmp_path)
    a.train(nnx.Rngs(0))
    shutil.rmtree(tmp_path / "ckpt" / missing)
    _train(_resumable(tmp_path))  # save_model=False leaves it missing
    assert not (tmp_path / "ckpt" / missing).exists()
    other = tmp_path / "ckpt" / ({"1": "ema/1", "ema/1": "1"}[missing])
    before = _files(other)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _resumable(tmp_path).train(nnx.Rngs(0))
    assert _gensbi_warnings(record) == [] and _files(other) == before
    restored = _pipeline(tmp_path)
    restored.restore_model()
    _assert_trees_equal(_weights(restored.model), _weights(a.model))
    _assert_trees_equal(_weights(restored.ema_model), _weights(a.ema_model))


def _assert_half_is_left_alone(folder, **config):
    """A finished run with one half of a final checkpoint warns and adds nothing."""
    before = _files(folder / "ckpt")
    p = _resumable(folder, **config)
    _, messages = _record(p.train, nnx.Rngs(0))
    assert len(messages) == 1 and "already holds a final checkpoint" in messages[0]
    assert _files(folder / "ckpt") == before


@pytest.mark.parametrize("missing", ["1", "ema/1"])
def test_half_a_final_checkpoint_of_other_weights_is_not_completed(tmp_path, missing):
    _resumable(tmp_path).train(nnx.Rngs(0))
    shutil.rmtree(tmp_path / "ckpt" / missing)
    with pytest.warns(UserWarning, match="nsteps: 12 -> 16"):
        _train(_resumable(tmp_path, nsteps=16))
    _assert_half_is_left_alone(tmp_path, nsteps=16)


@pytest.mark.parametrize("problem", ["unreadable", "structure"])
def test_half_a_final_checkpoint_that_cannot_be_compared_is_left(tmp_path, problem):
    if problem == "structure":
        other = _pipeline(tmp_path)
        other.model = other.ema_model = DropoutConditionalModel(0, width=4)
        other.save_model()
        _train(_resumable(tmp_path))
    else:
        _resumable(tmp_path).train(nnx.Rngs(0))
        shutil.rmtree(tmp_path / "ckpt" / "1" / "state")
    shutil.rmtree(tmp_path / "ckpt" / "ema" / "1")
    _assert_half_is_left_alone(tmp_path)


def test_random_state_does_not_count_when_a_final_checkpoint_is_completed(tmp_path):
    a = _resumable(tmp_path)
    a.train(nnx.Rngs(0))
    shutil.rmtree(tmp_path / "ckpt" / "ema" / "1")
    # validates the loaded weights once, which moves the dropout counter
    p = _resumable(tmp_path, early_stopping=True)
    _, messages = _record(p.train, nnx.Rngs(0))
    assert len(messages) == 1 and "early_stopping" in messages[0]
    _assert_weights_differ(_weights(p.model), _weights(a.model))
    restored = _pipeline(tmp_path)
    restored.restore_model()
    _assert_trees_equal(_params(restored.ema_model), _params(a.ema_model))


def test_finished_run_past_its_target_logs_both_numbers(tmp_path, capsys):
    _train(_resumable(tmp_path))
    capsys.readouterr()
    p = _resumable(tmp_path)
    _train(p, nsteps=6)
    assert p.train_state.step == 12
    out = capsys.readouterr().out
    assert "12 weight updates are done" in out and "target of 6" in out


def test_blocked_final_checkpoint_leaves_the_pipeline_in_eval_mode(tmp_path):
    p = _resumable(tmp_path)
    p.train(nnx.Rngs(0))
    with pytest.raises(ValueError, match="new experiment_id with extend_from=1"):
        p.train(nnx.Rngs(0), nsteps=16)
    assert p.model.drop.deterministic and p.ema_model.drop.deterministic


def test_changed_nsteps_warns_and_continues(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    c = _resumable(tmp_path, nsteps=16)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _train(c)
    messages = _gensbi_warnings(record)
    assert len(messages) == 1
    assert "target: 12 -> 16" in messages[0] and "nsteps: 12 -> 16" in messages[0]
    assert "max_lr" not in messages[0]
    assert c.train_state.step == 16


def test_no_changed_config_warning_when_nothing_is_trained(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _train(_resumable(tmp_path, max_lr=0.5), stop_at=5)
    assert _gensbi_warnings(record) == []


@pytest.mark.parametrize("nsteps", [20, 12])
def test_run_that_stopped_early_stays_finished(tmp_path, capsys, nsteps):
    # the patience ends at update 12, also when that is the last one
    config = dict(val_every=1, early_stopping=True, val_error_ratio=0.0)
    a = _resumable(tmp_path, nsteps=nsteps, **config)
    losses = _train(a)
    capsys.readouterr()

    p = _resumable(tmp_path, nsteps=30, **config)
    validated, _ = _scripted_validation(p, [0.1])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        assert _train(p) == losses
    assert _gensbi_warnings(record) == []
    out = capsys.readouterr().out
    assert "stopped early" in out and "larger nsteps does not continue it" in out
    assert p.train_state.step == 12 and p.train_state.finished and validated == []
    _assert_trees_equal(_trees(p), _trees(a))  # the best weights, not the last
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [12]


def test_changed_settings_on_a_finished_run_warn(tmp_path):
    a = _resumable(tmp_path)
    a.train(nnx.Rngs(0))
    p = _resumable(tmp_path, max_lr=5e-3, val_every=2, nsteps=6)
    with pytest.warns(UserWarning, match="nothing is trained") as record:
        p.train(nnx.Rngs(0))
    messages = _gensbi_warnings(record)
    assert len(messages) == 1 and "no effect" in messages[0]
    assert "max_lr: 0.0001 -> 0.005" in messages[0] and "val_every: 3 -> 2" in messages[0]
    assert "nsteps" not in messages[0] and "target" not in messages[0]
    _assert_trees_equal(_trees(p), _trees(a))


def _rename_final_checkpoint(folder):
    for parent in (folder / "ckpt", folder / "ckpt" / "ema"):
        (parent / "1").rename(parent / "old_1")


def test_folders_with_a_number_in_their_name_are_not_final_checkpoints(tmp_path):
    (tmp_path / "ckpt" / "plots_2026").mkdir(parents=True)
    _resumable(tmp_path).train(nnx.Rngs(0))
    assert _steps(tmp_path / "ckpt") == [1]

    _rename_final_checkpoint(tmp_path)
    _resumable(tmp_path).train(nnx.Rngs(0))  # finished: writes the missing one
    for folder in ("ckpt", "ckpt/ema"):
        assert _steps(tmp_path / folder) == [1]
        shutil.rmtree(tmp_path / folder / "1")

    c = _resumable(tmp_path, nsteps=16)
    with pytest.warns(UserWarning, match="nsteps: 12 -> 16"):
        c.train(nnx.Rngs(0))  # old_1 does not block an extension
    assert c.train_state.step == 16
    restored = _pipeline(tmp_path)
    restored.restore_model(1)
    _assert_trees_equal(_weights(restored.model), _weights(c.model))


def test_nsteps_argument_sets_the_target(tmp_path):
    a = _resumable(tmp_path)
    a.train(nnx.Rngs(0), nsteps=6)
    assert a.train_state.step == 6 and a.train_state.finished
    assert (tmp_path / "ckpt" / "1").is_dir()

    b = _resumable(tmp_path, experiment_id=2)
    with pytest.warns(UserWarning, match=r"target: 6 -> 12"):
        b.train(nnx.Rngs(0), extend_from=1)
    assert b.train_state.step == 12
    assert (tmp_path / "ckpt" / "2").is_dir()


def test_changed_optimizer_structure_raises_and_keeps_checkpoints(tmp_path):
    _train(_resumable(tmp_path, checkpoint_every=2, multistep=1), stop_at=4)
    with pytest.raises(ValueError, match="restore_intermediate"):
        _train(_resumable(tmp_path, checkpoint_every=2, multistep=2))
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [2, 4]


@pytest.mark.parametrize("saved, current", [((), ("extra",)), (("extra",), ())])
def test_changed_rngs_streams_raise_and_keep_checkpoints(tmp_path, saved, current):
    def rngs(streams):
        return nnx.Rngs(0, **{name: 1 for name in streams})

    p = _resumable(tmp_path, checkpoint_every=2)
    p.train(rngs(saved), save_model=False, stop_at=4)
    with pytest.raises(ValueError, match="rngs"):
        _resumable(tmp_path).train(rngs(current), save_model=False)
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [2, 4]
    assert not (tmp_path / "ckpt" / "training_damaged").exists()


def test_newer_progress_version_raises(tmp_path, monkeypatch, capsys):
    _train(_resumable(tmp_path), stop_at=3)
    with monkeypatch.context() as patch:
        patch.setattr(
            "gensbi.recipes.pipeline.PROGRESS_VERSION", PROGRESS_VERSION + 1
        )
        _train(_resumable(tmp_path), stop_at=5)
    capsys.readouterr()
    with pytest.raises(ValueError, match=f"version {PROGRESS_VERSION + 1}"):
        _train(_resumable(tmp_path))
    assert "could not read" not in capsys.readouterr().out
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [3, 5]


def test_start_without_a_checkpoint_is_logged(tmp_path, capsys):
    _train(_resumable(tmp_path), stop_at=5)
    out = capsys.readouterr().out
    assert str(tmp_path / "ckpt" / "training" / "1") in out
    assert "starts at step 0" in out


# ---------------------------------------------------------------------------
# one chain per experiment_id, extend_from
# ---------------------------------------------------------------------------


def _record(function, *args, **kwargs):
    """Result of the call and the ``UserWarning``s GenSBI gave in it."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = function(*args, **kwargs)
    return result, _gensbi_warnings(record)


def test_two_experiments_take_turns_in_one_folder(tmp_path):
    configs = {1: {}, 2: dict(max_lr=5e-3, nsteps=8)}

    def make(folder, experiment_id):
        return _resumable(folder, experiment_id=experiment_id, checkpoint_every=2,
                          **configs[experiment_id])

    alone, losses = {}, {}
    for i in (1, 2):
        alone[i] = make(tmp_path / f"alone{i}", i)
        losses[i] = alone[i].train(nnx.Rngs(i))

    folder = tmp_path / "shared"
    make(folder, 1).train(nnx.Rngs(1), stop_at=5)
    second = make(folder, 2)
    assert _record(second.train, nnx.Rngs(2)) == (losses[2], [])
    first = make(folder, 1)
    assert _record(first.train, nnx.Rngs(7)) == (losses[1], [])

    for i, ours in ((1, first), (2, second)):
        _assert_trees_equal(_trees(ours), _trees(alone[i]))
        restored = _pipeline(folder)
        restored.restore_model(i)
        _assert_trees_equal(_model_weights(restored), _model_weights(alone[i]))
    _assert_weights_differ(_weights(first.model), _weights(second.model))
    assert _steps(folder / "ckpt" / "training" / "1") == [10, 12]
    assert _steps(folder / "ckpt" / "training" / "2") == [6, 8]


def test_switch_off_is_refused_only_for_the_chain_of_this_id(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    before = _files(tmp_path / "ckpt" / "training")
    p = _pipeline(tmp_path, experiment_id=2)
    p.train(nnx.Rngs(0))
    assert p.train_state.step == 12 and _steps(tmp_path / "ckpt") == [2]
    assert _files(tmp_path / "ckpt" / "training") == before


def _extended_reference(folder):
    """A run of 12 weight updates continued to 16 in its own chain."""
    _train(_resumable(folder))
    p = _resumable(folder, nsteps=16)
    with pytest.warns(UserWarning, match="nsteps: 12 -> 16"):
        losses = _train(p)
    return p, losses


def _extension(folder, **overrides):
    return _resumable(
        folder, **{"experiment_id": 2, "nsteps": 16, "checkpoint_every": 2, **overrides}
    )


def test_extension_writes_a_new_chain_and_changes_nothing_of_the_old(tmp_path, capsys):
    reference, losses = _extended_reference(tmp_path / "a")
    a = _resumable(tmp_path / "b")
    a.train(nnx.Rngs(0))
    ckpt = tmp_path / "b" / "ckpt"
    old = [ckpt / "training" / "1", ckpt / "1", ckpt / "ema" / "1"]
    before = [_files(folder) for folder in old]

    b = _extension(tmp_path / "b")
    result, messages = _record(b.train, nnx.Rngs(5), extend_from=1)
    assert result == losses
    assert len(messages) == 1 and "nsteps: 12 -> 16" in messages[0]
    _assert_trees_equal(_trees(b), _trees(reference))
    assert [_files(folder) for folder in old] == before
    assert _steps(ckpt / "training" / "2") == [14, 16]
    assert "experiment_id=1" in capsys.readouterr().out
    for i, trained in ((1, a), (2, b)):
        restored = _pipeline(tmp_path / "b")
        restored.restore_model(i)
        _assert_trees_equal(_model_weights(restored), _model_weights(trained))

    # the same script again: finished
    again = _extension(tmp_path / "b")
    _forbid_save_model(again)
    assert _record(again.train, nnx.Rngs(5), extend_from=1) == (losses, [])
    assert "extend_from=1 is ignored" in capsys.readouterr().out


@pytest.mark.parametrize("fail_at, written", [(2, []), (4, [14])])
def test_killed_extension_is_continued_by_the_same_script(
    tmp_path, capsys, fail_at, written
):
    reference, losses = _extended_reference(tmp_path / "a")
    _resumable(tmp_path / "b").train(nnx.Rngs(0))
    chain = tmp_path / "b" / "ckpt" / "training" / "2"
    before = _files(chain.parent / "1")

    killed = _extension(tmp_path / "b", train_dataset=_Loader(fail_at=fail_at))
    with pytest.raises(KeyboardInterrupt), pytest.warns(UserWarning, match="nsteps"):
        killed.train(nnx.Rngs(0), extend_from=1)
    assert _steps(chain) == written
    capsys.readouterr()

    b = _extension(tmp_path / "b")
    result, messages = _record(b.train, nnx.Rngs(0), extend_from=1)
    assert result == losses
    _assert_trees_equal(_trees(b), _trees(reference))
    # compared with the chain that was loaded
    assert len(messages) == (0 if written else 1)
    assert ("extend_from=1 is ignored" in capsys.readouterr().out) is bool(written)
    assert _steps(chain) == [14, 16] and _files(chain.parent / "1") == before
    assert (tmp_path / "b" / "ckpt" / "2").is_dir()


def test_unfinished_training_can_be_branched(tmp_path):
    a = _resumable(tmp_path / "a")
    la = _train(a)
    _train(_resumable(tmp_path / "b"), stop_at=5)
    branch = _resumable(tmp_path / "b", experiment_id=2)
    assert _record(_train, branch, extend_from=1) == (la, [])
    _assert_trees_equal(_trees(branch), _trees(a))
    first = _resumable(tmp_path / "b")
    assert _train(first) == la  # the first one goes on as well
    _assert_trees_equal(_trees(first), _trees(a))


@pytest.mark.parametrize(
    "case, overrides, words",
    [
        ("off", dict(checkpoint_training=False), ["checkpoint_training"]),
        ("own id", dict(experiment_id=1), ["extend_from=1", "own"]),
        ("no chain", dict(extend_from=7), ["experiment_id=7", "no training checkpoint", "oad its weights", "new training"]),
        ("reached", dict(nsteps=10), ["12 weight updates", "10", "raise nsteps"]),
        ("early stop", {}, ["stopped early", "load its weights", "new training"]),
    ],
)
def test_extend_from_errors(tmp_path, case, overrides, words):
    early = dict(val_every=1, early_stopping=True, val_error_ratio=0.0, nsteps=20)
    _train(_resumable(tmp_path, **(early if case == "early stop" else {})))
    assert _steps(tmp_path / "ckpt" / "training" / "1") == [12]
    before = _files(tmp_path)

    overrides = dict(overrides)
    extend_from = overrides.pop("extend_from", 1)
    loader = _Loader()
    p = _extension(tmp_path, train_dataset=loader, **{"nsteps": 30, **overrides})
    weights = _model_weights(p)
    with pytest.raises(ValueError) as error:
        p.train(nnx.Rngs(0), extend_from=extend_from)
    for word in words:
        assert word in str(error.value)
    assert _files(tmp_path) == before
    # nor is anything loaded, which a later call would start from
    assert loader.drawn == 0
    _assert_trees_equal(_model_weights(p), weights)


def test_chain_keeps_where_it_was_extended_from(tmp_path):
    _train(_resumable(tmp_path))
    b = _extension(tmp_path, experiment_id=np.int64(2))
    _record(_train, b, extend_from=np.int64(1), stop_at=14)
    _train(_extension(tmp_path))  # without the argument
    templates = {"model": nnx.state(b.model)}
    for step in (14, 16):
        progress = read_training_checkpoint(tmp_path / "ckpt", 2, templates, step=step)[2]
        assert progress["extended_from"] == 1


def test_extend_from_that_the_chain_did_not_start_from_warns(tmp_path, capsys):
    _train(_resumable(tmp_path))
    _train(_resumable(tmp_path, experiment_id=2), seed=5, stop_at=5)
    reference = _resumable(tmp_path / "alone")
    losses = _train(reference, seed=5)
    capsys.readouterr()
    p = _resumable(tmp_path, experiment_id=2)
    result, messages = _record(_train, p, extend_from=1)
    assert result == losses  # its own training goes on
    assert len(messages) == 1
    assert "did not start from" in messages[0] and "another experiment_id" in messages[0]
    assert "is ignored" not in capsys.readouterr().out


def test_existing_final_checkpoint_stops_an_extension_before_loading(tmp_path):
    _train(_resumable(tmp_path))
    _pipeline(tmp_path).save_model(2)
    p = _extension(tmp_path)
    weights = _model_weights(p)
    rngs = nnx.Rngs(0)
    with pytest.raises(ValueError, match="experiment_id=2"):
        p.train(rngs, extend_from=1)
    _assert_trees_equal(_model_weights(p), weights)
    assert int(rngs.default.count[...]) == 0


def test_extend_from_reads_past_an_unreadable_checkpoint(tmp_path):
    a = _resumable(tmp_path / "a", checkpoint_every=4)
    _train(a)
    _train(_resumable(tmp_path / "b", checkpoint_every=4))
    chain = tmp_path / "b" / "ckpt" / "training" / "1"
    assert _steps(chain) == [8, 12]
    shutil.rmtree(chain / "12" / "optimizer")
    before = _files(chain)

    b = _resumable(tmp_path / "b", experiment_id=2)
    _, messages = _record(_train, b, extend_from=1)
    assert len(messages) == 1
    assert "[12]" in messages[0] and "step 8" in messages[0]
    _assert_trees_equal(_trees(b), _trees(a))
    assert _files(chain) == before
    assert not (tmp_path / "b" / "ckpt" / "training_damaged").exists()


# ---------------------------------------------------------------------------
# final checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("left", ["both", "model", "ema"])
def test_existing_final_checkpoint_refuses_the_training_of_its_id(tmp_path, left):
    _resumable(tmp_path).save_model(experiment_id=1)
    if left != "both":  # an old one removed by hand, but only one half
        shutil.rmtree(tmp_path / "ckpt" / {"model": "ema/1", "ema": "1"}[left])
    loader = _Loader()
    p = _resumable(tmp_path, train_dataset=loader)
    with pytest.raises(ValueError, match="experiment_id=1") as error:
        p.train(nnx.Rngs(0))
    for way_out in ("new experiment_id", "save_model=False", "remove", "load its weights"):
        assert way_out in str(error.value)
    assert "extend_from" not in str(error.value)  # there is no chain to extend
    assert loader.drawn == 0
    assert not (tmp_path / "ckpt" / "training").exists()
    # without a final checkpoint to write, there is nothing in the way
    p.train(nnx.Rngs(0), save_model=False)
    assert p.train_state.step == 12


def test_higher_final_checkpoint_does_not_block_a_lower_id(tmp_path):
    high = _pipeline(tmp_path)
    high.model = DropoutConditionalModel(1)
    high.save_model(experiment_id=5)
    p = _resumable(tmp_path)
    assert _record(p.train, nnx.Rngs(0))[1] == []
    for experiment_id, saved in ((1, p), (5, high)):
        restored = _pipeline(tmp_path)
        restored.restore_model(experiment_id)
        _assert_trees_equal(_model_weights(restored), _model_weights(saved))


@pytest.mark.parametrize("left", ["both", "model", "ema"])
def test_save_model_keeps_an_existing_final_checkpoint(tmp_path, capsys, left):
    _pipeline(tmp_path).save_model()
    assert "Saved model" in capsys.readouterr().out
    if left != "both":
        shutil.rmtree(tmp_path / "ckpt" / {"model": "ema/1", "ema": "1"}[left])
    before = _files(tmp_path)
    p = _pipeline(tmp_path)
    p.model = DropoutConditionalModel(1)
    _, messages = _record(p.save_model)
    assert len(messages) == 1 and "experiment_id=1" in messages[0]
    assert "another experiment_id" in messages[0] and "remove" in messages[0]
    assert "Saved model" not in capsys.readouterr().out
    assert _files(tmp_path) == before


def test_switch_off_warns_about_an_existing_final_checkpoint_first(tmp_path):
    _pipeline(tmp_path).train(nnx.Rngs(0))
    before = _files(tmp_path)
    killed = _pipeline(tmp_path, train_dataset=_Loader(fail_at=1))
    with pytest.warns(UserWarning, match="experiment_id=1.*will not be saved"):
        with pytest.raises(KeyboardInterrupt):
            killed.train(nnx.Rngs(0))

    p = _pipeline(tmp_path)
    _, messages = _record(p.train, nnx.Rngs(1))
    assert p.train_state.step == 12 and _files(tmp_path) == before
    assert len(messages) == 2  # before the training and at its end
    assert _record(_train, _pipeline(tmp_path))[1] == []  # save_model=False


# ---------------------------------------------------------------------------
# early stopping across a resume, damaged checkpoints
# ---------------------------------------------------------------------------

# A validation after every update from the 2nd on, and weights that move visibly.
_EARLY_STOPPING = dict(nsteps=40, val_every=1, early_stopping=True, max_lr=1e-2)

# Best at the 2nd call: one before the training and one after update 2.
_LOSSES = [1.0, 0.5] + [5.0] * 20


def _stop_at_4(folder, **overrides):
    """Train 4 updates, which take the first 4 of ``_LOSSES``."""
    p = _resumable(folder, **{**_EARLY_STOPPING, **overrides})
    recorded, recorded_ema = _scripted_validation(p, _LOSSES[:4])
    _train(p, stop_at=4)
    assert len(recorded) == 4
    return p, recorded, recorded_ema


def test_early_stop_after_a_resume_returns_the_best_weights(tmp_path):
    a = _resumable(tmp_path / "a", **_EARLY_STOPPING)
    _scripted_validation(a, _LOSSES)
    la = _train(a)

    _, recorded, recorded_ema = _stop_at_4(tmp_path / "b")
    c = _resumable(tmp_path / "b", **_EARLY_STOPPING)
    _scripted_validation(c, _LOSSES[4:])  # a resumed run has no validation before it
    lc = _train(c)

    assert c.train_state.stopped_early and c.train_state.step == a.train_state.step == 13
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la
    _assert_trees_equal(_params(c.model), recorded[1])
    _assert_trees_equal(_params(c.ema_model), recorded_ema[1])


@pytest.mark.parametrize("early_stopping", [True, False])
def test_best_weights_are_stored_only_with_early_stopping(tmp_path, early_stopping):
    _train(_resumable(tmp_path, early_stopping=early_stopping), stop_at=5)
    for name in ("best_model", "best_ema_model"):
        item = tmp_path / "ckpt" / "training" / "1" / "5" / name
        assert item.exists() is early_stopping


def test_early_stopping_switched_on_starts_from_the_weights_at_the_resume(tmp_path):
    b, _, _ = _stop_at_4(tmp_path, early_stopping=False)
    assert b.train_state.counter == 2
    c = _resumable(tmp_path, **_EARLY_STOPPING)
    recorded, _ = _scripted_validation(c, [2.0] + [5.0] * 20)
    with pytest.warns(UserWarning, match="early_stopping: False -> True"):
        _train(c)
    # the loaded weights are validated first, and all 11 later ones are worse
    assert len(recorded) == 12
    s = c.train_state
    assert (s.stopped_early, s.step, s.counter, float(s.min_val)) == (True, 15, 11, 2.0)
    assert (tmp_path / "ckpt" / "training" / "1" / "15" / "best_model").exists()
    _assert_trees_equal(_params(c.model), _params(b.model))
    _assert_trees_equal(_params(c.ema_model), _params(b.ema_model))


def test_blocked_final_checkpoint_leaves_the_loaded_weights_untouched(tmp_path):
    b = _resumable(tmp_path, early_stopping=False)
    _train(b, stop_at=5)
    b.save_model(experiment_id=1)
    c = _resumable(tmp_path, early_stopping=True)  # would validate before training
    with pytest.raises(ValueError, match="experiment_id"):
        c.train(nnx.Rngs(0))
    _assert_trees_equal(_trees(c), _trees(b))  # with the dropout counters


def test_early_stopping_switched_off_ignores_the_best_weights(tmp_path):
    a = _resumable(tmp_path / "a")
    la = _train(a)
    _train(_resumable(tmp_path / "b", early_stopping=True), stop_at=5)
    folder = tmp_path / "b" / "ckpt" / "training" / "1"
    shutil.rmtree(folder / "5" / "best_model")  # so that reading it would fail
    c = _resumable(tmp_path / "b")
    with pytest.warns(UserWarning, match="early_stopping: True -> False"):
        lc = _train(c)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la and c.train_state.best_state is None
    assert not (folder / "12" / "best_model").exists()


def test_early_stopping_switched_on_validates_in_a_single_mode(tmp_path):
    p = _resumable(tmp_path, val_every=1)
    _train(p, stop_at=4)
    p.training_config["early_stopping"] = True
    deterministic = []

    def get_val_step_fn(loss_fn):
        def val_step(model, batch, key):
            deterministic.append(model.drop.deterministic)
            return jax.numpy.asarray(1.0)

        return val_step

    p.get_val_step_fn = get_val_step_fn
    with pytest.warns(UserWarning, match="early_stopping: False -> True"):
        _train(p, stop_at=7)
    # min_val on the loaded weights, then the validations it is compared with
    assert deterministic == [False] * 4


def test_damaged_newest_checkpoint_in_a_run(tmp_path):
    a = _resumable(tmp_path / "a", checkpoint_every=4)
    la = _train(a)
    _train(_resumable(tmp_path / "b", checkpoint_every=4), stop_at=8)
    folder = tmp_path / "b" / "ckpt" / "training" / "1"
    aside = tmp_path / "b" / "ckpt" / "training_damaged" / "1"
    assert _steps(folder) == [4, 8]
    shutil.rmtree(folder / "8" / "optimizer")

    # nothing is trained: the damaged checkpoint is left alone
    c = _resumable(tmp_path / "b", checkpoint_every=4)
    _train(c, stop_at=4)
    assert c.train_state.step == 4 and _steps(folder) == [4, 8]
    assert not aside.exists()

    c = _resumable(tmp_path / "b", checkpoint_every=4)
    with pytest.warns(UserWarning, match="could not be read") as record:
        lc = c.train(nnx.Rngs(0))
    messages = _gensbi_warnings(record)
    assert len(messages) == 1
    assert str(aside / "8") in messages[0] and "continues from step 4" in messages[0]
    assert "not enough memory" in messages[0]
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la
    assert _steps(folder) == [8, 12]
    assert (folder / "8" / "optimizer").is_dir()  # written again
    assert (aside / "8" / "model").is_dir()

    # what was moved aside is in nobody's way
    assert latest_training_step(tmp_path / "b" / "ckpt", 1) == 12
    again = _resumable(tmp_path / "b", checkpoint_every=4)
    assert _train(again) == la
    restored = _pipeline(tmp_path / "b")
    restored.restore_model()
    _assert_trees_equal(_weights(restored.model), _weights(a.model))


@pytest.mark.parametrize("damage", ["progress", "all"])
def test_incomplete_checkpoint_folder_is_moved_aside(tmp_path, damage):
    _train(_resumable(tmp_path, checkpoint_every=4), stop_at=8)
    folder = tmp_path / "ckpt" / "training" / "1"
    if damage == "all":
        shutil.rmtree(folder / "8")
        (folder / "8").mkdir()
    else:
        shutil.rmtree(folder / "8" / damage)
    c = _resumable(tmp_path)
    with pytest.warns(UserWarning, match="could not be read"):
        _train(c, stop_at=6)  # below the damaged step
    assert c.train_state.step == 6 and _steps(folder) == [4, 6]
    assert _steps(tmp_path / "ckpt" / "training_damaged" / "1") == [8]


def test_a_single_read_error_loses_no_checkpoint(tmp_path, monkeypatch, capsys):
    a = _resumable(tmp_path / "a", checkpoint_every=4)
    la = _train(a)
    _train(_resumable(tmp_path / "b", checkpoint_every=4), stop_at=8)
    folder = tmp_path / "b" / "ckpt" / "training" / "1"
    restore = ocp.CheckpointManager.restore
    failed = []

    def fail_once(self, step, *args, **kwargs):
        if step == 8 and not failed:
            failed.append(step)
            raise OSError(5, "Input/output error")
        return restore(self, step, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ocp.CheckpointManager, "restore", fail_once)
        with pytest.warns(UserWarning, match="could not be read"):
            _train(_resumable(tmp_path / "b", checkpoint_every=4), stop_at=10)
    assert failed == [8] and _steps(folder) == [8, 10]

    # as the warning says: remove the newer ones and move it back
    shutil.rmtree(folder / "8")
    shutil.rmtree(folder / "10")
    (tmp_path / "b" / "ckpt" / "training_damaged" / "1" / "8").rename(folder / "8")
    capsys.readouterr()
    c = _resumable(tmp_path / "b", checkpoint_every=4)
    lc = _train(c)
    assert "loaded the training checkpoint @ step 8" in capsys.readouterr().out
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la


# ---------------------------------------------------------------------------
# restore_intermediate, safetensors
# ---------------------------------------------------------------------------


def _model_weights(pipeline):
    return _weights(pipeline.model), _weights(pipeline.ema_model)


def _assert_weights_differ(a, b):
    with pytest.raises(AssertionError):
        _assert_trees_equal(a, b)


def _files(folder):
    return {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in folder.rglob("*")
    }


def _record_weights(pipeline, method):
    """Keep the weights the pipeline holds at every call of ``method``."""
    recorded = []
    write = getattr(pipeline, method)

    def recording(*args):
        recorded.append(_model_weights(pipeline))
        return write(*args)

    setattr(pipeline, method, recording)
    return recorded


@pytest.mark.parametrize("damage", [None, "optimizer"])
def test_restore_intermediate_reads_a_training_checkpoint(tmp_path, damage):
    b = _resumable(tmp_path)
    _train(b, stop_at=5)
    if damage:  # only the weights are needed
        shutil.rmtree(tmp_path / "ckpt" / "training" / "1" / "5" / damage)
    before = _files(tmp_path / "ckpt")

    c = _pipeline(tmp_path, train_dataset=None, val_dataset=None)
    assert c.restore_intermediate() == 5
    _assert_trees_equal(_model_weights(c), _model_weights(b))
    _assert_weights_differ(_weights(c.model), _weights(c.ema_model))
    assert c.model.drop.deterministic and c.ema_model.drop.deterministic
    assert c.model_wrapped.model is c.model
    assert c.ema_model_wrapped.model is c.ema_model
    assert _files(tmp_path / "ckpt") == before


def test_restore_intermediate_at_a_given_step(tmp_path):
    b = _resumable(tmp_path, checkpoint_every=4)
    recorded = _record_weights(b, "_save_train_state")
    _train(b, stop_at=8)

    c = _pipeline(tmp_path)
    assert c.restore_intermediate(step=4) == 4
    _assert_trees_equal(_model_weights(c), recorded[0])
    _assert_weights_differ(recorded[0], recorded[1])


def test_restore_intermediate_does_not_take_a_step_from_wip(tmp_path):
    _train(_pipeline(tmp_path, save_every=4))
    _train(_resumable(tmp_path), stop_at=5)
    assert _steps(tmp_path / "ckpt" / "wip" / "1") == [4, 8]
    with pytest.raises(FileNotFoundError, match="step 4"):
        _pipeline(tmp_path).restore_intermediate(step=4)


def test_restore_intermediate_of_another_model_raises(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    c = _pipeline(tmp_path)
    c.model = DropoutConditionalModel(0, width=4)
    with pytest.raises(ValueError, match="differs from the saved one") as error:
        c.restore_intermediate()
    assert "restore_intermediate()" not in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)
    with pytest.raises(ValueError, match="checkpoint at step 5"):
        c.restore_intermediate(step=5)


def test_restore_intermediate_of_a_newer_format_says_so(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            "gensbi.recipes.pipeline.PROGRESS_VERSION", PROGRESS_VERSION + 1
        )
        _train(_resumable(tmp_path), stop_at=5)
    with pytest.raises(ValueError, match=f"version {PROGRESS_VERSION + 1}"):
        _pipeline(tmp_path).restore_intermediate()


def test_restore_intermediate_still_reads_wip(tmp_path):
    b = _pipeline(tmp_path, save_every=4)
    recorded = _record_weights(b, "_save_intermediate_checkpoint")
    _train(b)

    c = _pipeline(tmp_path)
    assert c.restore_intermediate() == 8
    _assert_trees_equal(_model_weights(c), recorded[1])
    _assert_weights_differ(recorded[0], recorded[1])


def _to_old_layout(folder):
    """Move the ``wip`` checkpoints to where earlier GenSBI versions wrote them."""
    for name in ("wip", "wip_ema"):
        chain = folder / "ckpt" / name / "1"
        for step in list(chain.iterdir()):
            step.rename(chain.parent / f"moving-{step.name}")
        chain.rmdir()
        for step in list(chain.parent.glob("moving-*")):
            step.rename(chain.parent / step.name.removeprefix("moving-"))


def test_wip_checkpoints_of_two_ids_do_not_clear_each_other(tmp_path, capsys):
    ckpt = tmp_path / "ckpt"
    first = _pipeline(tmp_path, save_every=4)
    recorded = _record_weights(first, "_save_intermediate_checkpoint")
    _train(first)
    (ckpt / "wip" / "1" / "notes").touch()
    before = [_files(ckpt / name / "1") for name in ("wip", "wip_ema")]
    capsys.readouterr()

    second = _pipeline(tmp_path, save_every=5, experiment_id=2)
    recorded_second = _record_weights(second, "_save_intermediate_checkpoint")
    _train(second, seed=3)
    assert "clearing" not in capsys.readouterr().out
    assert [_files(ckpt / name / "1") for name in ("wip", "wip_ema")] == before
    for experiment_id, step, weights in ((1, 8, recorded), (2, 10, recorded_second)):
        c = _pipeline(tmp_path, experiment_id=experiment_id)
        assert c.restore_intermediate() == step
        _assert_trees_equal(_model_weights(c), weights[-1])

    # the first one again: only its own are cleared
    before = _files(ckpt / "wip" / "2")
    _train(_pipeline(tmp_path, save_every=6))
    assert "clearing 2 stale" in capsys.readouterr().out
    for name in ("wip", "wip_ema"):
        assert _steps(ckpt / name / "1") == [6]
    assert (ckpt / "wip" / "1" / "notes").exists()
    assert _files(ckpt / "wip" / "2") == before


def test_restore_intermediate_is_per_experiment_id(tmp_path):
    a = _resumable(tmp_path)
    _train(a, stop_at=5)
    b = _pipeline(tmp_path, save_every=4, experiment_id=2)
    recorded = _record_weights(b, "_save_intermediate_checkpoint")
    _train(b, seed=1)
    c = _pipeline(tmp_path)
    assert c.restore_intermediate() == 5
    _assert_trees_equal(_model_weights(c), _model_weights(a))
    c = _pipeline(tmp_path, experiment_id=2)
    assert c.restore_intermediate(step=4) == 4
    _assert_trees_equal(_model_weights(c), recorded[0])
    with pytest.raises(FileNotFoundError, match="step 5"):
        c.restore_intermediate(step=5)
    with pytest.raises(FileNotFoundError, match="no intermediate checkpoint"):
        _pipeline(tmp_path, experiment_id=3).restore_intermediate()


@pytest.mark.parametrize("experiment_id", [1, 4, 8])  # 4 and 8 are also old steps
def test_restore_intermediate_reads_the_old_wip_layout(tmp_path, capsys, experiment_id):
    b = _pipeline(tmp_path, save_every=4)
    recorded = _record_weights(b, "_save_intermediate_checkpoint")
    _train(b)
    _to_old_layout(tmp_path)
    assert _steps(tmp_path / "ckpt" / "wip") == [4, 8]
    before = _files(tmp_path)
    capsys.readouterr()
    for step, weights in ((None, recorded[1]), (4, recorded[0])):
        c = _pipeline(tmp_path, experiment_id=experiment_id)
        assert c.restore_intermediate(step=step) == (step or 8)
        _assert_trees_equal(_model_weights(c), weights)
        assert "no experiment_id" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="step 5"):
        c.restore_intermediate(step=5)
    assert _files(tmp_path) == before


def test_new_wip_checkpoints_beside_the_old_layout(tmp_path, capsys):
    _train(_pipeline(tmp_path, save_every=4))
    _to_old_layout(tmp_path)
    ckpt = tmp_path / "ckpt"
    old = [ckpt / name / step for name in ("wip", "wip_ema") for step in ("4", "8")]
    before = [_files(folder) for folder in old]

    # a higher id than the old steps, which is not to be taken for one of them
    b = _pipeline(tmp_path, save_every=5, experiment_id=20)
    recorded = _record_weights(b, "_save_intermediate_checkpoint")
    capsys.readouterr()
    _train(b, seed=1)
    assert "clearing" not in capsys.readouterr().out
    assert [_files(folder) for folder in old] == before
    c = _pipeline(tmp_path, experiment_id=20)
    assert c.restore_intermediate() == 10
    _assert_trees_equal(_model_weights(c), recorded[-1])
    assert "no experiment_id" not in capsys.readouterr().out
    c = _pipeline(tmp_path, experiment_id=1)
    assert c.restore_intermediate() == 8  # not 20
    with pytest.raises(FileNotFoundError, match="step 20"):
        c.restore_intermediate(step=20)


def test_wip_folder_taken_by_an_old_step_is_refused(tmp_path):
    _train(_pipeline(tmp_path, save_every=4))
    _to_old_layout(tmp_path)
    before = _files(tmp_path)
    loader = _Loader()
    p = _pipeline(tmp_path, save_every=4, experiment_id=8, train_dataset=loader)
    with pytest.raises(ValueError, match="experiment_id=8") as error:
        _train(p)
    assert str(tmp_path / "ckpt" / "wip" / "8") in str(error.value)
    assert loader.drawn == 0 and _files(tmp_path) == before
    # nothing is in the way without intermediate weights
    _train(_pipeline(tmp_path, experiment_id=8))
    _train(_resumable(tmp_path, experiment_id=8))
    assert _files(tmp_path / "ckpt" / "wip") == {
        path: value for path, value in before.items() if "/wip/" in path
    }


@pytest.mark.parametrize("missing", ["wip", "wip_ema"])
def test_restore_intermediate_after_a_kill_between_the_two_saves(tmp_path, missing):
    b = _pipeline(tmp_path, save_every=4)
    recorded = _record_weights(b, "_save_intermediate_checkpoint")
    _train(b)
    shutil.rmtree(tmp_path / "ckpt" / missing / "1" / "8")
    c = _pipeline(tmp_path)
    before = _model_weights(c)
    with pytest.raises(FileNotFoundError, match="step 8"):
        c.restore_intermediate(step=8)
    _assert_trees_equal(_model_weights(c), before)
    assert c.restore_intermediate() == 4
    _assert_trees_equal(_model_weights(c), recorded[0])
    shutil.rmtree(tmp_path / "ckpt" / missing / "1" / "4")
    with pytest.raises(FileNotFoundError, match="no intermediate checkpoint"):
        c.restore_intermediate()


@pytest.mark.parametrize("switch", [True, False])
def test_relative_checkpoint_dir(tmp_path, monkeypatch, switch):
    monkeypatch.chdir(tmp_path)

    def make(**config):
        return _pipeline(tmp_path, checkpoint_dir="./rel", **config)

    config = dict(checkpoint_every=4, checkpoint_training=switch)
    p = make(**config)
    if switch:
        p.train(nnx.Rngs(0), stop_at=5)
        p = make(**config)
    p.train(nnx.Rngs(0))
    assert p.train_state.step == 12
    assert p.training_config["checkpoint_dir"] == "./rel"  # as the user gave it
    assert os.listdir(tmp_path) == ["rel"]

    c = make()
    c.restore_model()
    _assert_trees_equal(_model_weights(c), _model_weights(p))
    assert make().restore_intermediate() == (12 if switch else 8)
    if switch:
        shutil.rmtree(tmp_path / "rel" / "ema" / "1")
        assert _record(make(**config).train, nnx.Rngs(0))[1] == []
        assert (tmp_path / "rel" / "ema" / "1").is_dir()
        with pytest.warns(UserWarning, match="target: 12 -> 16"):
            make(experiment_id=2, **config).train(nnx.Rngs(0), nsteps=16, extend_from=1)
        assert (tmp_path / "rel" / "2").is_dir()


def test_url_checkpoint_dir_is_not_made_a_local_path(tmp_path):
    p = _pipeline(tmp_path, checkpoint_dir="gs://bucket/run")
    assert p._checkpoint_dir() == "gs://bucket/run"
    with pytest.raises(ValueError, match="file system"):
        p.train(nnx.Rngs(0), checkpoint_training=True)


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    """Serve ``gs://`` URLs from a local folder, which is returned.

    Covers what goes through ``etils.epath``: listing, testing, creating and
    removing folders. An orbax manager also asks the bucket's own service, and
    array data does not go through ``epath`` either, so no manager is opened on
    such a URL here: see :func:`_recorded_managers`.
    """
    from etils.epath import backend, gpath
    from fsspec.implementations.local import LocalFileSystem

    root = tmp_path / "bucket-root"
    root.mkdir()

    class Bucket(LocalFileSystem):
        @classmethod
        def _strip_protocol(cls, path):
            path = os.fspath(path)
            if path.startswith("gs://"):
                path = os.path.join(root, path.removeprefix("gs://"))
            return super()._strip_protocol(path)

    served = Bucket(skip_instance_cache=True)
    try:
        monkeypatch.setattr(backend.fsspec_backend, "fs", lambda path: served)
        monkeypatch.setattr(gpath, "_is_tf_installed", lambda: False)
    except AttributeError:
        pytest.skip("etils.epath has no fsspec backend to replace")
    monkeypatch.chdir(tmp_path)  # a URL taken for a path would appear here
    return root


def _recorded_managers(monkeypatch):
    """Replace the orbax manager by one that only records its folder."""
    opened = []

    class Manager:
        def __init__(self, folder, **kwargs):
            opened.append(os.fspath(folder))

        def save(self, *args, **kwargs):
            pass

        def close(self):
            pass

    monkeypatch.setattr(ocp, "CheckpointManager", Manager)
    return opened


def _wip_run_in_bucket(tmp_path, bucket):
    """Train with ``save_every`` and copy ``checkpoint_dir`` to ``gs://bucket/run``."""
    _train(_pipeline(tmp_path, save_every=4))
    shutil.copytree(tmp_path / "ckpt", bucket / "bucket" / "run")
    for step in (bucket / "bucket" / "run").glob("wip*/1/*"):
        (step / "commit_success.txt").touch()  # how orbax marks one as complete there
    return _pipeline(tmp_path, save_every=4, checkpoint_dir="gs://bucket/run")


def test_wip_checkpoints_are_found_under_a_url(tmp_path, bucket):
    p = _wip_run_in_bucket(tmp_path, bucket)
    assert p._find_intermediate_checkpoints() == (("1",), [4, 8])
    assert not (tmp_path / "gs:").exists()


def test_stale_wip_checkpoints_are_cleared_under_a_url(
    tmp_path, bucket, capsys, monkeypatch
):
    p = _wip_run_in_bucket(tmp_path, bucket)
    opened = _recorded_managers(monkeypatch)
    p._open_intermediate_managers()
    assert "clearing 2 stale" in capsys.readouterr().out
    assert opened == ["gs://bucket/run/wip/1", "gs://bucket/run/wip_ema/1"]
    for name in ("wip", "wip_ema"):
        assert _steps(bucket / "bucket" / "run" / name / "1") == []
    assert not (tmp_path / "gs:").exists()


def test_final_checkpoint_folders_under_a_url_are_not_made_locally(
    tmp_path, bucket, monkeypatch
):
    p = _pipeline(tmp_path, checkpoint_dir="gs://bucket/run")
    opened = _recorded_managers(monkeypatch)
    p.save_model()
    assert opened == ["gs://bucket/run", "gs://bucket/run/ema"]
    assert (bucket / "bucket" / "run" / "ema").is_dir()
    assert not (tmp_path / "gs:").exists()


@pytest.mark.parametrize("switch", [True, False])
def test_extend_from_in_the_training_config_is_refused(tmp_path, switch):
    p = _pipeline(tmp_path, checkpoint_training=switch, extend_from=1)
    with pytest.raises(ValueError, match=r"train\(\.\.\., extend_from=1\)"):
        p.train(nnx.Rngs(0))
    assert not (tmp_path / "ckpt").exists()


def test_safetensors_after_a_resumed_run(tmp_path):
    a = _resumable(tmp_path / "a")
    _train(a)
    _train(_resumable(tmp_path / "b"), stop_at=5)
    b = _resumable(tmp_path / "b")
    _train(b)

    imported = []
    for name, source in (("a", a), ("b", b)):
        fresh = _pipeline(tmp_path / name, train_dataset=None, val_dataset=None)
        untrained = _model_weights(fresh)
        for ema in (True, False):
            path = tmp_path / f"{name}_{ema}.safetensors"
            source.export_safetensors(path, ema=ema)
            fresh.import_safetensors(path, ema=ema)
        imported.append(_model_weights(fresh))
        _assert_weights_differ(imported[-1], untrained)
    _assert_trees_equal(*imported)
