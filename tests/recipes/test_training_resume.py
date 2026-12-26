"""Tests for the training state of the pipelines and the checkpoint settings."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import warnings

import grain
import jax
import numpy as np
import optax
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
    return read_training_checkpoint(folder / "ckpt", templates)[2]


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
    # only early stopping needs a second copy of the weights
    assert c.train_state.best_state is None and c.train_state.best_state_ema is None


def test_switch_does_not_change_the_result(tmp_path):
    a = _pipeline(tmp_path / "a")
    losses, val_losses = _train(a)
    b = _pipeline(tmp_path / "b")
    resumable = _train(b, checkpoint_training=True)  # the argument sets the switch
    _assert_trees_equal(_trees(b), _trees(a))
    assert resumable == ([float(x) for x in losses], [float(x) for x in val_losses])
    assert latest_training_step(tmp_path / "b" / "ckpt") == 12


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
    assert _steps(tmp_path / "b" / "ckpt" / "training") == [4]
    c = _resumable(tmp_path / "b", checkpoint_every=4)
    lc = _train(c)
    _assert_trees_equal(_trees(c), _trees(a))
    assert lc == la
    assert _steps(tmp_path / "b" / "ckpt" / "training") == [8, 12]


def test_progress_content(tmp_path):
    p = _resumable(tmp_path, max_lr=np.float32(1e-3))
    del p.training_config["val_error_ratio"]
    losses, val_losses = _train(p, stop_at=7)
    progress = _progress(tmp_path, p)
    assert progress["version"] == PROGRESS_VERSION
    assert (progress["step"], progress["target"]) == (7, 12)
    assert progress["stopped_early"] is False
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
    assert (tmp_path / "ckpt" / "training" / "5").is_dir()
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
    assert _steps(tmp_path / "ckpt" / "training") == [5]


def test_stop_at_the_step_reached_trains_nothing(tmp_path):
    b = _resumable(tmp_path)
    lb = _train(b, stop_at=5)
    c = _resumable(tmp_path)
    lc = c.train(nnx.Rngs(0), stop_at=5)
    _assert_trees_equal(_trees(c), _trees(b))
    assert lc == lb and c.train_state.step == 5
    assert _steps(tmp_path / "ckpt" / "training") == [5]
    assert not (tmp_path / "ckpt" / "1").exists()


def test_stop_on_a_checkpoint_multiple(tmp_path):
    _train(_resumable(tmp_path, checkpoint_every=5), stop_at=5)
    assert _steps(tmp_path / "ckpt" / "training") == [5]


def test_without_checkpoint_every_only_the_end_is_written(tmp_path):
    _train(_resumable(tmp_path))
    assert _steps(tmp_path / "ckpt" / "training") == [12]


def test_early_stop_is_written_and_final(tmp_path):
    # as in test_train_state_records_early_stopping, the patience ends at update 12
    config = dict(nsteps=20, val_every=1, early_stopping=True, val_error_ratio=0.0)
    p = _resumable(tmp_path, **config)
    losses = _train(p)
    assert _steps(tmp_path / "ckpt" / "training") == [12]
    assert _progress(tmp_path, p)["stopped_early"] is True

    again = _resumable(tmp_path, **config)
    assert _train(again) == losses
    assert again.train_state.finished and again.train_state.step == 12
    _assert_trees_equal(_trees(again), _trees(p))


def test_switch_off_is_unchanged(tmp_path):
    _train(_pipeline(tmp_path, save_every=4))
    assert _steps(tmp_path / "ckpt" / "wip") == [4, 8]
    assert _steps(tmp_path / "ckpt" / "wip_ema") == [4, 8]
    assert not (tmp_path / "ckpt" / "training").exists()


def test_switch_off_refuses_a_resumable_folder(tmp_path):
    _train(_resumable(tmp_path), stop_at=5)
    rngs = nnx.Rngs(0)
    with pytest.raises(ValueError, match="checkpoint_training") as error:
        _pipeline(tmp_path).train(rngs)
    assert str(tmp_path / "ckpt" / "training") in str(error.value)
    assert "checkpoint_dir" in str(error.value)
    assert int(rngs.default.count[...]) == 0


def test_wip_checkpoints_are_left_alone(tmp_path, capsys):
    _train(_pipeline(tmp_path, save_every=4))
    capsys.readouterr()
    _train(_resumable(tmp_path, save_every=4), stop_at=5)
    assert "cannot be continued" in capsys.readouterr().out
    assert _steps(tmp_path / "ckpt" / "wip") == [4, 8]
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
    folder = tmp_path / "ckpt" / "training"
    assert str(folder) in str(error.value)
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
    assert _steps(tmp_path / "ckpt" / "training") == [5]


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
