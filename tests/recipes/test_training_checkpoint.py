"""Tests for reading and writing training checkpoints."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import json
import math
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from flax import nnx

from gensbi.recipes.training_checkpoint import (
    DAMAGED_DIR,
    TrainState,
    batch_fingerprint,
    checkpoint_steps,
    decode_loader_state,
    encode_loader_state,
    fingerprints_match,
    latest_training_step,
    move_training_steps_aside,
    open_training_manager,
    read_training_checkpoint,
    training_dir,
    write_training_checkpoint,
)


# the experiment whose chain of checkpoints most tests use
ID = 3


def _toy(seed, multistep=2):
    """A small model, its optimizer and a function doing one gradient step."""
    model = nnx.Linear(3, 2, rngs=nnx.Rngs(seed))
    tx = optax.adamw(optax.cosine_decay_schedule(1e-2, 100))
    if multistep > 1:
        tx = optax.MultiSteps(tx, multistep)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    def train_step(rngs):
        x = jax.random.normal(rngs.train_step(), (8, 3))
        grads = nnx.grad(lambda m: jnp.mean((m(x) - 1.0) ** 2))(model)
        optimizer.update(model, grads)

    return model, optimizer, train_step


def _states(model, optimizer, rngs):
    return {
        "model": nnx.state(model),
        "optimizer": nnx.state(optimizer),
        "rngs": nnx.state(rngs),
    }


def _write(path, *steps, experiment_id=ID, **progress):
    """One checkpoint of the same toy states at each of ``steps``."""
    model, optimizer, _ = _toy(0)
    states = _states(model, optimizer, nnx.Rngs(1, train_step=2))
    with open_training_manager(path, experiment_id) as manager:
        for step in steps:
            write_training_checkpoint(manager, step, states, {"step": step, **progress})


def _steps_on_disk(path, experiment_id=ID):
    return checkpoint_steps(path / "training" / str(experiment_id))


def _quiet(message):
    pass


def test_round_trip_continues_identically(tmp_path):
    model, optimizer, train_step = _toy(0)
    rngs = nnx.Rngs(1, train_step=2)
    for _ in range(3):  # ends in the middle of an accumulation
        train_step(rngs)
    with open_training_manager(tmp_path, ID) as manager:
        write_training_checkpoint(
            manager, 1, _states(model, optimizer, rngs), {"step": 1}
        )

    other_model, other_optimizer, other_step = _toy(5)
    other_rngs = nnx.Rngs(7, train_step=8)
    step, states, _, damaged = read_training_checkpoint(
        tmp_path,
        ID,
        _states(other_model, other_optimizer, other_rngs)
    )
    assert step == 1 and damaged == []
    nnx.update(other_model, states["model"])
    nnx.update(other_optimizer, states["optimizer"])
    nnx.update(other_rngs, states["rngs"])

    for _ in range(3):
        train_step(rngs)
        other_step(other_rngs)

    np.testing.assert_array_equal(model.kernel[...], other_model.kernel[...])
    np.testing.assert_array_equal(model.bias[...], other_model.bias[...])
    assert int(optimizer.step[...]) == int(other_optimizer.step[...]) == 6
    np.testing.assert_array_equal(
        jax.random.key_data(rngs.train_step()),
        jax.random.key_data(other_rngs.train_step()),
    )


def test_reading_only_the_weights(tmp_path):
    _write(tmp_path, 3)
    fresh = _toy(5)[0]
    step, states, progress, damaged = read_training_checkpoint(
        tmp_path,
        ID,
        {"model": nnx.state(fresh)}
    )
    assert set(states) == {"model"} and progress["step"] == 3 and damaged == []
    assert step == 3
    np.testing.assert_array_equal(states["model"]["kernel"][...], _toy(0)[0].kernel[...])


def test_progress_keeps_non_finite_floats(tmp_path):
    progress = {"step": 1, "min_val": float("inf"), "l_train": float("nan")}
    given = dict(progress)
    with open_training_manager(tmp_path, ID) as manager:
        write_training_checkpoint(
            manager, 1, {"model": nnx.state(_toy(0)[0])}, progress
        )
    assert progress.keys() == given.keys()  # the caller's dict is left alone
    _, _, read, _ = read_training_checkpoint(
        tmp_path,
        ID,
        {"model": nnx.state(_toy(5)[0])}
    )
    assert read["min_val"] == float("inf")
    assert math.isnan(read["l_train"])
    assert read["items"] == ["model"]


def _write_without_then_with_best(path):
    """Step 2 holds only the model, step 4 also the best weights."""
    with open_training_manager(path, ID) as manager:
        model = nnx.state(_toy(0)[0])
        write_training_checkpoint(manager, 2, {"model": model}, {"step": 2})
        write_training_checkpoint(
            manager, 4, {"model": model, "best_model": model}, {"step": 4}
        )


def _read_with_optional_best(path, **kwargs):
    template = nnx.state(_toy(5)[0])
    return read_training_checkpoint(
        path,
        ID,
        {"model": template},
        optional={"best_model": template},
        log=_quiet,
        **kwargs,
    )


def test_optional_item_is_read_when_present(tmp_path):
    _write_without_then_with_best(tmp_path)
    step, states, _, damaged = _read_with_optional_best(tmp_path)
    assert step == 4 and set(states) == {"model", "best_model"} and damaged == []


def test_optional_item_that_was_not_saved_is_absent(tmp_path):
    _write_without_then_with_best(tmp_path)
    step, states, _, damaged = _read_with_optional_best(tmp_path, step=2)
    assert step == 2 and set(states) == {"model"} and damaged == []


def test_optional_item_that_was_saved_but_is_gone_is_damage(tmp_path):
    _write_without_then_with_best(tmp_path)
    shutil.rmtree(tmp_path / "training" / str(ID) / "4" / "best_model")
    step, states, _, damaged = _read_with_optional_best(tmp_path)
    assert step == 2 and set(states) == {"model"} and damaged == [4]


def test_latest_step(tmp_path):
    assert latest_training_step(tmp_path, ID) is None
    assert not (tmp_path / "training").exists()
    _write(tmp_path, 2, 4)
    (tmp_path / "training" / str(ID) / "9.orbax-checkpoint-tmp-1").mkdir()
    assert latest_training_step(tmp_path, ID) == 4


def test_only_folders_named_by_a_step_are_checkpoints(tmp_path):
    assert checkpoint_steps(tmp_path / "missing") == []
    for name in ("10", "2", "0", "x_8", "plots_2026", "08", "9.orbax-checkpoint-tmp-1"):
        (tmp_path / name).mkdir()
    (tmp_path / "7").touch()
    assert checkpoint_steps(tmp_path) == [0, 2, 10]
    # the same as the orbax manager, which decides what is skipped
    with ocp.CheckpointManager(
        tmp_path, options=ocp.CheckpointManagerOptions(read_only=True)
    ) as manager:
        assert max(manager.all_steps()) == 10
        assert 8 not in manager.all_steps() and 2026 not in manager.all_steps()


def test_every_experiment_id_has_its_own_chain(tmp_path):
    _write(tmp_path, 2, 4, experiment_id=1)
    _write(tmp_path, 3, experiment_id=np.int64(2))
    assert training_dir(tmp_path, 1) == str(tmp_path / "training" / "1")
    assert latest_training_step(tmp_path, 1) == 4
    assert latest_training_step(tmp_path, 2) == 3
    assert latest_training_step(tmp_path, 3) is None
    # neither saving nor moving aside in one chain changes the other
    _write(tmp_path, 5, 6, 7, experiment_id=2)
    moved = move_training_steps_aside(tmp_path, 2, [7])
    assert moved == [str(tmp_path / DAMAGED_DIR / "2" / "7")]
    assert _steps_on_disk(tmp_path, 1) == [2, 4]
    assert _steps_on_disk(tmp_path, 2) == [6]
    templates = {"model": nnx.state(_toy(5)[0])}
    assert read_training_checkpoint(tmp_path, 1, templates)[0] == 4
    assert read_training_checkpoint(tmp_path, 2, templates)[0] == 6
    with pytest.raises(FileNotFoundError):
        read_training_checkpoint(tmp_path, 3, templates)


def test_two_checkpoints_are_kept(tmp_path):
    _write(tmp_path, 2, 4, 6)
    assert _steps_on_disk(tmp_path) == [4, 6]


def test_damaged_newest_falls_back(tmp_path):
    _write(tmp_path, 2, 4)
    shutil.rmtree(tmp_path / "training" / str(ID) / "4" / "optimizer")
    leftover = tmp_path / "training" / str(ID) / "9.orbax-checkpoint-tmp-1"
    leftover.mkdir()
    model, optimizer, _ = _toy(5)
    messages = []
    step, _, progress, damaged = read_training_checkpoint(
        tmp_path,
        ID,
        _states(model, optimizer, nnx.Rngs(0, train_step=0)),
        log=messages.append,
    )
    assert (step, damaged) == (2, [4]) and progress["step"] == 2
    # reading removes neither the damaged step nor what a killed job left
    assert (tmp_path / "training" / str(ID) / "4").exists() and leftover.exists()
    assert len(messages) == 1 and "4" in messages[0]


def test_moving_a_step_aside_overwrites_nothing(tmp_path):
    _write(tmp_path, 2, 4)
    aside = tmp_path / DAMAGED_DIR / str(ID)
    (aside / "4").mkdir(parents=True)  # a rename would replace an empty folder
    (aside / "4-1").mkdir()
    (aside / "4-1" / "kept").touch()
    moved = move_training_steps_aside(tmp_path, ID, [4])
    assert moved == [str(aside / "4-2")]
    assert (aside / "4-2" / "optimizer").is_dir()
    assert list((aside / "4").iterdir()) == [] and (aside / "4-1" / "kept").exists()
    assert _steps_on_disk(tmp_path) == [2] and latest_training_step(tmp_path, ID) == 2


def test_nothing_readable_raises_and_deletes_nothing(tmp_path):
    _write(tmp_path, 2, 4)
    model, optimizer, _ = _toy(5, multistep=1)
    with pytest.raises(ValueError, match="restore_intermediate") as error:
        read_training_checkpoint(
            tmp_path,
            ID,
            _states(model, optimizer, nnx.Rngs(0, train_step=0)),
            log=_quiet,
        )
    assert "rngs" in str(error.value) and "not enough memory" in str(error.value)
    assert error.value.__cause__ is not None
    assert _steps_on_disk(tmp_path) == [2, 4]


def test_no_checkpoint_raises_file_not_found(tmp_path):
    templates = {"model": nnx.state(_toy(0)[0])}
    with pytest.raises(FileNotFoundError):
        read_training_checkpoint(tmp_path, ID, templates)
    assert not (tmp_path / "training").exists()


def test_missing_step_raises_and_names_the_steps_there(tmp_path):
    _write(tmp_path, 2, 4)
    templates = {"model": nnx.state(_toy(0)[0])}
    with pytest.raises(FileNotFoundError, match=r"step 3 .*\[2, 4\]"):
        read_training_checkpoint(tmp_path, ID, templates, step=3)


def test_relative_checkpoint_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write("run", 2)
    step, _, _, _ = read_training_checkpoint(
        "run",
        ID,
        {"model": nnx.state(_toy(5)[0])}
    )
    assert step == latest_training_step("run", ID) == 2


def test_write_raises_when_orbax_skips(tmp_path):
    _write(tmp_path, 4)
    with pytest.raises(RuntimeError, match="step 2"):
        _write(tmp_path, 2)
    assert _steps_on_disk(tmp_path) == [4]


def test_train_state_finished():
    model, optimizer, _ = _toy(0)

    def state(**kwargs):
        rngs = nnx.Rngs(0)
        return TrainState(optimizer, optimizer, rngs, rngs.val_step(), 10, **kwargs)

    assert not state(step=9).finished
    assert state(step=10).finished
    assert state(step=3, stopped_early=True).finished
    # the histories must not be shared between states
    assert state().loss_array is not state().loss_array


def test_batch_fingerprint():
    batch = (np.arange(6.0).reshape(2, 3), jnp.ones((4,), jnp.float32), "name")
    fingerprint = batch_fingerprint(batch)
    assert json.loads(json.dumps(fingerprint)) == fingerprint
    assert fingerprint == [[[2, 3], 15.0], [[4], 4.0]]
    assert batch_fingerprint((batch[0] + 1, batch[1], "name")) != fingerprint
    half = jnp.full((3,), 0.5, jnp.bfloat16)
    assert batch_fingerprint(half) == [[[3], 1.5]]


def test_fingerprints_match():
    reference = [[[2, 3], 15.0], [[4], float("nan")]]
    assert fingerprints_match(reference, reference)
    assert fingerprints_match(reference, [[[2, 3], 15.0 * (1 + 1e-8)], reference[1]])
    assert not fingerprints_match(reference, [[[2, 3], 15.001], reference[1]])
    assert not fingerprints_match(reference, [[[3, 2], 15.0], reference[1]])
    assert not fingerprints_match(reference, [reference[0], [[4], 1.0]])
    assert not fingerprints_match(reference, reference[:1])


@pytest.mark.parametrize("state", [{"next_index": 5, "parent": {"epoch": 1}}, b"\x00\xff"])
def test_loader_state_round_trip(state):
    stored = json.loads(json.dumps(encode_loader_state(state)))
    assert decode_loader_state(stored) == state


def test_loader_state_that_is_not_json_raises():
    with pytest.raises(TypeError):
        encode_loader_state({"position": object()})
