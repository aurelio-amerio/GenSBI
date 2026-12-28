"""
Training checkpoints: everything needed to continue a training.

The training of every ``experiment_id`` has its own chain of checkpoints, one
orbax checkpoint per step under ``<checkpoint_dir>/training/<experiment_id>/``.
Each holds a set of named ``nnx.State`` items and a JSON ``progress`` dictionary.
Since it is written in one atomic operation, its parts cannot belong to different
steps. The step label is the number of weight updates completed.

This module knows orbax and the folder layout, but nothing about a specific
pipeline.
"""

import base64
import dataclasses
import json
import os
import re
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx

TRAINING_DIR = "training"
DAMAGED_DIR = "training_damaged"
PROGRESS_VERSION = 1

#: Training-config values whose change between two jobs is worth a warning.
COMPARED_KEYS = (
    "nsteps",
    "warmup_steps",
    "decay_transition",
    "max_lr",
    "min_lr",
    "ema_decay",
    "multistep",
    "val_every",
    "val_error_ratio",
    "early_stopping",
)


@dataclasses.dataclass
class TrainState:
    """
    Everything the training loop carries from one iteration to the next.

    After a ``train`` without ``checkpoint_training``, also an interrupted one,
    the optimizers and the best states are None, so that they do not stay in
    memory.

    Parameters
    ----------
    optimizer : nnx.Optimizer or None
        Optimizer of the model.
    ema_optimizer : nnx.Optimizer or None
        Optimizer of the exponential moving average of the model.
    rngs : nnx.Rngs
        Random number generators of the training.
    rng_val : jax.Array
        Key used for every validation.
    target : int
        Number of weight updates at which this call of the training ends.
    step : int, optional
        Weight updates completed.
    l_train : optional
        Smoothed training loss.
    min_val : optional
        Lowest validation loss so far.
    counter : int, optional
        Early-stopping counter.
    loss_array : list, optional
        History of the training loss.
    val_loss_array : list, optional
        History of the validation loss.
    best_state : nnx.State, optional
        State of the model at its best validation. Only recorded with early
        stopping on, as is ``best_state_ema``.
    best_state_ema : nnx.State, optional
        State of the EMA model at its best validation.
    stopped_early : bool, optional
        Whether early stopping ended the training.
    extended_from : int, optional
        The ``experiment_id`` whose training this one was extended from.
    """

    optimizer: Optional[nnx.Optimizer]
    ema_optimizer: Optional[nnx.Optimizer]
    rngs: nnx.Rngs
    rng_val: jax.Array
    target: int
    step: int = 0
    l_train: Any = None
    min_val: Any = None
    counter: int = 0
    loss_array: list = dataclasses.field(default_factory=list)
    val_loss_array: list = dataclasses.field(default_factory=list)
    best_state: Optional[nnx.State] = None
    best_state_ema: Optional[nnx.State] = None
    stopped_early: bool = False
    extended_from: Optional[int] = None

    @property
    def finished(self) -> bool:
        """Whether there is nothing left to train in this call."""
        return self.stopped_early or self.step >= self.target


class LoadedCheckpoint(NamedTuple):
    """
    What loading a training checkpoint gives besides the filled state.

    Parameters
    ----------
    progress : dict
        The stored bookkeeping.
    damaged : list of int
        Newer steps in the chain of this training that could not be read.
    """

    progress: dict
    damaged: list


def training_dir(checkpoint_dir, experiment_id) -> str:
    """
    Folder of the training checkpoints of one experiment.

    Parameters
    ----------
    checkpoint_dir : str or os.PathLike
        Checkpoint directory of the training.
    experiment_id : int
        Experiment the training belongs to.

    Returns
    -------
    str
        The absolute path of ``<checkpoint_dir>/training/<experiment_id>``.
    """
    # orbax only takes absolute paths
    return os.path.join(
        os.path.abspath(checkpoint_dir), TRAINING_DIR, str(experiment_id)
    )


def checkpoint_steps(folder) -> list:
    """
    Steps of the finalized checkpoints in a folder.

    Only folders named by a step alone count, as for the orbax manager.
    ``ocp.utils.checkpoint_steps`` also takes others that end in a number, such
    as ``old_1`` or ``plots_2026``.

    Parameters
    ----------
    folder : str or os.PathLike
        Folder that holds one checkpoint per step. It may be missing.

    Returns
    -------
    list of int
        The steps, in increasing order.
    """
    return sorted(
        int(path.name)
        for path in ocp.utils.checkpoint_steps_paths(folder)
        if re.fullmatch("0|[1-9][0-9]*", path.name)
    )


def latest_training_step(checkpoint_dir, experiment_id) -> Optional[int]:
    """
    Step of the newest training checkpoint of an experiment.

    Only the folder names are looked at; the checkpoint is not opened, so it is
    not guaranteed to be readable.

    Parameters
    ----------
    checkpoint_dir : str or os.PathLike
        Checkpoint directory of the training.
    experiment_id : int
        Experiment the training belongs to.

    Returns
    -------
    int or None
        Weight updates completed at the newest checkpoint, or None if there is
        no training checkpoint of this experiment.
    """
    steps = checkpoint_steps(training_dir(checkpoint_dir, experiment_id))
    return steps[-1] if steps else None


def open_training_manager(checkpoint_dir, experiment_id) -> ocp.CheckpointManager:
    """
    Open the manager that writes the training checkpoints of an experiment.

    Its two newest checkpoints are kept, and temporary folders left by a killed
    job are removed. Those of other experiments are left alone.

    Parameters
    ----------
    checkpoint_dir : str or os.PathLike
        Checkpoint directory of the training.
    experiment_id : int
        Experiment the training belongs to.

    Returns
    -------
    ocp.CheckpointManager
        The manager; the caller closes it.
    """
    return ocp.CheckpointManager(
        training_dir(checkpoint_dir, experiment_id),
        options=ocp.CheckpointManagerOptions(
            max_to_keep=2,
            keep_checkpoints_without_metrics=True,
            create=True,
            cleanup_tmp_directories=True,
        ),
    )


def write_training_checkpoint(
    manager: ocp.CheckpointManager,
    step: int,
    states: dict,
    progress: dict,
) -> None:
    """
    Write one training checkpoint and wait until it is on disk.

    Parameters
    ----------
    manager : ocp.CheckpointManager
        Manager from :func:`open_training_manager`.
    step : int
        Weight updates completed.
    states : dict of str to nnx.State
        The items to save.
    progress : dict
        JSON-serializable bookkeeping; non-finite floats are allowed. The names
        of the saved states are added to the stored copy under ``"items"``.

    Raises
    ------
    RuntimeError
        If orbax skipped the save, for example because a checkpoint with this or
        a later step exists.
    """
    items = {name: ocp.args.StandardSave(state) for name, state in states.items()}
    items["progress"] = ocp.args.JsonSave({**progress, "items": sorted(states)})
    saved = manager.save(step, args=ocp.args.Composite(**items))
    manager.wait_until_finished()
    if not saved:
        raise RuntimeError(
            f"orbax skipped the training checkpoint at step {step} in "
            f"{manager.directory} (latest step there: {manager.latest_step()})"
        )


def read_training_checkpoint(
    checkpoint_dir,
    experiment_id,
    templates: dict,
    *,
    optional: Optional[dict] = None,
    step: Optional[int] = None,
    log: Callable = print,
) -> tuple:
    """
    Read the newest readable training checkpoint of an experiment.

    Nothing on disk is created or changed, and the states are not cast.

    Parameters
    ----------
    checkpoint_dir : str or os.PathLike
        Checkpoint directory of the training.
    experiment_id : int
        Experiment the training belongs to.
    templates : dict of str to nnx.State
        The items to read, each with a state of the structure to restore into.
    optional : dict of str to nnx.State, optional
        Templates of items that a checkpoint may or may not hold. One that was
        saved must be readable; one that was not saved is left out of the result.
    step : int, optional
        Read this step only. By default the steps are tried from the newest down.
    log : callable, optional
        Called with a message for every step that cannot be read.

    Returns
    -------
    step : int
        The step that was read.
    states : dict of str to nnx.State
        The restored items.
    progress : dict
        The stored bookkeeping.
    damaged : list of int
        Steps newer than ``step`` that could not be read, newest first.

    Raises
    ------
    FileNotFoundError
        If the experiment has no training checkpoint, or none at ``step``.
    ValueError
        If no checkpoint can be read with these templates, or if the newest one
        that was looked at has a ``progress["version"]`` above
        :data:`PROGRESS_VERSION`.
    """
    folder = training_dir(checkpoint_dir, experiment_id)
    steps = checkpoint_steps(folder)
    if not steps:
        raise FileNotFoundError(f"no training checkpoints found under {folder}")
    if step is not None:
        if step not in steps:
            raise FileNotFoundError(
                f"no training checkpoint at step {step} under {folder}; "
                f"steps there: {steps}"
            )
        steps = [step]

    optional = optional or {}
    unreadable = []
    error = None
    with ocp.CheckpointManager(
        folder, options=ocp.CheckpointManagerOptions(read_only=True)
    ) as manager:
        for candidate in reversed(steps):
            try:
                progress = manager.restore(
                    candidate,
                    args=ocp.args.Composite(progress=ocp.args.JsonRestore()),
                )["progress"]
                newer = progress.get("version", 0) > PROGRESS_VERSION
                # a newer format may hold items that these templates do not fit
                if not newer:
                    wanted = dict(templates)
                    wanted.update(
                        (name, template)
                        for name, template in optional.items()
                        if name in progress["items"]
                    )
                    restored = manager.restore(
                        candidate,
                        args=ocp.args.Composite(
                            **{
                                name: ocp.args.StandardRestore(item=template)
                                for name, template in wanted.items()
                            }
                        ),
                    )
            except Exception as exc:  # orbax has no common error for a bad item
                log(
                    f"could not read the training checkpoint at step {candidate} "
                    f"under {folder}: {exc}"
                )
                unreadable.append(candidate)
                error = exc
                continue
            # not a damaged file, so no older step is tried in its place
            if newer:
                raise ValueError(
                    f"the training checkpoint at step {candidate} under {folder} "
                    f"has progress version {progress['version']}, and this GenSBI "
                    f"reads up to version {PROGRESS_VERSION}: continue the training "
                    "with the GenSBI that wrote it, or a later one"
                )
            states = {name: restored[name] for name in wanted}
            return candidate, states, progress, unreadable

    raise ValueError(
        f"no training checkpoint under {folder} can be read (tried steps "
        f"{unreadable}). Either the files are damaged, or there was not enough "
        "memory to read them, or the model, the optimizer or the random-number "
        "streams (rngs) differ from those that wrote them. To keep the trained "
        "weights, load them with restore_intermediate() under experiment_id="
        f"{experiment_id} and train with a new experiment_id."
    ) from error


def move_training_steps_aside(checkpoint_dir, experiment_id, steps) -> list:
    """
    Move training checkpoints that could not be read out of the way.

    Orbax skips every save up to the newest step in the folder, so they cannot
    stay there. They are not deleted, as an error in reading may be temporary.
    Call this before :func:`open_training_manager`, which lists the steps once.

    Parameters
    ----------
    checkpoint_dir : str or os.PathLike
        Checkpoint directory of the training.
    experiment_id : int
        Experiment the training belongs to.
    steps : iterable of int
        The steps to move.

    Returns
    -------
    list of str
        The new folders,
        ``<checkpoint_dir>/training_damaged/<experiment_id>/<step>``, with
        ``-1``, ``-2``, ... added if that name is taken.
    """
    folder = training_dir(checkpoint_dir, experiment_id)
    aside = os.path.join(
        os.path.abspath(checkpoint_dir), DAMAGED_DIR, str(experiment_id)
    )
    moved = []
    for step in steps:
        os.makedirs(aside, exist_ok=True)
        target = os.path.join(aside, str(step))
        copies = 0
        # checked, because a rename silently replaces an empty folder
        while os.path.lexists(target):
            copies += 1
            target = os.path.join(aside, f"{step}-{copies}")
        os.rename(os.path.join(folder, str(step)), target)
        moved.append(target)
    return moved


def batch_fingerprint(batch) -> list:
    """
    Cheap summary of a batch, to notice that the data changed.

    Parameters
    ----------
    batch : pytree
        A batch of data. Leaves that are not numeric arrays are ignored.

    Returns
    -------
    list
        ``[shape, sum]`` of every numeric array, JSON-serializable.
    """
    # float64 on the host: a float32 sum on the device may differ between
    # machines by more than a change in the data
    return [
        [list(leaf.shape), float(np.sum(np.asarray(leaf), dtype=np.float64))]
        for leaf in jax.tree_util.tree_leaves(batch)
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.number)
    ]


def fingerprints_match(first: list, second: list) -> bool:
    """
    Whether two results of :func:`batch_fingerprint` describe the same batch.

    Parameters
    ----------
    first, second : list
        The fingerprints to compare.

    Returns
    -------
    bool
        True if the shapes are equal and the sums agree to a relative 1e-6; two
        NaN sums count as equal.
    """
    return len(first) == len(second) and all(
        list(shape) == list(other_shape)
        and bool(np.isclose(total, other_total, rtol=1e-6, atol=0.0, equal_nan=True))
        for (shape, total), (other_shape, other_total) in zip(first, second)
    )


def encode_loader_state(state) -> dict:
    """
    JSON-serializable form of the position of a data iterator.

    Parameters
    ----------
    state : bytes or JSON-serializable object
        What the iterator's ``get_state`` returned.

    Returns
    -------
    dict
        Input of :func:`decode_loader_state`.

    Raises
    ------
    TypeError, ValueError
        If ``state`` is neither bytes nor JSON-serializable.
    """
    if isinstance(state, bytes):
        return {"base64": base64.b64encode(state).decode("ascii")}
    # the round trip also detaches the result from the live iterator
    return {"json": json.loads(json.dumps(state))}


def decode_loader_state(encoded: dict):
    """
    Undo :func:`encode_loader_state`.

    Parameters
    ----------
    encoded : dict
        Result of :func:`encode_loader_state`.

    Returns
    -------
    bytes or object
        The state to give to the iterator's ``set_state``.
    """
    if "base64" in encoded:
        return base64.b64decode(encoded["base64"])
    return encoded["json"]
