"""
Pipeline module for GenSBI.

This module provides an abstract pipeline class for training and evaluating conditional generative models
(such as conditional flow matching or diffusion models) in the GenSBI framework. It handles model creation,
training loop, optimizer setup, checkpointing, and evaluation utilities.

For practical implementations, subclasses should implement specific model architectures, loss functions, and sampling methods.
See `JointPipeline` and `ConditionalPipeline` for concrete examples.

"""

from flax import nnx
import jax
import numpy as np
from jax import numpy as jnp
from typing import Any, Callable, Optional, Tuple
from jax import Array

from numpyro import distributions as dist
from gensbi.utils.math import _expand_dims

import abc
from functools import partial

import optax
from optax.contrib import reduce_on_plateau

import orbax.checkpoint as ocp
from etils import epath

from tqdm import tqdm

import os
import warnings
import flax.traverse_util as tu


from gensbi import __version__
from gensbi.recipes.training_checkpoint import (
    COMPARED_KEYS,
    PROGRESS_VERSION,
    LoadedCheckpoint,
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
from gensbi.utils.misc import get_colored_value
from gensbi.utils.serialization import save_safetensors, load_safetensors
from gensbi.sharding import (
    RULES,
    batch_size_divisor,
    check_batch_divisible,
    mesh_context,
    pad_for_mesh,
    replicate,
    resolve_mesh,
    shard_batch,
    shard_model,
    shard_sample_init,
)


def _warn_if_not_fp32_master_weights(model):
    """Warn when trainable params are not fp32 master weights.

    Mixed precision in GenSBI stores master weights in fp32 and selects the
    compute dtype via each model's ``dtype`` knob; bf16 master weights break
    AdamW moment accumulation and make optax.ema unable to integrate
    (1 - decay)-scale updates.
    """
    flat = tu.flatten_dict(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    bad = {
        ".".join(str(p) for p in k): str(v.dtype)
        for k, v in flat.items()
        if jnp.issubdtype(v.dtype, jnp.floating) and v.dtype != jnp.float32
    }
    if bad:
        warnings.warn(
            "model has non-fp32 master weights (training will be numerically "
            "degraded; set param_dtype=jnp.float32 and use the dtype knob "
            f"for compute instead): {bad}",
            UserWarning,
            stacklevel=3,
        )


def _snapshot_state(module: nnx.Module) -> nnx.State:
    """Full state of ``module``, detached from its live variables.

    ``nnx.state`` alone returns the module's own variables, which keep
    following the module as it trains.

    Parameters
    ----------
    module : nnx.Module
        Module to snapshot.

    Returns
    -------
    nnx.State
        State that later in-place updates of ``module`` leave unchanged. The
        arrays themselves are immutable and are shared, not copied.
    """
    return nnx.state(nnx.clone(module))


def _cast_state_to_target_dtypes(state: nnx.State, target_state: nnx.State) -> nnx.State:
    """Cast ``state``'s leaves to match ``target_state``'s dtypes, in place.

    Old checkpoints (e.g. bf16 master weights from a pre-mixed-precision run)
    must still be restorable into a model whose current dtype is fp32;
    mirrors the ``arr.astype(want.dtype)`` loop already used by
    :func:`gensbi.utils.serialization.load_safetensors`.
    """
    flat = tu.flatten_dict(nnx.to_pure_dict(state))
    target_flat = tu.flatten_dict(nnx.to_pure_dict(target_state))
    new = {}
    for k, arr in flat.items():
        want = target_flat.get(k)
        # Cast only on mismatch: typed PRNG-key leaves (dtype key<fry>) have
        # no astype and always round-trip with their dtype intact.
        if (want is not None and hasattr(arr, "dtype") and hasattr(want, "dtype")
                and arr.dtype != want.dtype):
            new[k] = arr.astype(want.dtype)
        else:
            new[k] = arr
    nnx.replace_by_pure_dict(state, tu.unflatten_dict(new))
    return state


def _plain_scalar(value):
    """``value``, or the Python scalar if it is a NumPy or JAX one (for JSON)."""
    return value.item() if hasattr(value, "item") else value


def _uncommitted(leaf):
    """Copy of an array that is not tied to a device.

    A restored array is committed to one device, and jit rejects it next to
    arrays placed on a mesh; a newly created one is not.
    """
    if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        return jax.random.wrap_key_data(
            _uncommitted(jax.random.key_data(leaf)), impl=jax.random.key_impl(leaf)
        )
    return jnp.asarray(jax.device_get(leaf))


def _is_weights_checkpoint(folder) -> bool:
    """Whether ``folder`` is itself a checkpoint of :class:`AbstractPipeline` weights.

    Tells a step folder from the folder of an ``experiment_id``, which holds
    step folders: both are named by a number. ``folder`` may be a URL.
    """
    return (epath.Path(folder) / "state").is_dir()


class ModelEMA(nnx.Optimizer):
    """
    Exponential Moving Average (EMA) optimizer for maintaining a smoothed version of model parameters.

    This optimizer keeps an exponential moving average of the model parameters, which can help stabilize training
    and improve evaluation performance. The training loop updates the EMA parameters after each weight update.

    Parameters
    ----------
    model : nnx.Module
        The model whose parameters will be tracked.
    tx : optax.GradientTransformation
        The Optax transformation defining the EMA update rule.

    """

    def __init__(
        self,
        model: nnx.Module,
        tx: optax.GradientTransformation,
    ):
        super().__init__(model, tx, wrt=[nnx.Param, nnx.BatchStat])

    def update(self, model, model_orginal: nnx.Module):
        """
        Update the EMA parameters using the current model parameters.
        Parameters
        ----------
        model : nnx.Module
            The model with EMA parameters to be updated.
        model_orginal : nnx.Module
            The original model with current parameters.
        """
        params = nnx.state(model_orginal, self.wrt)
        ema_params = nnx.state(model, self.wrt)
        self.step[...] += 1

        ema_state = optax.EmaState(count=self.step, ema=ema_params)

        _, new_ema_state = self.tx.update(params, ema_state)

        nnx.update(model, new_ema_state.ema)


@nnx.jit
def ema_step(ema_model, model, ema_optimizer: nnx.Optimizer):
    """Update EMA model with current model parameters."""
    ema_optimizer.update(ema_model, model)


def _validate_chunk_size(chunk_size: Optional[int]) -> None:
    """Reject non-positive chunk sizes before any chunk arithmetic."""
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(
            f"chunk_size must be a positive integer or None, got {chunk_size}"
        )


def _condition_extras(model_extras: dict, i: int, n_conditions: int) -> dict:
    """Model extras for condition ``i`` of a batch of conditions.

    The global conditioning vector (``cond_vec``, or its deprecated alias
    ``guidance``) may have one row per condition, of which row ``i`` is taken.
    Every other extra is the same for all conditions: its axes have no known
    meaning here (a raw PRNG key, for example, has shape ``(2,)``).

    Parameters
    ----------
    model_extras : dict
        The caller's model extras.
    i : int
        Index of the condition.
    n_conditions : int
        Number of conditions.

    Returns
    -------
    dict
        A new dict with the extras of condition ``i``.

    Raises
    ------
    ValueError
        If the vector has neither one row nor one row per condition.
    """
    extras = dict(model_extras)
    for name in ("cond_vec", "guidance"):
        vector = extras.get(name)
        if vector is None or jnp.ndim(vector) != 2:
            continue  # a single vector; the model checks its shape
        n_rows = jnp.shape(vector)[0]
        if n_rows not in (1, n_conditions):
            raise ValueError(
                f"`{name}` in model_extras has {n_rows} rows for {n_conditions} "
                "conditions; pass one row per condition, or a single row to share."
            )
        if n_rows > 1:
            extras[name] = jnp.asarray(vector)[i : i + 1]
    return extras


def _sample_concat_axis(sampler_kwargs: dict) -> int:
    """Axis carrying the sample dimension in a sampler's output.

    Solvers stack intermediates along a leading, statically-sized time
    axis, so chunked outputs must concatenate along axis 1 instead of 0.
    Intermediates are requested either explicitly
    (``return_intermediates=True`` — EDM and score-matching methods) or
    implicitly by passing a non-``None`` ``time_grid``
    (``FlowMatchingMethod.build_sampler_fn`` turns intermediates on for
    any explicit time grid).
    """
    if sampler_kwargs.get("return_intermediates", False):
        return 1
    if sampler_kwargs.get("time_grid", None) is not None:
        return 1
    return 0


def _chunked_draw(
    sampler: Callable,
    key: Array,
    nsamples: int,
    chunk_size: Optional[int],
    show_progress_bars: bool = True,
    concat_axis: int = 0,
    sampler_kwargs: Optional[dict] = None,
    pbar=None,
):
    """Draw ``nsamples`` from ``sampler`` in memory-bounded chunks.

    Parameters
    ----------
    sampler : Callable
        ``sampler(key, nsamples, **sampler_kwargs) -> Array``.
    key : jax.random.PRNGKey
        Random key. With no chunking it is passed through UNCHANGED so
        the result is bit-identical to calling ``sampler`` directly.
    nsamples : int
        Total number of samples to draw.
    chunk_size : int or None
        Maximum samples per sampler call. ``None`` (or any value
        ``>= nsamples``) disables chunking.
    show_progress_bars : bool, optional
        Show a tqdm bar over chunks (only when chunking is active and no
        external ``pbar`` is supplied).
    concat_axis : int, optional
        Axis to concatenate chunks along — 0 for plain samples, 1 when
        the sampler returns intermediates with a leading time axis (see
        :func:`_sample_concat_axis`).
    sampler_kwargs : dict, optional
        Extra keyword arguments forwarded to every sampler call
        (e.g. ``{"model_extras": ...}``).
    pbar : tqdm-like, optional
        External progress bar; when given it is updated once per chunk
        and no internal bar is created (used by ``sample_batched`` for a
        single bar across conditions).

    Returns
    -------
    Array
        ``nsamples`` samples, concatenated along ``concat_axis``.
    """
    _validate_chunk_size(chunk_size)
    kwargs = sampler_kwargs or {}

    if chunk_size is None or chunk_size >= nsamples:
        out = sampler(key, nsamples, **kwargs)
        if pbar is not None:
            out = jax.block_until_ready(out)
            pbar.update(1)
        return out

    n_chunks = (nsamples + chunk_size - 1) // chunk_size
    keys = jax.random.split(key, n_chunks)

    own_bar = pbar is None and show_progress_bars
    if own_bar:
        pbar = tqdm(total=n_chunks, desc="Sampling")

    results = []
    remaining = nsamples
    for i in range(n_chunks):
        n_i = min(chunk_size, remaining)
        remaining -= n_i
        chunk = sampler(keys[i], n_i, **kwargs)
        # Wait for the device so the progress bar is accurate and host
        # memory for the next chunk isn't requested while this one runs.
        chunk = jax.block_until_ready(chunk)
        results.append(chunk)
        if pbar is not None:
            pbar.update(1)

    if own_bar:
        pbar.close()

    return jnp.concatenate(results, axis=concat_axis)


class AbstractPipeline(abc.ABC):
    """
    Abstract base class for GenSBI training pipelines.

    This class provides a template for implementing training and evaluation pipelines for conditional generative models.
    Subclasses should implement model creation, default parameter setup, loss function, sampling, and evaluation methods.

    Parameters
    ----------
    train_dataset : iterable or None
        Training dataset, should yield batches of data. May be None for a
        pipeline that is only used for inference (restore or import weights,
        then sample); :meth:`train` then raises ``ValueError``.
    val_dataset : iterable or None
        Validation dataset, should yield batches of data. May be None, as
        ``train_dataset``.
    dim_obs : int
        Dimensionality of the parameter (theta) space.
    dim_cond : int
        Dimensionality of the observation (x) space.
    model : nnx.Module, optional
        The model to be trained. If None, the model is created using `_make_model`.
    params : dict, optional
        Model parameters. If None, uses defaults from `_get_default_params`.
    ch_obs : int, optional
        Number of channels in the observation data. Default is 1.
    ch_cond : int, optional
        Number of channels in the conditional data (if applicable). Default is None.
    training_config : dict, optional
        Training configuration. If None, uses defaults from `get_default_training_config`.
    mesh : jax.sharding.Mesh or None, optional
        Device mesh to place the model, optimizer state and batches on. Also
        accepts ``"auto"`` or a dict of :func:`gensbi.sharding.make_mesh`
        kwargs. If None, falls back to ``training_config["mesh"]``; if that is
        absent too, everything stays on a single device as before.
    sharding_rule : {"replicated", "fsdp", "tensor"} or None, optional
        Logical-to-mesh axis rule used when a mesh is set. If None, falls back
        to ``training_config["sharding_rule"]``, then ``"replicated"``.
        ``"fsdp"`` and ``"tensor"`` are experimental.

    """

    def __init__(
        self,
        model: nnx.Module,
        train_dataset,
        val_dataset,
        dim_obs: int,
        dim_cond: int,
        ch_obs=1,
        ch_cond=None,
        params=None,
        training_config=None,
        mesh=None,
        sharding_rule=None,
    ):
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        # Loaders are optional: an inference-only pipeline (import weights,
        # then sample) has none. train() checks for them.
        self.train_dataset_iter = None if train_dataset is None else iter(train_dataset)
        self.val_dataset_iter = None if val_dataset is None else iter(val_dataset)

        self.dim_obs = dim_obs
        self.dim_cond = dim_cond
        # test test
        # self.dim_joint = dim_obs + dim_cond

        self.ch_obs = ch_obs
        self.ch_cond = ch_cond

        # self.node_ids = None # to be set in subclass
        # self.obs_ids = None # to be set in subclass
        # self.cond_ids = None # to be set in subclass

        self.params = params

        self.training_config = training_config
        if training_config is None:
            self.training_config = self.get_default_training_config()

        self.training_config["min_scale"] = (
            self.training_config["min_lr"] / self.training_config["max_lr"]
            if self.training_config["max_lr"] > 0
            else 0.0
        )

        # Multi-device placement. mesh=None (and no "mesh" key) keeps the
        # single-device path untouched: no device_put, no mesh context.
        self.mesh = resolve_mesh(
            mesh if mesh is not None else self.training_config.get("mesh")
        )
        explicit_rule = sharding_rule or self.training_config.get("sharding_rule")
        self.sharding_rule = explicit_rule or "replicated"
        # Validated with or without a mesh, so a typo fails at construction
        # instead of when a mesh is added later. Touches no arrays.
        if self.sharding_rule not in RULES:
            raise ValueError(
                f"Unknown sharding rule '{self.sharding_rule}'. "
                f"Available rules: {sorted(RULES)}."
            )
        if self.mesh is None and explicit_rule not in (None, "replicated"):
            warnings.warn(
                f"sharding_rule '{self.sharding_rule}' has no effect without a mesh; "
                "pass mesh=... (or set training_config['mesh']) to use it.",
                UserWarning,
                stacklevel=2,
            )
        if self.mesh is not None and self.sharding_rule != "replicated":
            # Warned once here; later placements (optimizer, re-sharding after
            # restores or imports) go through _shard, which stays quiet.
            warnings.warn(
                f"sharding rule '{self.sharding_rule}' is experimental and not covered by "
                "convergence tests; use 'replicated' for production runs.",
                UserWarning,
                stacklevel=2,
            )

        self.model = model
        if model is not None:
            _warn_if_not_fp32_master_weights(model)
            if self.mesh is not None:
                # Place before cloning so the EMA copy inherits the placement.
                self._shard(model)
        self.model_wrapped = None  # to be set in subclass

        if model is None:
            self.ema_model = None
        else:
            self.ema_model = nnx.clone(model)
        self.ema_model_wrapped = None  # to be set in subclass

        self.p0_dist_model = None  # to be set in subclass
        self.loss_fn = None  # to be set in subclass
        self.path = None  # to be set in subclass

        self.train_state = None  # set by train()

        # Used only with checkpoint_training: the validation batch of the first
        # call, which later calls reuse, and its fingerprint.
        self._val_batch = None
        self._val_fingerprint = None
        self._warned_loader_state = False

    @abc.abstractmethod
    def init_pipeline_from_config(
        cls,
        train_dataset,
        val_dataset,
        dim_obs: int,
        dim_cond: int,
        config_path: str,
        checkpoint_dir: str,
    ):
        """
        Initialize the pipeline from a configuration file.

        Parameters
        ----------
        train_dataset : iterable
            Training dataset.
        val_dataset : iterable
            Validation dataset.
        dim_obs : int
            Dimensionality of the parameter (theta) space.
        dim_cond : int
            Dimensionality of the observation (x) space.
        config_path : str
            Path to the configuration file.
        checkpoint_dir : str
            Directory for saving checkpoints.

        Returns
        -------
        pipeline : AbstractPipeline
            An instance of the pipeline initialized from the configuration.
        """
        ...  # pragma: no cover

    @abc.abstractmethod
    def _make_model(self, params):
        """
        Create and return the model to be trained.
        """
        ...  # pragma: no cover

    def _shard(self, node) -> None:
        """Place ``node`` on the mesh with the pipeline's rule.

        ``shard_model`` warns that non-replicated rules are experimental on
        every call; the pipeline already warned once at construction, so that
        warning is silenced here. Fallback warnings still come through.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"sharding rule '.*' is experimental")
            shard_model(node, self.mesh, self.sharding_rule)

    def _reshard(self, *nodes) -> None:
        """Re-place nodes on the mesh (no-op without one).

        Idempotent fix-up for code paths that write fresh, single-device
        arrays into the model state (buffer writes, imports). With no
        ``nodes``, re-places both ``model`` and ``ema_model``.
        """
        if self.mesh is None:
            return
        for node in nodes or (self.model, self.ema_model):
            if node is not None:
                self._shard(node)

    def _prepare_batch(self, batch, what: str):
        """Place a batch on the mesh, sharding its leading axis.

        Parameters
        ----------
        batch : pytree
            Batch as yielded by a data loader.
        what : str
            Loader label (``"train"`` or ``"validation"``) used in the
            divisibility error. Every batch is checked, so a short final
            batch fails with that error rather than inside ``device_put``.

        Returns
        -------
        pytree
            ``batch`` itself when no mesh is set, otherwise a copy whose
            array leaves are sharded over the data-parallel mesh axes.
        """
        if self.mesh is None:
            return batch
        check_batch_divisible(batch, self.mesh, what)
        return shard_batch(batch, self.mesh)

    def _sharded_init(self, draw, key, nsamples):
        """Draw a sampler's initial state, padded and placed on the mesh.

        Parameters
        ----------
        draw : Callable
            ``draw(key, n) -> x_init`` with ``n`` rows along axis 0.
        key : jax.random.PRNGKey
            Key passed to ``draw`` unchanged.
        nsamples : int
            Number of samples requested.

        Returns
        -------
        x_init : Array
            ``draw(key, nsamples)`` when no mesh is set. With a mesh,
            ``draw(key, n_pad)`` sharded over the data-parallel axes, where
            ``n_pad`` is ``nsamples`` rounded up to a multiple of the
            data-parallel size (the extra rows are discarded by
            :meth:`_trim`).
        n_pad : int
            Number of rows actually drawn.
        """
        if self.mesh is None:
            return draw(key, nsamples), nsamples
        n_pad, _ = pad_for_mesh(nsamples, self.mesh)
        return shard_sample_init(draw(key, n_pad), self.mesh), n_pad

    def _replicate(self, tree):
        """Replicate the array leaves of ``tree`` over the mesh (no-op without one).

        Sampler extras (condition, node ids, masks) are not split over the
        batch; replicating them also moves arrays committed to a single
        device, which jit would otherwise reject next to mesh-placed inputs.
        """
        if self.mesh is None:
            return tree
        return replicate(tree, self.mesh)

    def _place_batch_or_replicate(self, x):
        """Place a batch of rows ``x`` on the mesh (no-op without one).

        With a mesh ``x`` is sharded over the batch axes when its leading
        size is a multiple of the data-parallel size, and replicated
        otherwise (no padding here). Used for inputs evaluated row by row,
        such as a flow condition repeated per sample or the points passed
        to a log-probability function.
        """
        if self.mesh is None:
            return x
        if jnp.shape(x)[0] % batch_size_divisor(self.mesh):
            return self._replicate(x)
        return shard_sample_init(x, self.mesh)

    def _trim(self, out, nsamples, axis):
        """Keep the first ``nsamples`` entries of ``out`` along ``axis``.

        ``axis`` is the sample axis (0, or 1 when the sampler returns
        intermediates, see :func:`_sample_concat_axis`). ``out`` is returned
        as is when it holds exactly ``nsamples`` entries.
        """
        if out.shape[axis] == nsamples:
            return out
        return jax.lax.slice_in_dim(out, 0, nsamples, axis=axis)

    def _get_ema_optimizer(self):
        """
        Construct the EMA optimizer for maintaining an exponential moving average of model parameters.
        Returns
        -------
        ema_optimizer : ModelEMA
            The EMA optimizer instance.
        """
        ema_tx = optax.ema(self.training_config["ema_decay"])
        ema_optimizer = ModelEMA(self.ema_model, ema_tx)
        return ema_optimizer

    def _get_lr_schedule(self):
        """
        Construct the learning rate schedule: linear warm-up, constant, cosine decay.

        ``training_config["warmup_steps"]`` and ``training_config["nsteps"]``
        are counted in weight updates, as is the argument of the schedule.

        Returns
        -------
        schedule : optax.Schedule
            Learning rate as a function of the weight-update index.
        """
        warmup_steps = self.training_config["warmup_steps"]
        nsteps = self.training_config["nsteps"]
        max_lr = self.training_config["max_lr"]
        min_lr = self.training_config["min_lr"]

        # we define the following schedule using join schedules: warmup for warmup_steps, then constant LR until decay_transition * nsteps, then cosine decay to min_lr
        decay_transition = self.training_config["decay_transition"]

        warmup_schedule = optax.linear_schedule(
            init_value=1e-7, end_value=max_lr, transition_steps=warmup_steps
        )
        constant_schedule = optax.constant_schedule(value=max_lr)
        decay_schedule = optax.cosine_decay_schedule(
            init_value=max_lr,
            decay_steps=int((1 - decay_transition) * nsteps),
            alpha=min_lr / max_lr,
        )
        schedule = optax.join_schedules(
            schedules=[
                warmup_schedule,
                constant_schedule,
                decay_schedule,
            ],
            boundaries=[warmup_steps, int(decay_transition * nsteps)],
        )

        return schedule

    def _get_optimizer(self):
        """
        Construct the optimizer for training, including learning rate scheduling and gradient clipping.

        Returns
        -------
        optimizer : nnx.Optimizer
            The optimizer instance for the model.
        """
        schedule = self._get_lr_schedule()

        # define the weight decay mask to avoid applying weight decay to bias and norm parameters
        def decay_mask_fn(params):
            return jax.tree_util.tree_map(lambda x: x.ndim > 1, params)

        opt = optax.chain(
            optax.adaptive_grad_clip(10.0),
            optax.adamw(schedule, mask=decay_mask_fn),
        )
        if self.training_config["multistep"] > 1:
            opt = optax.MultiSteps(opt, self.training_config["multistep"])

        optimizer = nnx.Optimizer(self.model, opt, wrt=nnx.Param)
        return optimizer

    @abc.abstractmethod
    def get_default_params(cls, dim_obs, dim_cond, ch_obs, ch_cond):
        raise NotImplementedError(
            "Default parameters not implemented for ConditionalFlowPipeline."
        )

    @classmethod
    def get_default_training_config(cls):
        """
        Return a dictionary of default training configuration parameters.

        Returns
        -------
        training_config : dict
            Default training configuration.
        """
        training_config = {}

        training_config["nsteps"] = 50_000

        training_config["ema_decay"] = 0.999
        
        training_config["decay_transition"] = 0.80
        training_config["warmup_steps"] = 500

        training_config["max_lr"] = 1e-4
        training_config["min_lr"] = 1e-6
        training_config["val_every"] = 100
        training_config["early_stopping"] = True
        training_config["experiment_id"] = 1
        training_config["multistep"] = 1
        training_config["checkpoint_dir"] = os.path.join(os.getcwd(), "checkpoints")
        training_config["val_error_ratio"] = 1.3

        return training_config

    def update_training_config(self, new_config):
        """
        Update the training configuration with new parameters.

        Parameters
        ----------
        new_config : dict
            New training configuration parameters.
        """
        self.training_config.update(new_config)
        self.training_config["min_scale"] = (
            self.training_config["min_lr"] / self.training_config["max_lr"]
            if self.training_config["max_lr"] > 0
            else 0.0
        )
        return

    # def update_params(self, new_params):
    #     """
    #     Update the model parameters and re-initialize the model.

    #     Parameters
    #     ----------
    #     new_params : dict
    #         New model parameters.
    #     """
    #     self.params = new_params
    #     self.model = self._make_model(self.params)
    #     self.model_wrapped = None  # to be set in subclass
    #     return

    @abc.abstractmethod
    def get_loss_fn(self):
        """
        Return the loss function for training/validation.
        """
        ...  # pragma: no cover

    def get_train_step_fn(self, loss_fn):
        """
        Return the training step function, which performs a single optimization step.

        Returns
        -------
        train_step : Callable
            JIT-compiled training step function.
        """

        @nnx.jit
        def train_step(model, optimizer, batch, key: jax.random.PRNGKey):
            """Perform single training step with gradient update."""
            loss, grads = nnx.value_and_grad(loss_fn)(model, batch, key)
            optimizer.update(model, grads, value=loss)
            return loss

        return train_step

    def get_val_step_fn(self, loss_fn):
        """
        Return the validation step function, which performs a single optimization step.

        Returns
        -------
        val_step : Callable
            JIT-compiled validation step function.
        """

        @nnx.jit
        def val_step(model, batch, key: jax.random.PRNGKey):
            """Compute validation loss for a batch."""
            loss = loss_fn(model, batch, key)
            return loss

        return val_step

    def _checkpoint_dir(self) -> str:
        """Absolute path of ``training_config["checkpoint_dir"]``.

        orbax refuses a relative path, but only when it writes the weights. A
        URL such as ``gs://bucket/run`` is not a path and stays as it is.
        """
        checkpoint_dir = str(self.training_config["checkpoint_dir"])
        if "://" in checkpoint_dir:
            return checkpoint_dir
        return os.path.abspath(checkpoint_dir)

    def _has_training_checkpoint(self, experiment_id) -> bool:
        """Whether there is a training checkpoint of ``experiment_id``."""
        return latest_training_step(self._checkpoint_dir(), experiment_id) is not None

    def save_model(self, experiment_id=None):
        """
        Save model and EMA model checkpoints.

        An existing checkpoint is never overwritten. The ids can be saved in any
        order.

        Parameters
        ----------
        experiment_id : int, optional
            Experiment identifier. If None, uses training_config value.

        Warns
        -----
        UserWarning
            If ``checkpoint_dir`` or its ``ema`` folder already holds a
            checkpoint with this id. Nothing is saved then, as a new model next
            to an old EMA model would be a mixture of two trainings.
        """
        if experiment_id is None:
            experiment_id = self.training_config["experiment_id"]

        missing = self._missing_final_checkpoints(experiment_id)
        if len(missing) < 2:
            checkpoint_dir = self._checkpoint_dir()
            warnings.warn(
                f"{checkpoint_dir} already holds a final checkpoint of "
                f"experiment_id={experiment_id}: it is kept, and this model is not "
                "saved. Call save_model with another experiment_id, or remove the "
                f"old checkpoint ({experiment_id}/ and ema/{experiment_id}/) and "
                "call it again.",
                UserWarning,
                stacklevel=2,
            )
            return
        self._write_final_checkpoints(missing, experiment_id)

    def _final_models(self) -> dict:
        """The model that belongs into each folder of final checkpoints."""
        checkpoint_dir = self._checkpoint_dir()
        return {
            checkpoint_dir: self.model,
            os.path.join(checkpoint_dir, "ema"): self.ema_model,
        }

    def _missing_final_checkpoints(self, experiment_id) -> dict:
        """The final checkpoints that do not exist under ``experiment_id``.

        Parameters
        ----------
        experiment_id : int
            Experiment identifier.

        Returns
        -------
        dict of str to nnx.Module
            The part of :meth:`_final_models` whose folders lack this id.
        """
        return {
            folder: model
            for folder, model in self._final_models().items()
            if int(experiment_id) not in checkpoint_steps(folder)
        }

    def _read_weights(self, folder, step: int, model: nnx.Module) -> nnx.State:
        """Read a checkpoint of weights, without changing the model.

        Parameters
        ----------
        folder : str
            Folder that holds one checkpoint per step.
        step : int
            The step, or the ``experiment_id`` of a final checkpoint.
        model : nnx.Module
            Model of the structure, dtypes and placement to restore into.

        Returns
        -------
        nnx.State
            The restored state.
        """
        template = nnx.state(model)
        with ocp.CheckpointManager(
            folder, options=ocp.CheckpointManagerOptions(read_only=True)
        ) as manager:
            restored = manager.restore(
                step,
                args=ocp.args.Composite(state=ocp.args.StandardRestore(item=template)),
            )
        return _cast_state_to_target_dtypes(restored["state"], template)

    def _final_checkpoint_equals(self, folder, experiment_id, model) -> bool:
        """Whether a final checkpoint holds the current weights of ``model``.

        Parameters
        ----------
        folder : str
            One of the folders of :meth:`_final_models`.
        experiment_id : int
            Experiment identifier.
        model : nnx.Module
            The model that belongs there.

        Returns
        -------
        bool
            False also if the checkpoint cannot be read into the model or
            compared with it. The state of random number generators does not
            count.
        """
        saved = nnx.clone(model)
        try:
            nnx.update(saved, self._read_weights(folder, experiment_id, model))
            weights = [
                jax.tree.leaves(nnx.state(node, nnx.Not(nnx.RngState)))
                for node in (saved, model)
            ]
            return all(np.array_equal(a, b) for a, b in zip(*weights))
        except Exception as exc:  # orbax has no common error for a bad item
            tqdm.write(
                f"could not compare the final checkpoint {experiment_id} in {folder} "
                f"with the model: {exc}"
            )
            return False

    def _write_final_checkpoints(self, models: dict, experiment_id) -> None:
        """Write final checkpoints that do not exist yet.

        Parameters
        ----------
        models : dict of str to nnx.Module
            Result of :meth:`_missing_final_checkpoints`.
        experiment_id : int
            Experiment identifier.
        """
        for folder, model in models.items():
            epath.Path(folder).mkdir(parents=True, exist_ok=True)
            manager = ocp.CheckpointManager(
                folder,
                options=ocp.CheckpointManagerOptions(
                    max_to_keep=None,
                    keep_checkpoints_without_metrics=True,
                    create=True,
                ),
            )
            _, state = nnx.split(model)
            # The id is a label, not a step: without force, orbax skips one that
            # is below the highest in the folder.
            manager.save(
                experiment_id,
                args=ocp.args.Composite(state=ocp.args.StandardSave(state)),
                force=True,
            )
            manager.close()

        print("Saved model to checkpoint")

    def _save_intermediate_checkpoint(self, checkpoint_manager, checkpoint_manager_ema, step):
        """Save an intermediate (mid-training) model + EMA checkpoint.

        Distinct from :meth:`save_model`: writes to ``wip/<experiment_id>`` and
        ``wip_ema/<experiment_id>`` (never the final-checkpoint path/step key) so a
        wall-time kill mid-save can never corrupt or shadow the final
        checkpoint that eval restores. ``checkpoint_manager`` /
        ``checkpoint_manager_ema`` are long-lived managers (``max_to_keep``
        rotates old intermediates away automatically); orbax writes are
        atomic (tmp dir + rename), so a kill mid-save always leaves the
        previous intermediate intact.

        ``CheckpointManager.save`` returns ``False`` (and does nothing) when
        orbax's ``should_save(step)`` says no -- e.g. ``step`` is not past
        the manager's last-seen step, which would otherwise silently no-op
        every save on a resubmission into a directory with leftover state
        higher than the new run's steps. :meth:`_open_intermediate_managers`
        clears them up front specifically to keep this from happening; this is a
        belt-and-braces check so a `False` return is never reported as a
        success.
        """
        _, state = nnx.split(self.model)
        saved = checkpoint_manager.save(
            step,
            args=ocp.args.Composite(state=ocp.args.StandardSave(state)),
        )

        _, ema_state = nnx.split(self.ema_model)
        saved_ema = checkpoint_manager_ema.save(
            step,
            args=ocp.args.Composite(state=ocp.args.StandardSave(ema_state)),
        )

        # Block until the async write actually lands on disk before logging
        # success, so the log line is a truthful durability claim.
        checkpoint_manager.wait_until_finished()
        checkpoint_manager_ema.wait_until_finished()

        if saved is False or saved_ema is False:
            warnings.warn(
                f"intermediate checkpoint save at step {step} was skipped "
                "by orbax (CheckpointManager.save returned False) -- no "
                "checkpoint was written for this step",
                UserWarning,
                stacklevel=2,
            )
        else:
            tqdm.write(f"saved intermediate checkpoint @ step {step}")
        return

    def _open_intermediate_managers(self) -> tuple:
        """Open the managers of the ``wip`` checkpoints for a new training.

        They write to ``wip/<experiment_id>`` and ``wip_ema/<experiment_id>``.
        Checkpoints left there by an earlier attempt are removed: the training
        starts again from step 0, and orbax would skip every save up to the
        highest step in the folder, and rotate out the new ones first.

        Returns
        -------
        tuple of ocp.CheckpointManager
            Those of the model and of the EMA model; the caller closes them.

        Raises
        ------
        ValueError
            If one of the folders is a checkpoint of an earlier GenSBI version,
            whose step equals the ``experiment_id``.
        """
        experiment_id = self.training_config["experiment_id"]
        checkpoint_dir = self._checkpoint_dir()
        folders = [
            os.path.join(checkpoint_dir, name, str(experiment_id))
            for name in ("wip", "wip_ema")
        ]
        for folder in folders:
            if _is_weights_checkpoint(folder):
                raise ValueError(
                    f"{folder} is an intermediate checkpoint of an earlier GenSBI "
                    f"version, so those of experiment_id={experiment_id} cannot be "
                    "written there. Use another experiment_id, or move the old "
                    "checkpoint elsewhere."
                )

        stale = [checkpoint_steps(folder) for folder in folders]
        if any(stale):
            tqdm.write(
                f"clearing {max(map(len, stale))} stale intermediate checkpoints "
                "from a previous attempt"
            )
        for folder, steps in zip(folders, stale):
            for step in steps:
                (epath.Path(folder) / str(step)).rmtree()
            epath.Path(folder).mkdir(parents=True, exist_ok=True)
        return tuple(
            ocp.CheckpointManager(
                folder,
                options=ocp.CheckpointManagerOptions(
                    max_to_keep=2,
                    keep_checkpoints_without_metrics=True,
                    create=True,
                    cleanup_tmp_directories=True,
                ),
            )
            for folder in folders
        )

    def _find_intermediate_checkpoints(self) -> tuple:
        """Find the ``wip`` checkpoints to use for the current ``experiment_id``.

        Returns
        -------
        subfolder : tuple of str
            Where they are inside ``wip`` and ``wip_ema``: in the folder of the
            ``experiment_id``, or, if there are none, directly in them, where
            earlier GenSBI versions wrote them. It is then empty.
        steps : list of int
            The steps present in both, in increasing order; empty if there are
            none at all.
        """
        def complete_steps(*subfolder):
            # a job killed between the two saves leaves a step in one of them only
            steps = [
                {
                    step
                    for step in checkpoint_steps(folder)
                    if _is_weights_checkpoint(os.path.join(folder, str(step)))
                }
                for folder in (
                    os.path.join(self._checkpoint_dir(), name, *subfolder)
                    for name in ("wip", "wip_ema")
                )
            ]
            return sorted(set.intersection(*steps))

        experiment_id = str(self.training_config["experiment_id"])
        steps = complete_steps(experiment_id)
        if steps:
            return (experiment_id,), steps
        return (), complete_steps()

    def restore_model(self, experiment_id=None):
        """
        Restore model and EMA model from checkpoints.

        Parameters
        ----------
        experiment_id : str, optional
            Experiment identifier. If None, uses training_config value.
        """
        if experiment_id is None:
            experiment_id = self.training_config["experiment_id"]

        graphdef, model_state = nnx.split(self.model)

        with ocp.CheckpointManager(
            self._checkpoint_dir(),
            options=ocp.CheckpointManagerOptions(read_only=True),
        ) as read_mgr:
            restored = read_mgr.restore(
                experiment_id,
                args=ocp.args.Composite(
                    state=ocp.args.StandardRestore(item=model_state)
                ),
            )
        _cast_state_to_target_dtypes(restored["state"], model_state)
        self.model = nnx.merge(graphdef, restored["state"])

        # restore the ema model
        graphdef, model_state_ema = nnx.split(self.ema_model)

        with ocp.CheckpointManager(
            os.path.join(self._checkpoint_dir(), "ema"),
            options=ocp.CheckpointManagerOptions(read_only=True),
        ) as read_mgr_ema:
            restored_ema = read_mgr_ema.restore(
                experiment_id,
                args=ocp.args.Composite(
                    state=ocp.args.StandardRestore(item=model_state_ema)
                ),
            )
        _cast_state_to_target_dtypes(restored_ema["state"], model_state_ema)
        self.ema_model = nnx.merge(graphdef, restored_ema["state"])

        self.model.eval()
        self.ema_model.eval()

        # wrap models
        self._reshard()
        self._wrap_model()

        print("Restored model from checkpoint")
        return

    def restore_intermediate(self, step=None):
        """Restore model and EMA model from an intermediate checkpoint.

        An intermediate checkpoint is one written while training: the final
        checkpoint of :meth:`save_model` is read by :meth:`restore_model`
        instead. This is the way to the weights after a job was killed or
        stopped before its end.

        Only checkpoints of ``training_config["experiment_id"]`` are looked at.
        If it has training checkpoints (``training/<experiment_id>``, written
        with ``checkpoint_training``), their model and EMA weights are loaded.
        Otherwise the weights in ``wip/<experiment_id>`` and
        ``wip_ema/<experiment_id>``, written with ``checkpoint_every`` alone, are
        read. If there are none either, those that earlier GenSBI versions wrote
        directly into ``wip`` and ``wip_ema`` are read; these carry no
        ``experiment_id``, which is printed. Nothing on disk is changed, and the
        pipeline needs no data loaders.

        Parameters
        ----------
        step : int, optional
            Checkpoint to restore, by the number in its folder name. A training
            checkpoint is labelled with the number of weight updates completed;
            one in ``wip`` with the index of its weight update, counted from 0,
            which is one less (``checkpoint_every=100`` writes ``wip`` steps
            100, 200, ... after 101, 201, ... updates). If None (default), the
            newest one; of the training checkpoints, the newest that can be
            read.

        Returns
        -------
        step : int
            The step that was actually restored (useful when ``step=None``).

        Raises
        ------
        FileNotFoundError
            If there is no intermediate checkpoint, or none at ``step`` in the
            first of the three places that holds any. A step in only one of
            ``wip`` and ``wip_ema`` does not count.
        ValueError
            If there are training checkpoints but their weights cannot be read
            into this model, or one was written in a newer format.
        """
        checkpoint_dir = self._checkpoint_dir()
        experiment_id = self.training_config["experiment_id"]
        if self._has_training_checkpoint(experiment_id):
            return self._restore_from_training_checkpoint(step)

        subfolder, steps = self._find_intermediate_checkpoints()
        if not steps:
            raise FileNotFoundError(
                f"no intermediate checkpoints of experiment_id={experiment_id} "
                f"found in {checkpoint_dir}"
            )
        wip_dir = os.path.join(checkpoint_dir, "wip", *subfolder)
        wip_dir_ema = os.path.join(checkpoint_dir, "wip_ema", *subfolder)
        if step is None:
            step = steps[-1]
        elif step not in steps:
            raise FileNotFoundError(
                f"no intermediate checkpoint at step {step} under {wip_dir}; "
                f"steps there: {steps}"
            )

        # both are read before anything is replaced
        state = self._read_weights(wip_dir, step, self.model)
        ema_state = self._read_weights(wip_dir_ema, step, self.ema_model)
        self.model = nnx.merge(nnx.graphdef(self.model), state)
        self.ema_model = nnx.merge(nnx.graphdef(self.ema_model), ema_state)

        self.model.eval()
        self.ema_model.eval()

        # wrap models
        self._reshard()
        self._wrap_model()

        print(f"Restored model from intermediate checkpoint @ step {step}")
        if not subfolder:
            print(
                f"{os.path.join(wip_dir, str(step))} was written by an earlier GenSBI "
                "version and carries no experiment_id: it may belong to another "
                f"experiment than {experiment_id}"
            )
        return step

    def _restore_from_training_checkpoint(self, step: Optional[int]) -> int:
        """The part of :meth:`restore_intermediate` that reads ``training/``."""
        checkpoint_dir = self._checkpoint_dir()
        experiment_id = self.training_config["experiment_id"]
        nodes = {"model": self.model, "ema_model": self.ema_model}
        try:
            step, states, _, _ = read_training_checkpoint(
                checkpoint_dir,
                experiment_id,
                {name: nnx.state(node) for name, node in nodes.items()},
                step=step,
            )
        except ValueError as error:
            # Only the error for unreadable checkpoints has a cause; it advises
            # this very method. The one for a newer format can stand as it is.
            if error.__cause__ is None:
                raise
            which = "checkpoints" if step is None else f"checkpoint at step {step}"
            raise ValueError(
                f"no weights can be read from the training {which} in "
                f"{training_dir(checkpoint_dir, experiment_id)}: either the model differs from the saved one, "
                "or the files are damaged, or there was not enough memory to read "
                "them"
            ) from error
        for name, restored in states.items():
            node = nodes[name]
            nnx.update(node, _cast_state_to_target_dtypes(restored, nnx.state(node)))

        self.model.eval()
        self.ema_model.eval()

        # wrap models
        self._reshard()
        self._wrap_model()

        print(f"Restored model from training checkpoint @ step {step}")
        return step

    def export_safetensors(self, path, *, ema=True, metadata=None, wrt=None):
        """Export trained weights to a single ``.safetensors`` file.

        Thin wrapper over :func:`gensbi.utils.serialization.save_safetensors`.

        Parameters
        ----------
        path : str | os.PathLike
            Destination ``.safetensors`` file.
        ema : bool, optional
            If True (default), export the EMA model: usually the weights you
            want for inference and for sharing. If False, export the primary
            model.
        metadata : mapping, optional
            Extra provenance stored in the file header.
        wrt : nnx filter, optional
            Restrict the saved variable collections (e.g. ``nnx.Param``).
            Default saves every variable except RNG state, which is never
            written.
        """
        model = self.ema_model if ema else self.model
        save_safetensors(model, path, metadata=metadata, wrt=wrt)

    def import_safetensors(self, path, *, ema=True, strict=True, wrt=None):
        """Load weights from a ``.safetensors`` file into this pipeline in place.

        Thin wrapper over :func:`gensbi.utils.serialization.load_safetensors`
        that then finishes like :meth:`restore_model`: both models are put in
        eval mode and wrapped, so the pipeline can sample right away. A
        pipeline built without data loaders (``train_dataset=None``,
        ``val_dataset=None``) can therefore go straight from a weights file
        to :meth:`sample`.

        Only one of the two models is loaded per call. To sample with both
        ``use_ema=True`` and ``use_ema=False``, import a file into each;
        the model that was not imported keeps the weights it had.

        Parameters
        ----------
        path : str | os.PathLike
            Source ``.safetensors`` file.
        ema : bool, optional
            If True (default), load into the EMA model, otherwise into the
            primary model.
        strict : bool, optional
            If True (default), the file's key set must equal the model's.
        wrt : nnx filter, optional
            Restrict the variable collections that are loaded and compared;
            pass the filter the file was exported with. RNG state is never
            loaded.
        """
        model = self.ema_model if ema else self.model
        load_safetensors(model, path, strict=strict, wrt=wrt)

        self.model.eval()
        self.ema_model.eval()

        self._reshard(model)
        self._wrap_model()

    @abc.abstractmethod
    def _wrap_model(self):
        """
        Wrap the model for evaluation (either using JointWrapper or ConditionalWrapper).
        """
        ...  # pragma: no cover

    def _restore_best_state(self, best_state, best_state_ema):
        """Restore the best model and EMA states (used after early stopping).

        Parameters
        ----------
        best_state : nnx.State
            Best model state recorded during training.
        best_state_ema : nnx.State
            Best EMA model state recorded during training.
        """
        # In place, so that the model the caller passed in gets them as well.
        nnx.update(self.model, best_state)
        nnx.update(self.ema_model, best_state_ema)

    def _run_validation(self, val_step, batch_val, rng_val, min_val,
                        best_state, best_state_ema, counter, val_error_ratio,
                        loss_array, val_loss_array, l_train):
        """Run a validation step and update early-stopping bookkeeping.

        Parameters
        ----------
        val_step : Callable
            Validation step function.
        batch_val : Any
            Fixed validation batch.
        rng_val : jax.random.PRNGKey
            Fixed validation RNG key.
        min_val : float
            Best validation loss seen so far.
        best_state : nnx.State or None
            Current best model state. Only recorded if
            ``training_config["early_stopping"]`` is on, as is ``best_state_ema``.
        best_state_ema : nnx.State or None
            Current best EMA model state.
        counter : int
            Early-stopping patience counter.
        val_error_ratio : float
            Threshold ratio for incrementing the counter.
        loss_array : list
            Training loss history (mutated in place).
        val_loss_array : list
            Validation loss history (mutated in place).
        l_train : float
            Current smoothed training loss.

        Returns
        -------
        l_val : float
            Validation loss for this step.
        ratio : float
            Ratio of current validation loss to best.
        min_val : float
            Updated best validation loss.
        best_state : nnx.State or None
            Updated best model state.
        best_state_ema : nnx.State or None
            Updated best EMA model state.
        counter : int
            Updated early-stopping counter.
        """
        # Use a fixed val batch and rng for validation, to avoid noise
        l_val = val_step(self.model, batch_val, rng_val)

        ratio = l_val / min_val
        if ratio > val_error_ratio:
            counter += 1
        else:
            counter = 0

        loss_array.append(l_train)
        val_loss_array.append(l_val)

        if l_val < min_val:
            min_val = l_val
            if self.training_config["early_stopping"]:
                best_state = _snapshot_state(self.model)
                best_state_ema = _snapshot_state(self.ema_model)

        return l_val, ratio, min_val, best_state, best_state_ema, counter

    def _checkpoint_every(self) -> int:
        """Interval of the intermediate checkpoints, in weight updates.

        Returns
        -------
        int
            ``training_config["checkpoint_every"]``, else its alias
            ``"save_every"``, else 0 (no intermediate checkpoints).

        Raises
        ------
        ValueError
            If both keys are set and differ.
        """
        every = self.training_config.get("checkpoint_every")
        alias = self.training_config.get("save_every")
        if every is not None and alias is not None and every != alias:
            raise ValueError(
                f"training_config has checkpoint_every={every} and "
                f"save_every={alias}; they are the same setting, so set only one"
            )
        return every or alias or 0

    def _init_train_state(self, rngs: nnx.Rngs, target: int) -> TrainState:
        """Create the state of a training that starts at step 0.

        Parameters
        ----------
        rngs : nnx.Rngs
            Random number generators of the training; the validation key is
            drawn from them.
        target : int
            Number of weight updates at which the training ends.

        Returns
        -------
        TrainState
            New optimizers, and with ``training_config["early_stopping"]`` on
            the current weights as the best ones so far. ``min_val`` is not set:
            it takes a validation batch.
        """
        optimizer = self._get_optimizer()
        ema_optimizer = self._get_ema_optimizer()
        if self.mesh is not None:
            # Optimizer state normally inherits the parameters' placement
            # (optax zeros_like); this catches transforms that allocate with
            # jnp.zeros(shape) instead.
            self._shard(optimizer)
            self._shard(ema_optimizer)

        state = TrainState(
            optimizer=optimizer,
            ema_optimizer=ema_optimizer,
            rngs=rngs,
            rng_val=rngs.val_step(),
            target=target,
        )
        # The best weights so far. Only early stopping uses them, and they keep a
        # second copy of the parameters in memory.
        if self.training_config["early_stopping"]:
            state.best_state = _snapshot_state(self.model)
            state.best_state_ema = _snapshot_state(self.ema_model)
        return state

    def _val_error_ratio(self) -> float:
        """Validation-loss ratio above which early stopping loses patience."""
        return self.training_config.get("val_error_ratio", 1.3)

    def _check_resume_arguments(
        self,
        checkpoint_training: bool,
        stop_at: Optional[int],
        extend_from: Optional[int],
        target: int,
    ) -> None:
        """Check the arguments of a split training before anything is drawn or written.

        Parameters
        ----------
        checkpoint_training : bool
            Whether the training is saved and resumed.
        stop_at : int or None
            Number of weight updates of a planned stop.
        extend_from : int or None
            The ``experiment_id`` of the training to extend.
        target : int
            Number of weight updates at which the training ends.

        Raises
        ------
        ValueError
            If ``stop_at`` or ``extend_from`` is given with the switch off, if
            ``stop_at`` is outside ``(0, target)``, if ``extend_from`` is the
            current ``experiment_id`` or a key of ``training_config``, if the
            switch is on and ``checkpoint_dir`` is a URL, or if the switch is off
            and this ``experiment_id`` has training checkpoints.
        """
        experiment_id = self.training_config["experiment_id"]
        if "extend_from" in self.training_config:
            # ignoring it would start a new training from step 0
            raise ValueError(
                "extend_from is not a key of training_config. Give it to the "
                "training instead: train(..., "
                f"extend_from={self.training_config['extend_from']})"
            )
        if checkpoint_training:
            if "://" in self._checkpoint_dir():
                raise ValueError(
                    f"checkpoint_training needs a folder on a file system, and "
                    f"checkpoint_dir is {self._checkpoint_dir()}"
                )
            if stop_at is not None and not 0 < stop_at < target:
                raise ValueError(
                    f"stop_at={stop_at} must be above 0 and below the length of "
                    f"the training ({target} weight updates)"
                )
            if extend_from is not None and extend_from == experiment_id:
                raise ValueError(
                    f"extend_from={extend_from} is the experiment_id of this call. "
                    "A training continues its own checkpoints without extend_from; "
                    "to extend it as a new one, set another experiment_id"
                )
            return

        for name, value in (("stop_at", stop_at), ("extend_from", extend_from)):
            if value is not None:
                raise ValueError(
                    f"{name} needs checkpoint_training=True: only a training "
                    "checkpoint can be continued"
                )
        if (
            self.training_config.get("checkpoint_dir") is not None
            and self._has_training_checkpoint(experiment_id)
        ):
            raise ValueError(
                f"{training_dir(self._checkpoint_dir(), experiment_id)} holds training "
                "checkpoints, but checkpoint_training is off and this run would "
                "start again from step 0. Set checkpoint_training=True to continue "
                "that training. To start a new one, use another experiment_id or "
                "checkpoint_dir, or remove the folder."
            )

    def _get_validation_batch(self, keep: bool):
        """The fixed batch of the validations, placed on the mesh.

        Parameters
        ----------
        keep : bool
            Draw a batch only the first time and return the same one in later
            calls, as the stored ``min_val`` refers to it. If False, every call
            draws a new batch and none is kept.

        Returns
        -------
        pytree
            The validation batch.
        """
        if not keep:
            return self._prepare_batch(next(self.val_dataset_iter), "validation")
        if self._val_batch is None:
            batch = next(self.val_dataset_iter)
            # before the placement, on which the last bits of a sum depend
            self._val_fingerprint = batch_fingerprint(batch)
            self._val_batch = self._prepare_batch(batch, "validation")
        return self._val_batch

    def _loader_has_position(self) -> bool:
        """Whether the training iterator can tell and change its position."""
        loader = self.train_dataset_iter
        return hasattr(loader, "get_state") and hasattr(loader, "set_state")

    def _get_loader_state(self) -> Optional[dict]:
        """Position of the training iterator in a JSON-serializable form.

        Returns
        -------
        dict or None
            None if the iterator has no position, or if it cannot be stored;
            the latter gives a ``UserWarning``, once per pipeline.
        """
        if not self._loader_has_position():
            return None
        try:
            return encode_loader_state(self.train_dataset_iter.get_state())
        except Exception as exc:  # any iterator, so any error
            if not self._warned_loader_state:
                self._warned_loader_state = True
                warnings.warn(
                    "the position of the training data iterator cannot be stored "
                    f"({exc}); a resumed training will take the data from wherever "
                    "its loader starts",
                    UserWarning,
                    stacklevel=2,
                )
            return None

    def _set_loader_state(self, encoded: dict) -> None:
        """Move the training iterator to a stored position.

        If that is not possible, the iterator stays where it was.

        Parameters
        ----------
        encoded : dict
            Result of :meth:`_get_loader_state`.

        Raises
        ------
        RuntimeError
            If the position cannot be set and the previous one cannot be set
            again, so that the iterator is in an unknown state.

        Warns
        -----
        UserWarning
            If the position cannot be set.
        """
        loader = self.train_dataset_iter
        problem = None
        if not self._loader_has_position():
            problem = "it has no get_state and set_state"
        else:
            try:
                before = loader.get_state()
            except Exception as exc:  # any iterator, so any error
                problem = exc
            else:
                try:
                    loader.set_state(decode_loader_state(encoded))
                except Exception as exc:
                    problem = exc
                    # a failed set_state may have moved the iterator
                    try:
                        loader.set_state(before)
                    except Exception as restore_exc:
                        raise RuntimeError(
                            "the stored position of the training data iterator "
                            f"could not be set ({problem}), nor could its previous "
                            f"one ({restore_exc}): the iterator is in an unknown "
                            "state"
                        ) from restore_exc
        if problem is not None:
            warnings.warn(
                "the stored position of the training data iterator could not be "
                f"set ({problem}); the training continues with the loader as given",
                UserWarning,
                stacklevel=2,
            )

    def _get_compared_config(self) -> dict:
        """The values of ``COMPARED_KEYS`` in use, JSON-serializable."""
        config = {key: self.training_config.get(key) for key in COMPARED_KEYS}
        config["val_error_ratio"] = self._val_error_ratio()
        return {key: _plain_scalar(value) for key, value in config.items()}

    def _compare_with_checkpoint(
        self, state: TrainState, progress: dict, trains: bool
    ) -> None:
        """Tell the user if this call is not the one that wrote the checkpoint.

        Parameters
        ----------
        state : TrainState
            State of the training, as loaded.
        progress : dict
            Stored bookkeeping of the training checkpoint.
        trains : bool
            Whether this call trains at least one weight update.

        Warns
        -----
        UserWarning
            If this call trains with other settings, or if settings were changed
            for a finished training. In the last case the target and ``nsteps``
            do not count.
        """
        stored = {"target": progress["target"], **progress["config"]}
        current = {"target": int(state.target), **self._get_compared_config()}
        ignored = ("target", "nsteps") if state.finished else ()
        changes = ", ".join(
            f"{key}: {stored.get(key)} -> {value}"
            for key, value in current.items()
            if stored.get(key) != value and key not in ignored
        )
        if not changes:
            return
        if state.finished:
            message = (
                "the training is finished and nothing is trained, so these changed "
                f"settings have no effect: {changes}"
            )
        elif trains:
            message = (
                "the settings differ from those of the training checkpoint "
                f"({changes}); the training continues with the current ones"
            )
        else:
            return
        warnings.warn(message, UserWarning, stacklevel=3)

    def _move_damaged_aside(self, damaged: list, step: int) -> None:
        """Move the training checkpoints that could not be read out of the way.

        Parameters
        ----------
        damaged : list of int
            Their steps; nothing is done if there are none.
        step : int
            The step the training continues from.

        Warns
        -----
        UserWarning
            If there are any, telling where they are and what to do with them.
        """
        if not damaged:
            return
        checkpoint_dir = self._checkpoint_dir()
        experiment_id = self.training_config["experiment_id"]
        moved = move_training_steps_aside(checkpoint_dir, experiment_id, damaged)
        warnings.warn(
            f"the training checkpoints at steps {damaged} could not be read and "
            f"were moved to {', '.join(moved)}; the training continues from step "
            f"{step}. If one is readable after all (the error, logged above, may "
            "have been temporary, or there was not enough memory), it can be "
            "continued from: remove the newer ones in "
            f"{training_dir(checkpoint_dir, experiment_id)} and move it back there "
            "under its step number. Otherwise delete it to free disk space.",
            UserWarning,
            stacklevel=3,
        )

    def _check_final_checkpoint_is_free(self, checkpoint_training: bool) -> None:
        """Check before the training that :meth:`save_model` can save its result.

        Parameters
        ----------
        checkpoint_training : bool
            Whether the training is saved and resumed.

        Raises
        ------
        ValueError
            If there is a final checkpoint under this ``experiment_id`` and
            ``checkpoint_training`` is on.

        Warns
        -----
        UserWarning
            If there is one and ``checkpoint_training`` is off.
        """
        experiment_id = self.training_config["experiment_id"]
        checkpoint_dir = self._checkpoint_dir()
        if len(self._missing_final_checkpoints(experiment_id)) == 2:
            return
        exists = (
            f"{checkpoint_dir} already holds a final checkpoint of "
            f"experiment_id={experiment_id}, so the model of this training "
        )
        remove = (
            f"remove the old checkpoint ({experiment_id}/ and ema/{experiment_id}/)"
        )
        if not checkpoint_training:
            warnings.warn(
                f"{exists}will not be saved at the end. Use a new experiment_id, or "
                f"{remove} before the training ends.",
                UserWarning,
                stacklevel=3,
            )
            return
        if self._has_training_checkpoint(experiment_id):
            message = (
                f"Use a new experiment_id with extend_from={experiment_id} to train "
                f"it further, pass save_model=False, or {remove}."
            )
        else:
            message = (
                f"Use a new experiment_id, pass save_model=False, or {remove}. To "
                "train the old model further, load its weights and start a new "
                "training under a new experiment_id."
            )
        raise ValueError(f"{exists}could not be saved. {message}")

    def _save_missing_final_checkpoint(self) -> None:
        """Write the final checkpoint of a finished training if it is not there.

        Warns
        -----
        UserWarning
            If only the model or only the EMA model is there and it is not that
            of this training. Nothing is written then.
        """
        experiment_id = self.training_config["experiment_id"]
        missing = self._missing_final_checkpoints(experiment_id)
        if not missing:
            print(
                f"the existing final checkpoint of experiment_id={experiment_id} is kept"
            )
            return
        existing = {
            folder: model
            for folder, model in self._final_models().items()
            if folder not in missing
        }
        if existing and all(
            self._final_checkpoint_equals(folder, experiment_id, model)
            for folder, model in existing.items()
        ):
            # a job killed between the two saves left the other one
            self._write_final_checkpoints(missing, experiment_id)
        else:
            # writes both, or warns if one is there
            self.save_model(experiment_id)

    def _get_progress(self, state: TrainState) -> dict:
        """Bookkeeping of a training checkpoint, JSON-serializable.

        Parameters
        ----------
        state : TrainState
            State of the training.

        Returns
        -------
        dict
            Everything in ``state`` that is not saved as an ``nnx.State``, and
            what a later call compares: the training config and the fingerprint
            of the validation batch.
        """
        progress = {
            "version": PROGRESS_VERSION,
            "step": state.step,
            "stopped_early": state.stopped_early,
            "target": int(state.target),
            "l_train": float(state.l_train),
            "min_val": float(state.min_val),
            "counter": state.counter,
            "loss_array": [float(loss) for loss in state.loss_array],
            "val_loss_array": [float(loss) for loss in state.val_loss_array],
            "rng_val": jax.random.key_data(state.rng_val).tolist(),
            "val_fingerprint": self._val_fingerprint,
            "extended_from": state.extended_from,
            "config": self._get_compared_config(),
            "gensbi_version": __version__,
        }
        loader_state = self._get_loader_state()
        if loader_state is not None:
            progress["loader_state"] = loader_state
        return progress

    def _train_nodes(self, state: TrainState) -> dict:
        """The live objects whose whole state a training checkpoint holds."""
        return {
            "model": self.model,
            "ema_model": self.ema_model,
            "optimizer": state.optimizer,
            "ema_optimizer": state.ema_optimizer,
            "rngs": state.rngs,
        }

    def _save_train_state(
        self, state: TrainState, manager: ocp.CheckpointManager
    ) -> None:
        """Write a training checkpoint at ``state.step``.

        Parameters
        ----------
        state : TrainState
            State of the training, at the end of a weight update.
        manager : ocp.CheckpointManager
            Manager from
            :func:`gensbi.recipes.training_checkpoint.open_training_manager`.

        Raises
        ------
        RuntimeError
            If the smoothed training loss is not finite, in which case nothing
            is written, or if orbax skipped the save.
        """
        if not jnp.isfinite(state.l_train):
            # two such checkpoints would rotate out both good ones
            raise RuntimeError(
                f"the training loss is {float(state.l_train)} at step {state.step}; "
                "no training checkpoint was written, and the earlier ones are kept "
                f"in {manager.directory}. Check the data or lower the learning rate, "
                "then run the script again: it continues from the last checkpoint "
                "there, or starts at step 0 if there is none."
            )
        states = {name: nnx.state(node) for name, node in self._train_nodes(state).items()}
        if state.best_state is not None:
            states["best_model"] = state.best_state
            states["best_ema_model"] = state.best_state_ema
        write_training_checkpoint(manager, state.step, states, self._get_progress(state))
        tqdm.write(f"saved training checkpoint @ step {state.step}")

    def _find_training_chain(self, extend_from: Optional[int]) -> Optional[int]:
        """The ``experiment_id`` whose training checkpoints this call loads.

        Parameters
        ----------
        extend_from : int or None
            The ``experiment_id`` of the training to extend.

        Returns
        -------
        int or None
            The current ``experiment_id`` if it has training checkpoints, so that
            an extension goes on after a kill, else ``extend_from``. None if the
            training starts at step 0.

        Raises
        ------
        ValueError
            If neither the current ``experiment_id`` nor ``extend_from`` has
            training checkpoints.
        """
        checkpoint_dir = self._checkpoint_dir()
        experiment_id = self.training_config["experiment_id"]
        if self._has_training_checkpoint(experiment_id):
            return experiment_id
        if extend_from is None:
            return None
        if not self._has_training_checkpoint(extend_from):
            raise ValueError(
                f"the training of experiment_id={extend_from} cannot be extended: "
                "there is no training checkpoint in "
                f"{training_dir(checkpoint_dir, extend_from)}. Load its weights and "
                "start a new training instead, without extend_from"
            )
        tqdm.write(
            f"experiment_id={experiment_id} has no training checkpoint yet: it "
            f"extends the training of experiment_id={extend_from}"
        )
        return extend_from

    def _report_ignored_extend_from(
        self, extend_from: int, extended_from: Optional[int]
    ) -> None:
        """Tell that the current training goes on and ``extend_from`` has no effect.

        Parameters
        ----------
        extend_from : int
            The argument of this call.
        extended_from : int or None
            The ``experiment_id`` the current training was extended from.

        Warns
        -----
        UserWarning
            If they differ, so that this is not the training the user asked for.
        """
        experiment_id = self.training_config["experiment_id"]
        if extend_from == extended_from:
            tqdm.write(
                f"experiment_id={experiment_id} has training checkpoints and is "
                f"continued: extend_from={extend_from} is ignored"
            )
            return
        warnings.warn(
            f"experiment_id={experiment_id} already has a training, which did not "
            f"start from experiment_id={extend_from}. It is continued, and "
            f"extend_from={extend_from} has no effect: use another experiment_id to "
            "extend that one",
            UserWarning,
            stacklevel=4,
        )

    def _check_can_be_extended(
        self, extend_from: int, progress: dict, target: int
    ) -> None:
        """Check that there is something left to train in an extension.

        Parameters
        ----------
        extend_from : int
            The ``experiment_id`` of the training to extend.
        progress : dict
            Stored bookkeeping of its training checkpoint.
        target : int
            Number of weight updates at which this call ends the training.

        Raises
        ------
        ValueError
            If it stopped early or has reached ``target``.
        """
        if progress["stopped_early"]:
            raise ValueError(
                f"the training of experiment_id={extend_from} stopped early and "
                "cannot be extended. To train the model further, load its weights "
                "and start a new training, without extend_from"
            )
        if progress["step"] >= target:
            raise ValueError(
                f"the training of experiment_id={extend_from} has done "
                f"{progress['step']} weight updates, and this call ends at {target}: "
                "raise nsteps to extend it"
            )

    def _load_train_state(
        self, state: TrainState, extend_from: Optional[int] = None
    ) -> Optional[LoadedCheckpoint]:
        """Continue from the newest readable training checkpoint, if there is one.

        The model, the EMA model, the optimizers, ``state.rngs``, the fields of
        ``state`` and the position of the training iterator are set in place.
        Nothing on disk is changed.

        If early stopping is on but was off in the checkpoint, the loaded weights
        become the best ones so far, ``state.counter`` is 0 and ``state.min_val``
        is None: the caller measures it, as at the start of a training.

        Parameters
        ----------
        state : TrainState
            Newly created state of the training.
        extend_from : int, optional
            Load the training of this ``experiment_id`` if the current one has no
            training checkpoint yet.

        Returns
        -------
        LoadedCheckpoint or None
            The stored bookkeeping and the newer steps of the current
            ``experiment_id`` that could not be read; the caller moves these
            aside before it writes a checkpoint. None if the training starts at
            step 0 and nothing was changed.

        Raises
        ------
        ValueError
            If there are training checkpoints but none can be read, or one was
            written in a newer format; or if the training of ``extend_from`` has
            no checkpoint, stopped early or has reached ``state.target``.
        RuntimeError
            If the training iterator is left in an unknown state.

        Warns
        -----
        UserWarning
            If the validation batch is not the stored one, if the position of
            the training iterator cannot be set, if an older checkpoint of
            ``extend_from`` was loaded because newer ones cannot be read, or if
            the current ``experiment_id`` has a training that did not start from
            ``extend_from``.
        """
        checkpoint_dir = self._checkpoint_dir()
        experiment_id = self._find_training_chain(extend_from)
        if experiment_id is None:
            return None

        early_stopping = self.training_config["early_stopping"]
        nodes = self._train_nodes(state)
        # Copies to load the best weights into, so that these are cast and placed
        # as the models are.
        best_nodes = {}
        if early_stopping:
            best_nodes = {
                "best_model": nnx.clone(self.model),
                "best_ema_model": nnx.clone(self.ema_model),
            }
        step, states, progress, damaged = read_training_checkpoint(
            checkpoint_dir,
            experiment_id,
            {name: nnx.state(node) for name, node in nodes.items()},
            optional={name: nnx.state(node) for name, node in best_nodes.items()},
            log=tqdm.write,
        )
        if experiment_id != self.training_config["experiment_id"]:
            # before anything is set: a later call would start from these weights
            self._check_can_be_extended(experiment_id, progress, state.target)
            if damaged:
                warnings.warn(
                    f"the training checkpoints of experiment_id={experiment_id} at "
                    f"steps {damaged} could not be read (the errors are logged "
                    f"above); its training is extended from step {step}",
                    UserWarning,
                    stacklevel=3,
                )
                damaged = []  # of another training, so they stay where they are
            state.extended_from = _plain_scalar(extend_from)
        else:
            state.extended_from = progress.get("extended_from")
            if extend_from is not None:
                self._report_ignored_extend_from(extend_from, state.extended_from)
        nodes.update(best_nodes)
        for name, restored in states.items():
            restored = _cast_state_to_target_dtypes(restored, nnx.state(nodes[name]))
            if name == "rngs":
                restored = jax.tree.map(_uncommitted, restored)
            nnx.update(nodes[name], restored)
            if name != "rngs":
                self._reshard(nodes[name])

        state.step = progress["step"]
        state.stopped_early = progress["stopped_early"]
        # Arrays of the dtype of the loss, as in the loop: with Python floats the
        # smoothing would run in double precision and round differently.
        state.l_train = jnp.asarray(progress["l_train"], jnp.float32)
        state.min_val = jnp.asarray(progress["min_val"], jnp.float32)
        state.counter = progress["counter"]
        state.loss_array = progress["loss_array"]
        state.val_loss_array = progress["val_loss_array"]
        state.rng_val = jax.random.wrap_key_data(
            jnp.asarray(progress["rng_val"], jnp.uint32),
            impl=jax.random.key_impl(state.rng_val),
        )
        if early_stopping:
            if "best_model" in states:
                state.best_state = nnx.state(best_nodes["best_model"])
                state.best_state_ema = nnx.state(best_nodes["best_ema_model"])
            else:
                # The stored min_val belongs to weights that were not kept.
                state.best_state = _snapshot_state(self.model)
                state.best_state_ema = _snapshot_state(self.ema_model)
                state.min_val = None
                state.counter = 0

        stored = progress["val_fingerprint"]
        if (
            stored is not None
            and self._val_fingerprint is not None
            and not fingerprints_match(stored, self._val_fingerprint)
        ):
            warnings.warn(
                "the validation batch differs from the one of the training "
                "checkpoint; the best validation loss and the early-stopping "
                "counter refer to the old one",
                UserWarning,
                stacklevel=3,
            )
        if "loader_state" in progress:
            self._set_loader_state(progress["loader_state"])
        return LoadedCheckpoint(progress, damaged)

    def _resume(
        self, state: TrainState, stop_at: Optional[int], extend_from: Optional[int]
    ) -> Optional[LoadedCheckpoint]:
        """Load the training checkpoint into ``state``, and log where the run starts.

        Parameters
        ----------
        state : TrainState
            Newly created state of the training.
        stop_at : int or None
            Number of weight updates of a planned stop.
        extend_from : int or None
            The ``experiment_id`` of the training to extend.

        Returns
        -------
        LoadedCheckpoint or None
            Result of :meth:`_load_train_state`; None if the training starts at
            step 0.

        Raises
        ------
        ValueError
            If ``stop_at`` is below the step reached.
        """
        checkpoint_dir = self._checkpoint_dir()
        experiment_id = self.training_config["experiment_id"]
        loaded = self._load_train_state(state, extend_from)
        if loaded is None:
            subfolder, steps = self._find_intermediate_checkpoints()
            if steps:
                tqdm.write(
                    "the checkpoints in "
                    f"{os.path.join(checkpoint_dir, 'wip', *subfolder)} hold only "
                    "weights and cannot be continued: training starts at step 0"
                )
            else:
                # so that a mistyped checkpoint_dir shows in the job log
                tqdm.write(
                    "no training checkpoint in "
                    f"{training_dir(checkpoint_dir, experiment_id)}: training starts "
                    "at step 0"
                )
            return None
        if stop_at is not None and stop_at < state.step:
            raise ValueError(
                f"stop_at={stop_at} is below the {state.step} weight updates "
                "already done"
            )
        tqdm.write(f"loaded the training checkpoint @ step {state.step}")
        if state.finished:
            reason = (
                "it stopped early, so a larger nsteps does not continue it"
                if state.stopped_early
                else f"{state.step} weight updates are done, so it reached its "
                f"target of {state.target}"
            )
            tqdm.write(f"nothing is trained: {reason}")
        return loaded

    def train(
        self,
        rngs: nnx.Rngs,
        nsteps: Optional[int] = None,
        save_model=True,
        *,
        checkpoint_training: Optional[bool] = None,
        stop_at: Optional[int] = None,
        extend_from: Optional[int] = None,
    ) -> Tuple[list, list]:
        """
        Run the training loop for the model.

        Parameters
        ----------
        rngs : nnx.Rngs
            Random number generators for training/validation steps.
        nsteps : int, optional
            Number of weight updates; the loop runs
            ``nsteps * training_config["multistep"]`` mini-batches. If None
            (default), uses ``training_config["nsteps"]``. The learning rate
            schedule always follows ``training_config["nsteps"]``.
        save_model : bool, optional
            Whether to save the model after training. Default is True. A planned
            stop never saves it, and an existing final checkpoint of this
            ``experiment_id`` is never overwritten. With ``checkpoint_training``,
            a call for a training that was already finished saves it only if it is
            missing. If only the model or only the EMA model is there, the other
            one is added if the weights are those of this training.
        checkpoint_training : bool, optional
            Whether to save everything needed to continue the training under
            ``<checkpoint_dir>/training/<experiment_id>``, and to continue from
            the newest checkpoint there: every
            ``training_config["checkpoint_every"]`` weight updates, at a planned
            stop and at the end. If the newest one cannot be read, the training
            continues from the one before it, and the unreadable one is moved to
            ``<checkpoint_dir>/training_damaged/<experiment_id>``.
            The random keys of a resumed training are the stored ones, not those
            of ``rngs``. If None (default), uses
            ``training_config["checkpoint_training"]``, which is False if absent.

            A training that stopped early or has reached ``nsteps`` of this call
            is finished and is not trained again: its weights are loaded and its
            history returned. A new ``experiment_id`` starts a new training, from
            the weights the pipeline holds; see ``extend_from`` to train an
            existing one further.
        stop_at : int, optional
            Stop after this many weight updates in total, counting those of
            earlier calls, and leave the pipeline ready for sampling. A later
            call continues the training. Needs ``checkpoint_training``.
        extend_from : int, optional
            Continue the training of this other ``experiment_id`` as that of the
            current one: from its newest readable training checkpoint, with the
            new checkpoints and the final one saved under the current
            ``experiment_id``. The checkpoints of the other one are not changed.
            It may be unfinished, but it must not have stopped early or reached
            ``nsteps`` of this call. Ignored if the current ``experiment_id``
            already has training checkpoints, so that the same call can be
            repeated after a kill. With ``stop_at`` equal to the step the other
            one has reached, nothing is trained or written. Needs
            ``checkpoint_training``.

        Returns
        -------
        loss_array : list
            List of training losses, from the start of the training. They are
            Python floats with ``checkpoint_training``.
        val_loss_array : list
            List of validation losses, as ``loss_array``.

        Raises
        ------
        ValueError
            If the pipeline was built without data loaders
            (``train_dataset=None`` or ``val_dataset=None``); if
            ``checkpoint_every`` and ``save_every`` are both set and differ; if
            ``checkpoint_dir`` is a URL and ``checkpoint_training`` is on; if
            ``stop_at`` is given without ``checkpoint_training``, is not between
            0 and the number of weight updates, or is below the step reached; if
            ``extend_from`` is a key of ``training_config``, or is given without
            ``checkpoint_training``, is the
            current ``experiment_id``, or names a training that has no training
            checkpoint, stopped early or has reached ``nsteps``; if
            ``checkpoint_training`` is off and this ``experiment_id`` has
            training checkpoints; if none of the training checkpoints can be
            read, or one was written in a newer format; if, with
            ``checkpoint_training`` and ``save_model``, weight updates remain and
            there is a final checkpoint under this ``experiment_id``; or if the
            folder of the ``wip`` checkpoints of this ``experiment_id`` is itself
            a checkpoint, written by an earlier GenSBI version.
        RuntimeError
            If the training loss is not finite when a training checkpoint is
            due, if orbax skipped the checkpoint, or if a failed attempt to set
            the position of the training iterator cannot be undone.

        Warns
        -----
        UserWarning
            If ``save_model`` is on, ``checkpoint_training`` is off and there is a
            final checkpoint under this ``experiment_id``: before the training,
            and at its end, when the new model is not saved. With
            ``checkpoint_training``, if a finished training finds only the model
            or only the EMA model there, with other weights.

            With ``checkpoint_training``, if weight updates remain and a training
            checkpoint that could not be read was moved aside, or was passed over
            in the training of ``extend_from``; if the current ``experiment_id``
            has a training that did not start from ``extend_from``; if the validation batch is not the
            one of the checkpoint; if the position of the training iterator
            cannot be stored or set; if weight updates remain and the number of
            them or one of the settings in
            :data:`gensbi.recipes.training_checkpoint.COMPARED_KEYS` differs
            from the checkpoint; or if one of these settings other than
            ``nsteps`` was changed for a finished training, where it has no
            effect.
        """
        if self.train_dataset_iter is None or self.val_dataset_iter is None:
            raise ValueError(
                "train() needs data loaders, but this pipeline was built with "
                "train_dataset=None or val_dataset=None (inference only)."
            )

        checkpoint_every = self._checkpoint_every()

        if nsteps is None:
            nsteps = self.training_config["nsteps"]
        if checkpoint_training is None:
            checkpoint_training = self.training_config.get("checkpoint_training", False)
        self._check_resume_arguments(checkpoint_training, stop_at, extend_from, nsteps)
        resumes = checkpoint_training and self._has_training_checkpoint(
            self.training_config["experiment_id"]
        )
        if save_model and not resumes:
            # before an extension loads the weights of another training
            self._check_final_checkpoint_is_free(checkpoint_training)

        self.train_state = None  # free the previous one before allocating
        state = self._init_train_state(rngs, nsteps)
        self.train_state = state

        loss_fn = self.get_loss_fn()

        train_step = self.get_train_step_fn(loss_fn)
        val_step = self.get_val_step_fn(loss_fn)

        batch_val = self._get_validation_batch(keep=checkpoint_training)
        loaded = None
        if checkpoint_training:
            loaded = self._resume(state, stop_at, extend_from)
        start = state.step
        end = state.target if stop_at is None else stop_at
        if state.finished:
            end = start  # nothing left to train
        if save_model and resumes and start < end:
            # not for a finished training, which is known only now
            self._check_final_checkpoint_is_free(checkpoint_training)

        if loaded is not None:
            self._compare_with_checkpoint(state, loaded.progress, start < end)
            # min_val, if it is not stored, must be measured in the same mode as
            # the validations of the loop; an earlier call leaves eval mode
            self.model.train()
            self.ema_model.train()
        if state.min_val is None:
            # Same mesh context as the loop below, so val_step compiles once.
            with mesh_context(self.mesh):
                state.min_val = val_step(self.model, batch_val, state.rng_val)

        val_error_ratio = self._val_error_ratio()
        cmax = 10

        self.model.train()
        self.ema_model.train()

        early_stopping = self.training_config["early_stopping"]
        val_every = self.training_config["val_every"]

        experiment_id = self.training_config["experiment_id"]

        # Periodic intermediate checkpointing (training.checkpoint_every, or its
        # alias save_every, in weight updates):
        # a wall-time-killed job (e.g. the IFIC condor 48h cutoff) otherwise
        # loses the whole run, since save_model only runs after the loop
        # ends. Intermediates never touch the final-checkpoint path/step key
        # (self.training_config["checkpoint_dir"] / experiment_id) that eval
        # restores; they go to a separate `wip` / `wip_ema` subdirectory keyed by
        # the weight-update index, via long-lived managers created once so
        # max_to_keep=2 rotates old intermediates away automatically.
        intermediate_manager = None
        intermediate_manager_ema = None
        if checkpoint_every and not checkpoint_training:
            (
                intermediate_manager,
                intermediate_manager_ema,
            ) = self._open_intermediate_managers()

        training_manager = None
        if checkpoint_training and start < end:
            if loaded is not None:
                # before the manager is opened, so that it does not list them
                self._move_damaged_aside(loaded.damaged, state.step)
            training_manager = open_training_manager(
                self._checkpoint_dir(), experiment_id
            )

        multistep = self.training_config["multistep"]
        pbar = tqdm(  # counts mini-batches
            range(start * multistep, end * multistep),
            initial=start * multistep,
            total=end * multistep,
        )
        ratio = 0  # initialize ratio
        l_val = state.min_val  # initialize l_val

        try:
            # The loop runs under the mesh (jax.set_mesh) so sharding
            # constraints inside jitted steps resolve; a no-op without one.
            with mesh_context(self.mesh):
                for j in pbar:
                    u = j // multistep  # weight update this iteration belongs to
                    end_of_group = (j + 1) % multistep == 0  # the update is applied now

                    batch = self._prepare_batch(next(self.train_dataset_iter), "train")

                    loss = train_step(
                        self.model, state.optimizer, batch, state.rngs.train_step()
                    )
                    # update the parameters ema
                    if end_of_group:
                        ema_step(self.ema_model, self.model, state.ema_optimizer)

                    decay = 0.99

                    if state.l_train is None:
                        state.l_train = loss
                    else:
                        state.l_train = decay * state.l_train + (1 - decay) * loss

                    if end_of_group:
                        state.step = u + 1  # weight updates completed

                    if end_of_group and u > 0 and u % val_every == 0:
                        (
                            l_val,
                            ratio,
                            state.min_val,
                            state.best_state,
                            state.best_state_ema,
                            state.counter,
                        ) = self._run_validation(
                            val_step, batch_val, state.rng_val, state.min_val,
                            state.best_state, state.best_state_ema, state.counter,
                            val_error_ratio, state.loss_array,
                            state.val_loss_array, state.l_train,
                        )
                        if checkpoint_training:
                            # as they are stored, so that the history of a
                            # resumed training has a single type
                            state.loss_array[-1] = float(state.loss_array[-1])
                            state.val_loss_array[-1] = float(state.val_loss_array[-1])

                    if (
                        end_of_group
                        and intermediate_manager is not None
                        and u > 0
                        and u % checkpoint_every == 0
                    ):
                        self._save_intermediate_checkpoint(
                            intermediate_manager, intermediate_manager_ema, u
                        )

                    # print stats
                    if j > 0 and j % 10 == 0:
                        pbar.set_postfix(
                            loss=f"{state.l_train:.4f}",
                            ratio=get_colored_value(ratio, thresholds=(1.1, 1.3)),
                            counter=state.counter,
                            val_loss=f"{l_val:.4f}",
                        )

                    if end_of_group and early_stopping and state.counter > cmax:
                        print("Early stopping")
                        self._restore_best_state(
                            state.best_state, state.best_state_ema
                        )
                        state.stopped_early = True

                    if training_manager is not None and end_of_group and (
                        state.stopped_early
                        or state.step == end
                        or (checkpoint_every and state.step % checkpoint_every == 0)
                    ):
                        self._save_train_state(state, training_manager)

                    if state.stopped_early:
                        break
        finally:
            # Runs on normal completion, early-stopping break, and any
            # exception raised out of the loop, so a long-lived manager is
            # never left open (and its writer thread pending) on a crash.
            if not checkpoint_training:
                # 3-5 times the size of the model, and nothing continues from
                # them. Here, so that an interrupted training drops them too.
                state.optimizer = state.ema_optimizer = None
                state.best_state = state.best_state_ema = None
            if intermediate_manager is not None:
                intermediate_manager.close()
                intermediate_manager_ema.close()
            if training_manager is not None:
                training_manager.close()

        self.model.eval()
        self.ema_model.eval()

        # Not at a planned stop: a final checkpoint is never overwritten, so this
        # would block the save at the end of the training.
        if save_model and state.finished:
            if checkpoint_training and start == end:
                self._save_missing_final_checkpoint()
            else:
                self.save_model(experiment_id)

        self._wrap_model()

        return state.loss_array, state.val_loss_array

    @abc.abstractmethod
    def get_sampler(
        self,
        key,
        x_o,
        step_size=0.01,
        use_ema=True,
        time_grid=None,
        **model_extras,
    ):
        """
        Get a sampler function for generating samples from the trained model.

        Parameters
        ----------
        key : jax.random.PRNGKey
            Random number generator key.
        x_o : array-like
            Conditioning variable.
        step_size : float, optional
            Step size for the sampler.
        use_ema : bool, optional
            Whether to use the EMA model for sampling.
        time_grid : array-like, optional
            Time grid for the sampler (if applicable).
        model_extras : dict, optional
            Additional model-specific parameters.

        Returns
        -------
        sampler : Callable: key, nsamples -> samples
            A function that generates samples when called with a random key and number of samples.
        """
        ...  # pragma: no cover

    @abc.abstractmethod
    def sample(self, key, x_o, nsamples=10_000):
        """
        Generate samples from the trained model.

        Parameters
        ----------
        key : jax.random.PRNGKey
            Random number generator key.
        x_o : array-like
            Conditioning variable (e.g., observed data).
        nsamples : int, optional
            Number of samples to generate.

        Returns
        -------
        samples : array-like
            Generated samples of size (nsamples, dim_obs, ch_obs).
        """
        ...  # pragma: no cover

    @abc.abstractmethod
    def get_log_prob_fn(self, *args, **kwargs):
        """Get a log-probability function for evaluating data under the model.

        Returns
        -------
        log_prob_fn : Callable
            ``(x_1) -> log_prob``
        """
        ...  # pragma: no cover

    @abc.abstractmethod
    def log_prob(self, x_1, *args, **kwargs):
        """Compute log-probability of data under the trained model.

        Returns
        -------
        Array
            Log-probabilities.
        """
        ...  # pragma: no cover

    def sample_batched(
        self,
        key,
        x_o: Array,
        nsamples: int,
        *args,
        chunk_size: Optional[int] = None,
        show_progress_bars=True,
        **kwargs,
    ):
        """
        Generate samples from the trained model in batches.

        Loops over the ``B`` conditions in ``x_o`` one at a time and, when
        ``chunk_size`` is set, additionally draws each condition's samples
        in memory-bounded chunks of at most ``chunk_size`` samples per
        device call.

        Parameters
        ----------
        key : jax.random.PRNGKey
            Random number generator key.
        x_o : array-like
            Conditioning variable (e.g., observed data), leading batch
            axis of size ``B``.
        nsamples : int
            Number of samples to generate per condition.
        chunk_size : int, optional
            Maximum number of samples drawn per device call. ``None``
            (default) draws all ``nsamples`` for a condition in a single
            call — identical to the historical behavior.
        show_progress_bars : bool, optional
            Whether to display a progress bar over the
            ``B * n_chunks`` device calls. Default is True.
        args : tuple
            Additional positional arguments for the sampler.
        kwargs : dict
            Additional keyword arguments for the sampler. ``model_extras``
            (a dict of extra keyword arguments for the model, e.g.
            ``{"encoder_key": key}``) is forwarded to the model for every
            condition; it cannot override ``cond``, ``obs_ids`` or
            ``cond_ids``. A global conditioning vector ``cond_vec`` of shape
            ``(B, vec_in_dim)`` is split like ``x_o``: condition ``i`` gets row
            ``i``. With shape ``(1, vec_in_dim)`` it is shared by all.

        Returns
        -------
        samples : array-like
            Generated samples of shape (nsamples, batch_size_cond, dim_obs, ch_obs).
        """
        _validate_chunk_size(chunk_size)

        # The caller's model extras (e.g. an ``encoder_key`` for a model that
        # embeds its condition with a VAE) are validated by ``get_sampler``
        # and merged into the per-condition extras below.
        user_extras = kwargs.pop("model_extras", None) or {}

        B = x_o.shape[0]

        # Build the sampler once using the first condition for shape.
        # The sampler's JIT compilation traces model_extras by shape/dtype,
        # so calling it with different cond values (same shape) reuses the
        # compiled function — no recompilation per condition.
        sampler = self.get_sampler(
            x_o[0:1], *args, model_extras=_condition_extras(user_extras, 0, B),
            **kwargs)

        keys_per_cond = jax.random.split(key, B)

        if chunk_size is None or chunk_size >= nsamples:
            n_chunks_per_cond = 1
        else:
            n_chunks_per_cond = (nsamples + chunk_size - 1) // chunk_size
        pbar = (
            tqdm(total=B * n_chunks_per_cond, desc="Sampling")
            if show_progress_bars
            else None
        )
        concat_axis = _sample_concat_axis(kwargs)

        results = []
        for i in range(B):
            cond_i = _expand_dims(x_o[i : i + 1])
            extras_i = {
                "cond": cond_i,
                "obs_ids": self.obs_ids,
                "cond_ids": self.cond_ids,
                **_condition_extras(user_extras, i, B),
            }
            samples_i = _chunked_draw(
                sampler,
                keys_per_cond[i],
                nsamples,
                chunk_size,
                show_progress_bars=show_progress_bars,
                concat_axis=concat_axis,
                sampler_kwargs={"model_extras": extras_i},
                pbar=pbar,
            )
            results.append(samples_i)
        if pbar is not None:
            pbar.close()

        return jnp.stack(results, axis=1)  # (nsamples, B, dim_obs, ch_obs)
