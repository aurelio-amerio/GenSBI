"""The global conditioning vector ``cond_vec``, shared by the models that take it.

``cond_vec`` is a second, small conditioning input: a few global scalars of
shape ``(batch, vec_in_dim)``, the same for every token, embedded and added to
the time embedding. These helpers hold its validation and the deprecation of its
former names (``guidance``, ``guidance_embed``).
"""

import warnings

import jax.numpy as jnp
from jax import Array

__all__ = ["resolve_cond_vec", "cond_vec_kwargs", "check_guidance_embed"]


def resolve_cond_vec(
    cond_vec: Array | None,
    guidance: Array | None,
    *,
    vec_in_dim: int | None,
    batch_size: int,
    model_name: str,
) -> Array | None:
    """Validate the conditioning vector given to a model.

    Parameters
    ----------
    cond_vec : Array or None
        Conditioning vector of shape ``(batch, vec_in_dim)``, with a batch of 1
        (the same vector for every row of ``obs``) or of `batch_size`. A 1D
        array of shape ``(vec_in_dim,)`` is read as a batch of one.
    guidance : Array or None
        Deprecated alias of `cond_vec`.
    vec_in_dim : int or None
        Width of the vector the model was built for, ``None`` if the model
        takes no vector.
    batch_size : int
        Batch of the ``obs`` the vector is given with.
    model_name : str
        Name of the model, used in the messages.

    Returns
    -------
    Array or None
        The vector as a float32 array of shape ``(batch, vec_in_dim)``, its
        batch being 1 or `batch_size`, or ``None`` if the model takes no vector.

    Raises
    ------
    ValueError
        If both names are given, if the vector is missing or unexpected, if its
        shape does not match `vec_in_dim`, or if its batch is neither 1 nor
        `batch_size`.

    Warns
    -----
    DeprecationWarning
        If `guidance` is used.
    """
    if guidance is not None:
        if cond_vec is not None:
            raise ValueError(
                f"{model_name} got both `cond_vec` and `guidance`; `guidance` is "
                "a deprecated alias, pass `cond_vec` only."
            )
        warnings.warn(
            f"The `guidance` argument of {model_name} is deprecated and will be "
            "removed in a future release; use `cond_vec`.",
            DeprecationWarning,
            stacklevel=3,  # the caller of the model
        )
        cond_vec = guidance

    if vec_in_dim is None:
        if cond_vec is not None:
            raise ValueError(
                f"{model_name} was built with vec_in_dim=None and takes no "
                "`cond_vec`; set vec_in_dim to use one."
            )
        return None

    if cond_vec is None:
        raise ValueError(
            f"{model_name} was built with vec_in_dim={vec_in_dim} and needs "
            f"`cond_vec` of shape (batch, {vec_in_dim})."
        )

    given_shape = jnp.shape(cond_vec)
    cond_vec = jnp.atleast_2d(jnp.asarray(cond_vec, dtype=jnp.float32))
    if cond_vec.ndim != 2 or cond_vec.shape[-1] != vec_in_dim:
        raise ValueError(
            f"{model_name} was built with vec_in_dim={vec_in_dim} and expects "
            f"`cond_vec` of shape (batch, {vec_in_dim}), got {given_shape}."
        )
    if cond_vec.shape[0] not in (1, batch_size):
        raise ValueError(
            f"{model_name} got `cond_vec` with a batch of {cond_vec.shape[0]} for "
            f"`obs` with a batch of {batch_size}; the batch of `cond_vec` must be 1 "
            "or that of `obs`. The exact divergence in `log_prob` evaluates one row "
            "of `obs` at a time and only takes a batch of 1."
        )
    return cond_vec


def cond_vec_kwargs(cond_vec: Array | None, guidance: Array | None) -> dict:
    """Keyword arguments with which a wrapper forwards the conditioning vector.

    A model is only passed what the caller gave, under the name it was given,
    so that models naming only one of the two (or neither) keep working.

    Parameters
    ----------
    cond_vec : Array or None
        Conditioning vector.
    guidance : Array or None
        Deprecated alias of `cond_vec`.

    Returns
    -------
    dict
        The entries that are not ``None``, under ``"cond_vec"`` and
        ``"guidance"``.
    """
    given = {"cond_vec": cond_vec, "guidance": guidance}
    return {name: value for name, value in given.items() if value is not None}


def check_guidance_embed(
    guidance_embed: bool, vec_in_dim: int | None, model_name: str
) -> None:
    """Handle the deprecated ``guidance_embed`` switch of a params dataclass.

    Parameters
    ----------
    guidance_embed : bool
        The deprecated switch. ``vec_in_dim`` alone now enables the vector.
    vec_in_dim : int or None
        Width of the conditioning vector.
    model_name : str
        Name of the model, used in the messages.

    Raises
    ------
    ValueError
        If `guidance_embed` is set without `vec_in_dim`.

    Warns
    -----
    DeprecationWarning
        If `guidance_embed` is set.
    """
    if not guidance_embed:
        return
    if vec_in_dim is None:
        raise ValueError(
            f"{model_name}: guidance_embed=True requires vec_in_dim to be set."
        )
    warnings.warn(
        f"`guidance_embed` of {model_name} is deprecated and will be removed in "
        "a future release; setting vec_in_dim is enough.",
        DeprecationWarning,
        # past __post_init__ and the dataclass __init__, to the constructor call
        stacklevel=4,
    )
