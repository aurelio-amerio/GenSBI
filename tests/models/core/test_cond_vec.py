import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from gensbi.models.core.cond_vec import (
    check_guidance_embed,
    cond_vec_kwargs,
    resolve_cond_vec,
)


def _resolve(cond_vec=None, guidance=None, vec_in_dim=4, batch_size=2):
    return resolve_cond_vec(
        cond_vec,
        guidance,
        vec_in_dim=vec_in_dim,
        batch_size=batch_size,
        model_name="Model",
    )


def test_resolve_returns_none_when_vector_off():
    assert _resolve(vec_in_dim=None) is None


@pytest.mark.parametrize("dtype", [np.float64, jnp.bfloat16])
def test_resolve_casts_and_keeps_shape(dtype):
    out = _resolve(cond_vec=np.ones((2, 4), dtype=dtype))
    assert out.shape == (2, 4)
    assert out.dtype == jnp.float32


def test_resolve_promotes_1d():
    assert _resolve(cond_vec=jnp.ones((4,))).shape == (1, 4)


def test_resolve_alias_warns():
    v = jnp.arange(8.0).reshape(2, 4)
    with pytest.warns(DeprecationWarning, match="cond_vec"):
        out = _resolve(guidance=v)
    np.testing.assert_array_equal(out, v)


def test_resolve_both_given_raises():
    v = jnp.ones((2, 4))
    with pytest.raises(ValueError, match="both"):
        _resolve(cond_vec=v, guidance=v)


def test_resolve_missing_raises():
    with pytest.raises(ValueError, match="cond_vec"):
        _resolve()


def test_resolve_unexpected_raises():
    with pytest.raises(ValueError, match="vec_in_dim"):
        _resolve(cond_vec=jnp.ones((2, 4)), vec_in_dim=None)


def test_resolve_wrong_width_raises():
    with pytest.raises(ValueError, match="vec_in_dim"):
        _resolve(cond_vec=jnp.ones((2, 3)))


def test_resolve_wrong_rank_raises():
    with pytest.raises(ValueError, match="shape"):
        _resolve(cond_vec=jnp.ones((2, 3, 4)))


def test_resolve_shape_error_reports_the_given_shape():
    with pytest.raises(ValueError, match=r"got \(4,\)"):
        _resolve(cond_vec=jnp.ones((4,)), vec_in_dim=1)


@pytest.mark.parametrize("batch", [1, 3])
def test_resolve_accepts_batch_one_or_equal(batch):
    out = _resolve(cond_vec=jnp.ones((batch, 4)), batch_size=3)
    assert out.shape == (batch, 4)


@pytest.mark.parametrize("batch, batch_size", [(2, 3), (3, 1)])
def test_resolve_batch_mismatch_raises(batch, batch_size):
    with pytest.raises(ValueError, match=f"batch of {batch}.*batch of {batch_size}"):
        _resolve(cond_vec=jnp.ones((batch, 4)), batch_size=batch_size)


def test_cond_vec_kwargs_drops_none():
    v = jnp.ones((2, 4))
    assert cond_vec_kwargs(None, None) == {}
    assert list(cond_vec_kwargs(v, None)) == ["cond_vec"]
    assert cond_vec_kwargs(v, None)["cond_vec"] is v
    assert list(cond_vec_kwargs(None, v)) == ["guidance"]
    assert cond_vec_kwargs(None, v)["guidance"] is v


def test_check_guidance_embed():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_guidance_embed(False, None, "Model")
        check_guidance_embed(False, 4, "Model")
    with pytest.warns(DeprecationWarning, match="guidance_embed"):
        check_guidance_embed(True, 4, "Model")
    with pytest.raises(ValueError, match="vec_in_dim"):
        check_guidance_embed(True, None, "Model")
