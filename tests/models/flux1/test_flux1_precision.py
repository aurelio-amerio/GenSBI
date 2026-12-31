import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from gensbi.models import Flux1, Flux1Params
from gensbi.models.flux1.layers import DoubleStreamBlock, SingleStreamBlock
from tests.precision_utils import assert_tree_dtype


def _make(dtype=jnp.bfloat16):
    params = Flux1Params(
        in_channels=1, vec_in_dim=None, context_in_dim=1, mlp_ratio=2.0,
        num_heads=2, depth=1, depth_single_blocks=1, qkv_bias=False,
        rngs=nnx.Rngs(0), dim_obs=3, dim_cond=4, axes_dim=[4],
        dtype=dtype,
    )
    return Flux1(params)


def _make_pos1d(dtype=jnp.bfloat16, vec_in_dim=None):
    # id_embedding_strategy="pos1d" for obs: the FeatureEmbedder's precomputed
    # sinusoidal table is an fp32 island that ignores the dtype knob (see
    # embedding.py's FeatureEmbedder docstring), so it exercises the
    # id-embedding merge cast in Flux1.__call__.
    params = Flux1Params(
        in_channels=1, vec_in_dim=vec_in_dim, context_in_dim=1, mlp_ratio=2.0,
        num_heads=2, depth=1, depth_single_blocks=1, qkv_bias=False,
        rngs=nnx.Rngs(0), dim_obs=3, dim_cond=4, axes_dim=[4],
        id_embedding_strategy=("pos1d", "absolute"),
        dtype=dtype,
    )
    return Flux1(params)


def _inputs():
    obs = jnp.ones((2, 3, 1), jnp.float32)
    cond = jnp.ones((2, 4, 1), jnp.float32)
    obs_ids = jnp.tile(jnp.arange(3)[None, :, None], (2, 1, 1))
    cond_ids = jnp.tile(jnp.arange(4)[None, :, None], (2, 1, 1))
    t = jnp.full((2,), 0.5)
    return dict(t=t, obs=obs, obs_ids=obs_ids, cond=cond, cond_ids=cond_ids)


def test_master_weights_fp32_with_bf16_compute():
    model = _make(jnp.bfloat16)
    assert_tree_dtype(nnx.to_pure_dict(nnx.state(model, nnx.Param)), jnp.float32)


def test_output_is_fp32():
    assert _make(jnp.bfloat16)(**_inputs()).dtype == jnp.float32


def test_grads_are_fp32():
    model = _make(jnp.bfloat16)
    def loss_fn(m):
        return jnp.mean(jnp.square(m(**_inputs())))
    grads = nnx.grad(loss_fn)(model)
    assert_tree_dtype(nnx.to_pure_dict(grads), jnp.float32)


def test_bf16_close_to_fp32():
    m32, m16 = _make(jnp.float32), _make(jnp.bfloat16)
    # same rngs seed -> identical fp32 master weights
    o32, o16 = m32(**_inputs()), m16(**_inputs())
    assert o16.dtype == jnp.float32
    err = jnp.max(jnp.abs(o32 - o16)) / (jnp.max(jnp.abs(o32)) + 1e-6)
    assert err < 2e-2, f"bf16 compute deviates {err} from fp32"


def test_flux1_cond_vec_bf16_emits_fp32():
    params = Flux1Params(
        in_channels=1, vec_in_dim=4, context_in_dim=1, mlp_ratio=2.0,
        num_heads=2, depth=1, depth_single_blocks=1, qkv_bias=False,
        rngs=nnx.Rngs(0), dim_obs=3, dim_cond=4, axes_dim=[4],
        dtype=jnp.bfloat16,
    )
    model = Flux1(params)
    out = model(**_inputs(), cond_vec=jnp.ones((2, 4), jnp.float32))
    assert out.dtype == jnp.float32
    assert_tree_dtype(nnx.to_pure_dict(nnx.state(model, nnx.Param)), jnp.float32)


@pytest.mark.parametrize("vec_in_dim", [None, 4])
def test_double_stream_is_bf16_after_id_embedding_merge(monkeypatch, vec_in_dim):
    """Regression test: the fp32 id-embedding tables produced by FeatureEmbedder
    for non-"absolute" strategies (pos1d/pos2d precomputed sinusoidal tables are
    fp32 islands that ignore the dtype knob) used to be mixed directly (uncast)
    into the compute-dtype obs/cond streams at both the "sum" and "concat"
    id_merge_mode merge points. JAX's bf16+fp32 promotion silently upgraded the
    merged stream -- and therefore every downstream DoubleStreamBlock/
    SingleStreamBlock residual -- back to fp32, defeating the bf16 compute knob
    for the whole model even though params/output correctly measured
    fp32/bf16 in isolation (the default "absolute" strategy is unaffected since
    its nnx.Embed correctly respects the dtype knob).

    We patch DoubleStreamBlock.__call__ at the class level (instance-level
    __call__ overrides are not honored by Python's implicit call protocol) to
    capture the dtype of the activation actually reaching the first block.

    With the conditioning vector on, the modulation vector and the streams that
    leave the blocks have to stay bf16 as well.
    """
    model = _make_pos1d(jnp.bfloat16, vec_in_dim=vec_in_dim)
    captured = {}
    orig_double = DoubleStreamBlock.__call__
    orig_single = SingleStreamBlock.__call__

    def spy_double(self, obs, cond, vec, pe=None, mask=None):
        obs_out, cond_out = orig_double(self, obs, cond, vec, pe=pe, mask=mask)
        captured.update(
            obs=obs.dtype,
            cond=cond.dtype,
            vec=vec.dtype,
            double_obs_out=obs_out.dtype,
            double_cond_out=cond_out.dtype,
        )
        return obs_out, cond_out

    def spy_single(self, x, vec, pe=None, mask=None):
        out = orig_single(self, x, vec, pe=pe, mask=mask)
        captured["single_out"] = out.dtype
        return out

    monkeypatch.setattr(DoubleStreamBlock, "__call__", spy_double)
    monkeypatch.setattr(SingleStreamBlock, "__call__", spy_single)
    extras = {} if vec_in_dim is None else {"cond_vec": jnp.ones((2, vec_in_dim))}
    model(**_inputs(), **extras)
    assert len(captured) == 6  # both kinds of block ran
    promoted = {name: d for name, d in captured.items() if d != jnp.bfloat16}
    assert not promoted, f"activations promoted out of bf16: {promoted}"
