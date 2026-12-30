# %%
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import jax.numpy as jnp
from flax import nnx
import pytest

from gensbi.models.flux1.model import Flux1, Flux1Params
from gensbi.models.wrappers import ConditionalWrapper


def get_rngs():
    return nnx.Rngs(0)


# %%
def test_flux_params_instantiation():
    # Test default (non-rope) embedding
    params = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4],
        dim_obs=2,
        dim_cond=2,
        qkv_bias=True,
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
        id_embedding_strategy=("absolute", "absolute"),
    )
    hidden_size = int(
        jnp.sum(jnp.asarray(params.axes_dim, dtype=jnp.int32)) * params.num_heads
    )
    qkv_features = params.hidden_size
    assert params.hidden_size == hidden_size
    assert params.qkv_features == qkv_features

    # Test rope embedding (valid)
    params_rope = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4, 0],
        dim_obs=2,
        dim_cond=2,
        qkv_bias=True,
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
        id_embedding_strategy=("rope1d", "rope1d"),
    )
    hidden_size_rope = int(
        jnp.sum(jnp.asarray(params_rope.axes_dim, dtype=jnp.int32))
        * params_rope.num_heads
    )
    assert params_rope.hidden_size == hidden_size_rope
    assert params_rope.qkv_features == hidden_size_rope

    # Test obs (absolute) cond (rope) embedding (valid)
    params_mixed = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4, 0],
        dim_obs=2,
        dim_cond=2,
        qkv_bias=True,
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
        id_embedding_strategy=("absolute", "rope1d"),
    )
    hidden_size_rope = int(
        jnp.sum(jnp.asarray(params_mixed.axes_dim, dtype=jnp.int32))
        * params_mixed.num_heads
    )
    assert params_mixed.hidden_size == hidden_size_rope
    assert params_mixed.hidden_size == hidden_size_rope
    assert params_mixed.qkv_features == hidden_size_rope

    # Test concat strategy params
    params_concat = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        dim_obs=2,
        dim_cond=2,
        qkv_bias=True,
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
        id_embedding_strategy=("absolute", "absolute"),
        id_merge_mode="concat",
        val_emb_dim=4,
        id_emb_dim=4,
    )
    hidden_size_concat = int(
        (params_concat.val_emb_dim + params_concat.id_emb_dim) * params_concat.num_heads
    )
    assert params_concat.hidden_size == hidden_size_concat
    assert params_concat.qkv_features == hidden_size_concat


# %%


def init_test_model_rope():
    params = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4, 2],
        dim_obs=3,
        dim_cond=5,
        qkv_bias=True,
        id_embedding_strategy=("rope1d", "rope1d"),
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
    )
    model = Flux1(params)
    return model


def init_test_model_standard():
    params = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4],
        dim_obs=3,
        dim_cond=5,
        qkv_bias=True,
        id_embedding_strategy=("absolute", "absolute"),
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
    )
    model = Flux1(params)
    return model


def init_test_model_mixed():
    params = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4, 2],
        dim_obs=3,
        dim_cond=5,
        qkv_bias=True,
        id_embedding_strategy=("absolute", "rope1d"),
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
    )
    model = Flux1(params)
    model = Flux1(params)
    return model


def init_test_model_concat():
    params = Flux1Params(
        in_channels=1,
        vec_in_dim=None,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        dim_obs=3,
        dim_cond=5,
        qkv_bias=True,
        id_embedding_strategy=("absolute", "absolute"),
        id_merge_mode="concat",
        val_emb_dim=4,
        id_emb_dim=4,
        guidance_embed=False,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
    )
    model = Flux1(params)
    return model


# %%


@pytest.mark.parametrize(
    "model_fn",
    [
        init_test_model_rope,
        init_test_model_standard,
        init_test_model_mixed,
        init_test_model_rope,
        init_test_model_standard,
        init_test_model_mixed,
        init_test_model_concat,
    ],
)
def test_flux_forward_shape_embed(model_fn):

    model = model_fn()

    obs = jnp.ones((4, 3, 1))
    cond = jnp.ones((4, 5, 1))

    obs_ids = jnp.zeros((1, 3, 2), dtype=jnp.int32)
    obs_ids = obs_ids.at[0, :, 0].set(jnp.arange(3))
    cond_ids = jnp.zeros((1, 5, 2), dtype=jnp.int32)
    cond_ids = cond_ids.at[0, :, 0].set(jnp.arange(5))
    cond_ids = cond_ids.at[0, :, 1].set(1)

    t = jnp.ones((4))

    out = model(
        t=t,
        obs=obs,
        obs_ids=obs_ids,
        cond=cond,
        cond_ids=cond_ids,
        conditioned=True,
    )

    assert out.shape == (4, 3, 1), f"Output shape is incorrect, got {out.shape}"


# %%


@pytest.mark.parametrize(
    "model_fn",
    [
        init_test_model_rope,
        init_test_model_standard,
        init_test_model_mixed,
        init_test_model_rope,
        init_test_model_standard,
        init_test_model_mixed,
        init_test_model_concat,
    ],
)
def test_flux_wrapper(model_fn):

    model = model_fn()
    wrapper = ConditionalWrapper(model)

    obs = jnp.ones((4, 3, 1))
    cond = jnp.ones((4, 5, 1))

    obs_ids = jnp.zeros((1, 3, 2), dtype=jnp.int32)
    obs_ids = obs_ids.at[0, :, 0].set(jnp.arange(3))
    cond_ids = jnp.zeros((1, 5, 2), dtype=jnp.int32)
    cond_ids = cond_ids.at[0, :, 0].set(jnp.arange(5))
    cond_ids = cond_ids.at[0, :, 1].set(1)

    t = jnp.ones((4, 1))

    extra_args = {
        "cond": cond,
        "cond_ids": cond_ids,
        "obs_ids": obs_ids,
        "conditioned": True,
    }

    out = wrapper(
        t=t,
        obs=obs,
        **extra_args,
    )

    assert out.shape == (4, 3, 1), f"Wrapper output shape is incorrect, got {out.shape}"

    vf = wrapper.get_vector_field(**extra_args)
    out = vf(t, obs, None)

    assert out.shape == (
        4,
        3,
        1,
    ), f"Vector field output shape is incorrect, got {out.shape}"

    vf = wrapper.get_vector_field()
    out = vf(t, obs, args=extra_args)

    assert out.shape == (
        4,
        3,
        1,
    ), f"Vector field output shape is incorrect, got {out.shape}"


@pytest.mark.parametrize(
    "model_fn",
    [
        init_test_model_rope,
        init_test_model_standard,
        init_test_model_mixed,
        init_test_model_rope,
        init_test_model_standard,
        init_test_model_mixed,
        init_test_model_concat,
    ],
)
def test_flux_param_dtype_propagation(model_fn):
    model = model_fn()

    assert (
        model.obs_in.kernel[...].dtype == jnp.bfloat16
    ), "obs_in layer dtype not propagated correctly."
    assert (
        model.cond_in.kernel[...].dtype == jnp.bfloat16
    ), "cond_in layer dtype not propagated correctly."
    assert (
        model.time_in.in_layer.kernel[...].dtype == jnp.bfloat16
    ), "time_in layer dtype not propagated correctly."
    assert (
        model.time_in.out_layer.kernel[...].dtype == jnp.bfloat16
    ), "time_in layer dtype not propagated correctly."

    # assert (
    #     model.condition_embedding[...].dtype == jnp.bfloat16
    # ), "condition_embedding dtype not propagated correctly."
    # assert (
    #     model.condition_null[...].dtype == jnp.bfloat16
    # ), "condition_null dtype not propagated correctly."

    # Representative transformer weights
    assert (
        model.double_blocks.layers[0].obs_attn.qkv.kernel[...].dtype == jnp.bfloat16
    ), "double_blocks obs_attn qkv layer dtype not propagated correctly."
    assert (
        model.final_layer.linear.kernel[...].dtype == jnp.bfloat16
    ), "final_layer linear layer dtype not propagated correctly."


# %%
# Coverage improvement tests


def test_flux_params_missing_axes_dim():
    """axes_dim=None with id_merge_mode='sum' should raise ValueError."""
    with pytest.raises(ValueError, match="axes_dim required"):
        Flux1Params(
            in_channels=1,
            vec_in_dim=None,
            context_in_dim=1,
            mlp_ratio=4,
            num_heads=4,
            depth=1,
            depth_single_blocks=2,
            axes_dim=None,
            dim_obs=2,
            dim_cond=2,
            qkv_bias=True,
            rngs=get_rngs(),
            id_merge_mode="sum",
        )


def test_flux_params_missing_concat_dims():
    """Missing val_emb_dim/id_emb_dim with concat should raise ValueError."""
    with pytest.raises(ValueError, match="val_emb_dim and id_emb_dim required"):
        Flux1Params(
            in_channels=1,
            vec_in_dim=None,
            context_in_dim=1,
            mlp_ratio=4,
            num_heads=4,
            depth=1,
            depth_single_blocks=2,
            dim_obs=2,
            dim_cond=2,
            qkv_bias=True,
            rngs=get_rngs(),
            id_merge_mode="concat",
            val_emb_dim=None,
            id_emb_dim=None,
        )


def test_flux_params_unknown_strategy():
    """Unknown id_merge_mode should raise ValueError."""
    with pytest.raises(ValueError, match="Unknown strategy"):
        Flux1Params(
            in_channels=1,
            vec_in_dim=None,
            context_in_dim=1,
            mlp_ratio=4,
            num_heads=4,
            depth=1,
            depth_single_blocks=2,
            dim_obs=2,
            dim_cond=2,
            qkv_bias=True,
            rngs=get_rngs(),
            id_merge_mode="invalid",
        )



def test_flux_ndim_error():
    """Passing 2D input tensors should raise ValueError."""
    model = init_test_model_standard()
    obs = jnp.ones((4, 3))  # 2D, should be 3D
    cond = jnp.ones((4, 5))
    obs_ids = jnp.zeros((1, 3, 2), dtype=jnp.int32)
    cond_ids = jnp.zeros((1, 5, 2), dtype=jnp.int32)
    t = jnp.ones((4,))

    with pytest.raises(ValueError, match="3 dimensions"):
        model(t=t, obs=obs, obs_ids=obs_ids, cond=cond, cond_ids=cond_ids)


def _vec_params(**overrides):
    kwargs = dict(
        in_channels=1,
        vec_in_dim=4,
        context_in_dim=1,
        mlp_ratio=4,
        num_heads=4,
        depth=1,
        depth_single_blocks=2,
        axes_dim=[4],
        dim_obs=3,
        dim_cond=5,
        qkv_bias=True,
        rngs=get_rngs(),
        param_dtype=jnp.bfloat16,
    )
    kwargs.update(overrides)
    return Flux1Params(**kwargs)


def _vec_inputs():
    return dict(
        t=jnp.ones((2,)),
        obs=jnp.ones((2, 3, 1)),
        obs_ids=jnp.zeros((1, 3, 2), dtype=jnp.int32),
        cond=jnp.ones((2, 5, 1)),
        cond_ids=jnp.zeros((1, 5, 2), dtype=jnp.int32),
    )


def _two_vectors():
    v = jnp.arange(8.0).reshape(2, 4) / 8
    return v, -v


def test_flux_cond_vec_builds_without_guidance_embed():
    model = Flux1(_vec_params())
    assert type(model.vector_in).__name__ == "MLPEmbedder"


def test_flux_cond_vec_changes_output():
    model = Flux1(_vec_params())
    v1, v2 = _two_vectors()
    out1 = model(**_vec_inputs(), cond_vec=v1)
    out2 = model(**_vec_inputs(), cond_vec=v2)
    assert out1.shape == _vec_inputs()["obs"].shape
    assert not jnp.allclose(out1, out2)


def test_flux_cond_vec_broadcasts_batch_one():
    model = Flux1(_vec_params())
    v = _two_vectors()[0][:1]
    out1 = model(**_vec_inputs(), cond_vec=v)
    out2 = model(**_vec_inputs(), cond_vec=jnp.repeat(v, 2, axis=0))
    assert jnp.allclose(out1, out2)


def test_flux_cond_vec_positional():
    model = Flux1(_vec_params())
    inp = _vec_inputs()
    v = _two_vectors()[0]
    out1 = model(
        inp["t"], inp["obs"], inp["obs_ids"], inp["cond"], inp["cond_ids"], True, v
    )
    assert jnp.allclose(out1, model(**inp, cond_vec=v))


def test_flux_cond_vec_gradients_reach_vector_in():
    model = Flux1(_vec_params())
    v = _two_vectors()[0]

    def loss_fn(m):
        return jnp.sum(m(**_vec_inputs(), cond_vec=v))

    grads = nnx.grad(loss_fn)(model)
    assert jnp.any(grads["vector_in"]["in_layer"]["kernel"][...] != 0)


def test_flux_cond_vec_errors():
    model = Flux1(_vec_params())
    with pytest.raises(ValueError, match="needs `cond_vec`"):
        model(**_vec_inputs())
    with pytest.raises(ValueError, match="vec_in_dim"):
        model(**_vec_inputs(), cond_vec=jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="vec_in_dim=None"):
        init_test_model_standard()(**_vec_inputs(), cond_vec=jnp.ones((2, 4)))


@pytest.mark.parametrize("obs_batch, vec_batch", [(1, 2), (2, 3)])
def test_flux_cond_vec_batch_mismatch_raises(obs_batch, vec_batch):
    model = Flux1(_vec_params())
    inp = _vec_inputs()
    inp.update({name: inp[name][:obs_batch] for name in ("t", "obs", "cond")})
    with pytest.raises(ValueError, match="batch of"):
        model(**inp, cond_vec=jnp.ones((vec_batch, 4)))


def test_flux_guidance_alias_warns_and_matches():
    model = Flux1(_vec_params())
    v = _two_vectors()[0]
    expected = model(**_vec_inputs(), cond_vec=v)
    with pytest.warns(DeprecationWarning, match="guidance") as record:
        out = model(**_vec_inputs(), guidance=v)
    assert jnp.allclose(out, expected)
    # the warning points at the caller, not at library internals
    assert record[0].filename == __file__


def test_flux_guidance_embed_deprecated():
    with pytest.warns(DeprecationWarning, match="guidance_embed") as record:
        _vec_params(guidance_embed=True)
    assert record[0].filename == __file__
    with pytest.raises(ValueError, match="vec_in_dim"):
        _vec_params(guidance_embed=True, vec_in_dim=None)


def test_flux_param_tree_unchanged_without_vector():
    state = nnx.to_flat_state(nnx.state(init_test_model_standard()))
    assert not any("vector_in" in path for path, _ in state)


def test_flux_cond_broadcast():
    """Test that cond with batch=1 is broadcast to match obs batch size."""
    model = init_test_model_standard()

    obs = jnp.ones((4, 3, 1))
    cond = jnp.ones((1, 5, 1))  # batch=1
    obs_ids = jnp.zeros((1, 3, 2), dtype=jnp.int32)
    cond_ids = jnp.zeros((1, 5, 2), dtype=jnp.int32)
    t = jnp.ones((4,))

    out = model(t=t, obs=obs, obs_ids=obs_ids, cond=cond, cond_ids=cond_ids)
    assert out.shape == (4, 3, 1)


def test_identity_layer():
    """Test the Identity layer from flux1.layers."""
    from gensbi.models.flux1.layers import Identity

    identity = Identity()
    x = jnp.ones((2, 3))
    out = identity(x)
    assert jnp.allclose(out, x)


def test_timestep_embedding_odd_dim():
    """Test timestep_embedding with odd dimension (triggers padding branch)."""
    from gensbi.models.flux1.layers import timestep_embedding

    t = jnp.array([0.5, 1.0])
    emb = timestep_embedding(t, dim=7)  # odd dim
    assert emb.shape == (2, 7)


def test_self_attention_default_qkv():
    """Test SelfAttention with qkv_features=None (default)."""
    from gensbi.models.flux1.layers import SelfAttention

    rngs = get_rngs()
    dim = 16
    attn = SelfAttention(dim=dim, rngs=rngs, num_heads=2)
    x = jnp.ones((1, 4, dim))
    pe = None
    out = attn(x, pe=pe)
    assert out.shape == (1, 4, dim)
