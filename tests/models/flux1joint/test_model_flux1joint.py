# %%
import inspect
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import jax.numpy as jnp
from flax import nnx

from gensbi.models.flux1joint.model import Flux1Joint, Flux1JointParams
from gensbi.models.wrappers import JointWrapper

import pytest

# %%


def get_params(id_merge_mode="sum", param_dtype=jnp.float32):
    return Flux1JointParams(
        in_channels=1,
        vec_in_dim=None,
        mlp_ratio=3.0,
        num_heads=2,
        depth_single_blocks=2,
        val_emb_dim=4,
        cond_emb_dim=2,
        id_emb_dim=4,
        qkv_bias=True,
        rngs=nnx.Rngs(0),
        dim_joint=4,
        id_merge_mode=id_merge_mode,
        id_embedding_strategy="absolute",
        guidance_embed=False,
        param_dtype=param_dtype,
    )


def init_test_model_joint_sum():
    params = get_params(id_merge_mode="sum", param_dtype=jnp.bfloat16)
    model = Flux1Joint(params)
    return model


def init_test_model_joint_concat():
    params = get_params(id_merge_mode="concat", param_dtype=jnp.bfloat16)
    model = Flux1Joint(params)
    return model


@pytest.mark.parametrize(
    "model_fn",
    [init_test_model_joint_sum, init_test_model_joint_concat],
)
def test_flux1joint_forward_shape(model_fn):
    model = model_fn()
    x = jnp.ones((1, 4, 1))
    t = jnp.ones((1, 1))
    node_ids = jnp.arange(4).reshape(1, -1, 1)
    condition_mask = jnp.zeros((1, 4, 1))
    out = model(t=t, obs=x, node_ids=node_ids, condition_mask=condition_mask)
    assert out.shape == (1, 4, 1), f"Output shape is incorrect, got {out.shape}"


@pytest.mark.parametrize(
    "model_fn",
    [init_test_model_joint_sum, init_test_model_joint_concat],
)
def test_flux1joint_wrapper(model_fn):
    model = model_fn()
    wrapper = JointWrapper(model)

    obs = jnp.ones((12, 2, 1))
    cond = jnp.ones((12, 2, 1))
    obs_ids = jnp.arange(2).reshape(1, -1, 1)
    cond_ids = jnp.arange(2).reshape(1, -1, 1)
    t = jnp.ones((12, 1))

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

    assert out.shape == (
        12,
        2,
        1,
    ), f"1 - Wrapper output shape is incorrect, got {out.shape}"

    vf = wrapper.get_vector_field(**extra_args)
    out = vf(t, obs, None)

    assert out.shape == (
        12,
        2,
        1,
    ), f"2 - Vector field output shape is incorrect, got {out.shape}"

    vf = wrapper.get_vector_field()
    out = vf(t, obs, args=extra_args)

    assert out.shape == (
        12,
        2,
        1,
    ), f"3 - Vector field output shape is incorrect, got {out.shape}"


@pytest.mark.parametrize(
    "model_fn",
    [init_test_model_joint_sum, init_test_model_joint_concat],
)
def test_flux1joint_param_dtype_propagation(model_fn):
    model = model_fn()

    assert model.obs_in.kernel[...].dtype == jnp.bfloat16
    assert model.time_in.in_layer.kernel[...].dtype == jnp.bfloat16
    assert model.time_in.out_layer.kernel[...].dtype == jnp.bfloat16
    assert model.condition_embedding[...].dtype == jnp.bfloat16

    # Representative block + head weights
    assert model.single_blocks.layers[0].linear1.kernel[...].dtype == jnp.bfloat16
    assert model.final_layer.linear.kernel[...].dtype == jnp.bfloat16



# %%

# Coverage improvement tests


def test_flux1joint_ndim_error():
    """Passing 2D input tensors should raise ValueError."""
    model = init_test_model_joint_sum()
    x = jnp.ones((1, 4))  # 2D, should be 3D
    t = jnp.ones((1, 1))
    node_ids = jnp.arange(4).reshape(1, -1, 1)
    condition_mask = jnp.zeros((1, 4, 1))

    with pytest.raises(ValueError):
        model(t=t, obs=x, node_ids=node_ids, condition_mask=condition_mask)


def _vec_params(**overrides):
    kwargs = dict(
        in_channels=1,
        vec_in_dim=4,
        mlp_ratio=3.0,
        num_heads=2,
        depth_single_blocks=2,
        val_emb_dim=4,
        cond_emb_dim=2,
        id_emb_dim=4,
        qkv_bias=True,
        rngs=nnx.Rngs(0),
        dim_joint=4,
        id_merge_mode="concat",
        id_embedding_strategy="absolute",
        param_dtype=jnp.bfloat16,
    )
    kwargs.update(overrides)
    return Flux1JointParams(**kwargs)


def _vec_inputs():
    return dict(
        t=jnp.ones((2, 1)),
        obs=jnp.ones((2, 4, 1)),
        node_ids=jnp.arange(4).reshape(1, -1, 1),
        condition_mask=jnp.zeros((1, 4, 1)),
    )


def _two_vectors():
    v = jnp.arange(8.0).reshape(2, 4) / 8
    return v, -v


def test_flux1joint_cond_vec_builds_without_guidance_embed():
    model = Flux1Joint(_vec_params())
    assert type(model.vector_in).__name__ == "MLPEmbedder"


def test_flux1joint_cond_vec_changes_output():
    model = Flux1Joint(_vec_params())
    v1, v2 = _two_vectors()
    out1 = model(**_vec_inputs(), cond_vec=v1)
    out2 = model(**_vec_inputs(), cond_vec=v2)
    assert out1.shape == _vec_inputs()["obs"].shape
    assert not jnp.allclose(out1, out2)


def test_flux1joint_cond_vec_broadcasts_batch_one():
    model = Flux1Joint(_vec_params())
    v = _two_vectors()[0][:1]
    out1 = model(**_vec_inputs(), cond_vec=v)
    out2 = model(**_vec_inputs(), cond_vec=jnp.repeat(v, 2, axis=0))
    assert jnp.allclose(out1, out2)


def test_flux1joint_cond_vec_positional():
    """The vector is the 5th positional argument and `edge_mask` stays 6th."""
    model = Flux1Joint(_vec_params())
    inp = _vec_inputs()
    v = _two_vectors()[0]
    out1 = model(
        inp["t"], inp["obs"], inp["node_ids"], inp["condition_mask"], v, None
    )
    assert jnp.allclose(out1, model(**inp, cond_vec=v))
    bound = inspect.signature(model.__call__).bind(1, 2, 3, 4, 5, 6)
    assert bound.arguments["cond_vec"] == 5
    assert bound.arguments["edge_mask"] == 6


def test_flux1joint_cond_vec_gradients_reach_vector_in():
    model = Flux1Joint(_vec_params())
    v = _two_vectors()[0]

    def loss_fn(m):
        return jnp.sum(m(**_vec_inputs(), cond_vec=v))

    grads = nnx.grad(loss_fn)(model)
    assert jnp.any(grads["vector_in"]["in_layer"]["kernel"][...] != 0)


def test_flux1joint_cond_vec_errors():
    model = Flux1Joint(_vec_params())
    with pytest.raises(ValueError, match="needs `cond_vec`"):
        model(**_vec_inputs())
    with pytest.raises(ValueError, match="vec_in_dim"):
        model(**_vec_inputs(), cond_vec=jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="vec_in_dim=None"):
        init_test_model_joint_sum()(**_vec_inputs(), cond_vec=jnp.ones((2, 4)))


@pytest.mark.parametrize("obs_batch, vec_batch", [(1, 2), (2, 3)])
def test_flux1joint_cond_vec_batch_mismatch_raises(obs_batch, vec_batch):
    model = Flux1Joint(_vec_params())
    inp = _vec_inputs()
    inp.update({name: inp[name][:obs_batch] for name in ("t", "obs")})
    with pytest.raises(ValueError, match="batch of"):
        model(**inp, cond_vec=jnp.ones((vec_batch, 4)))


def test_flux1joint_guidance_alias_warns_and_matches():
    model = Flux1Joint(_vec_params())
    v = _two_vectors()[0]
    expected = model(**_vec_inputs(), cond_vec=v)
    with pytest.warns(DeprecationWarning, match="guidance") as record:
        out = model(**_vec_inputs(), guidance=v)
    assert jnp.allclose(out, expected)
    # the warning points at the caller, not at library internals
    assert record[0].filename == __file__


def test_flux1joint_guidance_embed_deprecated():
    with pytest.warns(DeprecationWarning, match="guidance_embed") as record:
        _vec_params(guidance_embed=True)
    assert record[0].filename == __file__
    with pytest.raises(ValueError, match="vec_in_dim"):
        _vec_params(guidance_embed=True, vec_in_dim=None)


def test_flux1joint_param_tree_unchanged_without_vector():
    state = nnx.to_flat_state(nnx.state(init_test_model_joint_sum()))
    assert not any("vector_in" in path for path, _ in state)


def test_flux1joint_params_unknown_merge_mode():
    """Unknown id_merge_mode should raise AssertionError."""
    with pytest.raises(AssertionError, match="Unknown combining strategy"):
        Flux1JointParams(
            in_channels=1,
            vec_in_dim=None,
            mlp_ratio=3.0,
            num_heads=2,
            depth_single_blocks=2,
            val_emb_dim=4,
            cond_emb_dim=2,
            id_emb_dim=4,
            qkv_bias=True,
            rngs=nnx.Rngs(0),
            dim_joint=4,
            id_merge_mode="invalid",
        )
