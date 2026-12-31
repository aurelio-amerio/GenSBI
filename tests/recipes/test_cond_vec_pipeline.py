"""The global conditioning vector ``cond_vec`` through wrappers, parsers and pipelines."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import nnx

sys.path.append(str(Path(__file__).parent))
from mock_models import MockConditionalModel
from model_test_helpers import (
    dim_cond,
    dim_joint,
    dim_obs,
    train_dataset_cond,
    train_dataset_joint,
    val_dataset_cond,
    val_dataset_joint,
)

from gensbi.models import (
    ConditionalWrapper,
    Flux1Joint,
    Flux1JointParams,
    Flux1Params,
    JointWrapper,
)
from gensbi.models.flux1.layers import MLPEmbedder
from gensbi.recipes import Flux1FlowPipeline, Flux1JointFlowPipeline
from gensbi.recipes.flux1 import parse_flux1_params
from gensbi.recipes.flux1joint import parse_flux1joint_params
from gensbi.recipes.pipeline import _condition_extras

CONFIGS = Path(__file__).parent / "configs"

VEC_IN_DIM = 3

_key_obs, _key_cond = jax.random.split(jax.random.PRNGKey(0))
obs = jax.random.normal(_key_obs, (4, dim_obs, 2))
x_o = jax.random.normal(_key_cond, (2, dim_cond, 2))
obs_ids = jnp.zeros((1, dim_obs, 2), dtype=jnp.int32)
cond_ids = jnp.ones((1, dim_cond, 2), dtype=jnp.int32)
t = jnp.full((4,), 0.5)

v1 = jnp.ones((1, VEC_IN_DIM))
v2 = -2.0 * jnp.ones((1, VEC_IN_DIM))


class _RecordingModel(nnx.Module):
    """Conditional model that records the keyword arguments it is called with."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["obs"]


def _make_pipeline():
    params = Flux1Params(
        in_channels=2,
        vec_in_dim=VEC_IN_DIM,
        context_in_dim=2,
        mlp_ratio=1,
        num_heads=2,
        depth=1,
        depth_single_blocks=1,
        axes_dim=[2],
        qkv_bias=True,
        dim_obs=dim_obs,
        dim_cond=dim_cond,
        theta=20,
        rngs=nnx.Rngs(0),
        param_dtype=jnp.float32,
    )
    return Flux1FlowPipeline(
        train_dataset_cond, val_dataset_cond, dim_obs, dim_cond, params=params
    )


@pytest.fixture(scope="module")
def pipeline():
    pipeline = _make_pipeline()
    pipeline._wrap_model()  # done by ``train`` and ``restore_model`` otherwise
    return pipeline


def _write_config(tmp_path, name, **model_updates):
    """Copy of a checked-in config with entries of its ``model`` section replaced."""
    config = yaml.safe_load((CONFIGS / name).read_text())
    config["model"].update(model_updates)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    return str(path)


def _flux1_from_config(config_path, checkpoint_dir):
    return Flux1FlowPipeline.init_pipeline_from_config(
        train_dataset_cond,
        val_dataset_cond,
        dim_obs,
        dim_cond,
        config_path,
        str(checkpoint_dir),
    )


# -- Wrappers ----------------------------------------------------------------


def test_wrapper_guidance_only_model_still_works():
    wrapper = ConditionalWrapper(MockConditionalModel())
    out = wrapper(t, obs, obs_ids, x_o[:1], cond_ids)
    assert out.shape == obs.shape


def test_wrapper_forwards_cond_vec():
    model = _RecordingModel()
    ConditionalWrapper(model)(t, obs, obs_ids, x_o[:1], cond_ids, cond_vec=v1)
    assert model.calls[-1]["cond_vec"] is v1
    assert "guidance" not in model.calls[-1]


def test_wrapper_forwards_guidance_under_its_own_name():
    model = _RecordingModel()
    ConditionalWrapper(model)(t, obs, obs_ids, x_o[:1], cond_ids, guidance=v1)
    assert model.calls[-1]["guidance"] is v1
    assert "cond_vec" not in model.calls[-1]


def test_wrapper_forwards_nothing_when_none():
    model = _RecordingModel()
    ConditionalWrapper(model)(t, obs, obs_ids, x_o[:1], cond_ids)
    assert not {"cond_vec", "guidance"} & model.calls[-1].keys()


def test_joint_wrapper_forwards_cond_vec():
    model = Flux1Joint(
        Flux1JointParams(
            in_channels=2,
            vec_in_dim=VEC_IN_DIM,
            mlp_ratio=1,
            num_heads=2,
            depth_single_blocks=1,
            val_emb_dim=4,
            cond_emb_dim=2,
            id_emb_dim=4,
            qkv_bias=True,
            rngs=nnx.Rngs(0),
            dim_joint=dim_joint,
        )
    )
    wrapper = JointWrapper(model)
    ids = jnp.arange(dim_joint).reshape(1, dim_joint, 1)
    args = (t, obs, ids[:, :dim_obs], x_o[:1], ids[:, dim_obs:])
    out1 = wrapper(*args, cond_vec=v1)
    out2 = wrapper(*args, cond_vec=v2)
    assert not np.allclose(out1, out2)


# -- YAML parsers ------------------------------------------------------------


def test_parse_flux1_params_reads_vector(tmp_path):
    config = _write_config(tmp_path, "config_flow_flux.yaml", vec_in_dim=7)
    assert parse_flux1_params(config)["vec_in_dim"] == 7
    pipeline = _flux1_from_config(config, tmp_path)
    assert isinstance(pipeline.model.vector_in, MLPEmbedder)


def test_parse_flux1_params_accepts_guidance_embed(tmp_path):
    config = _write_config(
        tmp_path, "config_flow_flux.yaml", vec_in_dim=7, guidance_embed=True
    )
    assert parse_flux1_params(config)["guidance_embed"] is True
    with pytest.warns(DeprecationWarning, match="guidance_embed"):
        pipeline = _flux1_from_config(config, tmp_path)
    assert isinstance(pipeline.model.vector_in, MLPEmbedder)


def test_parse_flux1joint_params_reads_vector(tmp_path):
    config = _write_config(tmp_path, "config_flow_flux1joint.yaml", vec_in_dim=7)
    assert parse_flux1joint_params(config)["vec_in_dim"] == 7
    pipeline = Flux1JointFlowPipeline.init_pipeline_from_config(
        train_dataset_joint,
        val_dataset_joint,
        dim_obs,
        dim_cond,
        config,
        str(tmp_path),
    )
    assert isinstance(pipeline.model.vector_in, MLPEmbedder)


# -- Pipeline surface --------------------------------------------------------


def test_sampler_cond_vec_changes_samples(pipeline):
    key = jax.random.PRNGKey(1)
    s1, s2 = (
        pipeline.get_sampler(
            x_o[:1], use_ema=False, step_size=0.25, model_extras={"cond_vec": v}
        )(key, 4)
        for v in (v1, v2)
    )
    assert s1.shape == (4, dim_obs, 2)
    assert not np.allclose(s1, s2)


def test_sample_batched_cond_vec_shared_by_conditions(pipeline):
    key = jax.random.PRNGKey(1)
    s1, s2 = (
        pipeline.sample_batched(
            key,
            x_o,
            nsamples=4,
            use_ema=False,
            step_size=0.25,
            show_progress_bars=False,
            model_extras={"cond_vec": v},
        )
        for v in (v1, v2)
    )
    assert s1.shape == (4, 2, dim_obs, 2)

    keys_per_cond = jax.random.split(key, x_o.shape[0])
    for i in range(x_o.shape[0]):
        assert not np.allclose(s1[:, i], s2[:, i])
        sampler = pipeline.get_sampler(
            x_o[i : i + 1],
            use_ema=False,
            step_size=0.25,
            model_extras={"cond_vec": v1},
        )
        np.testing.assert_allclose(s1[:, i], sampler(keys_per_cond[i], 4), atol=1e-5)


@pytest.mark.parametrize(
    "nsamples, chunk_size",
    [
        (4, None),
        (2, None),  # as many samples as conditions: rows must not go to samples
        (4, 3),
    ],
)
def test_sample_batched_cond_vec_per_condition(pipeline, nsamples, chunk_size):
    """Row ``i`` of a ``(n_conditions, vec_in_dim)`` vector goes with ``x_o[i]``."""
    key = jax.random.PRNGKey(1)
    kwargs = dict(
        nsamples=nsamples,
        chunk_size=chunk_size,
        use_ema=False,
        step_size=0.25,
        show_progress_bars=False,
    )
    per_condition = pipeline.sample_batched(
        key, x_o, model_extras={"cond_vec": jnp.concatenate([v1, v2])}, **kwargs
    )
    all_v1, all_v2 = (
        pipeline.sample_batched(key, x_o, model_extras={"cond_vec": v}, **kwargs)
        for v in (v1, v2)
    )
    assert per_condition.shape == (nsamples, 2, dim_obs, 2)
    np.testing.assert_allclose(per_condition[:, 0], all_v1[:, 0], atol=1e-5)
    np.testing.assert_allclose(per_condition[:, 1], all_v2[:, 1], atol=1e-5)
    assert not np.allclose(per_condition[:, 1], all_v1[:, 1])


def test_sample_batched_guidance_alias_per_condition(pipeline):
    key = jax.random.PRNGKey(1)
    vectors = jnp.concatenate([v1, v2])
    kwargs = dict(
        nsamples=2, use_ema=False, step_size=0.25, show_progress_bars=False
    )
    expected = pipeline.sample_batched(
        key, x_o, model_extras={"cond_vec": vectors}, **kwargs
    )
    with pytest.warns(DeprecationWarning, match="guidance"):
        samples = pipeline.sample_batched(
            key, x_o, model_extras={"guidance": vectors}, **kwargs
        )
    np.testing.assert_allclose(samples, expected, atol=1e-5)


def test_sample_batched_1d_cond_vec_is_shared():
    """A 1-D vector is one vector, also when its width is the number of conditions."""
    extras = {"cond_vec": jnp.arange(2.0), "other": jnp.arange(2)}
    for i in range(2):
        assert _condition_extras(extras, i, 2) == extras


def test_sample_batched_leaves_other_extras_whole():
    """Only the vector has a row per condition: a raw key ``(2,)`` is not split."""
    encoder_key = jax.random.PRNGKey(0)
    extras = {"cond_vec": jnp.concatenate([v1, v2]), "encoder_key": encoder_key}
    extras_1 = _condition_extras(extras, 1, 2)
    np.testing.assert_array_equal(extras_1["cond_vec"], v2)
    assert extras_1["encoder_key"] is encoder_key
    assert extras["cond_vec"].shape == (2, VEC_IN_DIM)  # the caller's dict is kept


def test_sample_batched_rejects_other_cond_vec_batch(pipeline):
    # nsamples = 3 matches the rows, so the model itself would accept them
    with pytest.raises(ValueError, match="3 rows for 2 conditions"):
        pipeline.sample_batched(
            jax.random.PRNGKey(1),
            x_o,
            nsamples=3,
            use_ema=False,
            step_size=0.25,
            show_progress_bars=False,
            model_extras={"cond_vec": jnp.ones((3, VEC_IN_DIM))},
        )


def test_log_prob_cond_vec_changes_value(pipeline):
    lp1, lp2 = (
        pipeline.get_log_prob_fn(
            x_o[:1],
            use_ema=False,
            method="Euler",
            step_size=0.25,
            model_extras={"cond_vec": v},
        )(obs)
        for v in (v1, v2)
    )
    assert lp1.shape[-1] == obs.shape[0]
    assert not np.allclose(lp1, lp2)


def test_exact_log_prob_rejects_per_row_cond_vec(pipeline):
    """The exact divergence evaluates one row at a time, so it cannot match a
    vector to each row: this has to be an error, not a wrong density."""
    log_prob = pipeline.get_log_prob_fn(
        x_o[:1],
        use_ema=False,
        method="Euler",
        step_size=0.25,
        exact_divergence=True,
        model_extras={"cond_vec": jnp.repeat(v1, obs.shape[0], axis=0)},
    )
    with pytest.raises(ValueError, match="batch of"):
        log_prob(obs)


def test_save_load_model_with_vector(tmp_path):
    config = _write_config(tmp_path, "config_flow_flux.yaml", vec_in_dim=VEC_IN_DIM)
    saved = _flux1_from_config(config, tmp_path / "checkpoints")
    loaded = _flux1_from_config(config, tmp_path / "checkpoints")

    def evaluate(pipeline, use_ema):
        model = pipeline.ema_model if use_ema else pipeline.model
        return ConditionalWrapper(model)(
            t, obs, pipeline.obs_ids, x_o[:1], pipeline.cond_ids, cond_vec=v1
        )

    # Both pipelines start from the same weights: change the vector layer of the
    # saved one, so that only a real load can make them agree.
    untouched = evaluate(loaded, use_ema=False)
    for model in (saved.model, saved.ema_model):
        model.vector_in.out_layer.kernel[...] *= 3.0
    assert not np.allclose(evaluate(saved, use_ema=False), untouched)

    saved.save_model(experiment_id=1)
    loaded.restore_model(experiment_id=1)

    for use_ema in (False, True):
        np.testing.assert_array_equal(
            evaluate(loaded, use_ema), evaluate(saved, use_ema)
        )
