import os

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
from flax import nnx

import warnings

import pytest

import tempfile

import grain
import numpy as np


import grain


from gensbi.experimental.models.autoencoders import AutoEncoderParams

from gensbi.experimental.recipes import VAE1DPipeline, VAE2DPipeline
from gensbi.experimental.recipes.vae_pipeline import parse_training_config


df_train_1D = jax.random.normal(jax.random.PRNGKey(0), (1000, 128, 2))
df_val_1D = jax.random.normal(jax.random.PRNGKey(1), (200, 128, 2))

train_dataset_1D = (
    grain.MapDataset.source(np.array(df_train_1D))
    .shuffle(42)
    .repeat()
    .to_iter_dataset()
    .batch(128)
)

val_dataset_1D = (
    grain.MapDataset.source(np.array(df_val_1D))
    .shuffle(42)
    .repeat()
    .to_iter_dataset()
    .batch(128)
)

ae_params_1D = AutoEncoderParams(
    resolution=128,
    in_channels=2,
    ch=32,
    out_ch=2,
    ch_mult=[
        1,  # 64
        2,  # 32
        4,  # 16
        8,  # 8
        16,  # 4
    ],
    num_res_blocks=1,
    z_channels=128,
    scale_factor=0.3611,
    shift_factor=0.1159,
    rngs=nnx.Rngs(42),
    param_dtype=jnp.float32,
)

df_train_2D = jax.random.normal(jax.random.PRNGKey(0), (1000, 32, 32, 2))
df_val_2D = jax.random.normal(jax.random.PRNGKey(1), (200, 32, 32, 2))

train_dataset_2D = (
    grain.MapDataset.source(np.array(df_train_2D))
    .shuffle(42)
    .repeat()
    .to_iter_dataset()
    .batch(128)
)

val_dataset_2D = (
    grain.MapDataset.source(np.array(df_val_2D))
    .shuffle(42)
    .repeat()
    .to_iter_dataset()
    .batch(128)
)


ae_params_2D = AutoEncoderParams(
    resolution=32,
    in_channels=2,
    ch=32,
    out_ch=2,
    ch_mult=[
        1,  # 16
        2,  # 8
        4,  # 4
        8,  # 2
    ],
    num_res_blocks=1,
    z_channels=128,
    scale_factor=0.3611,
    shift_factor=0.1159,
    rngs=nnx.Rngs(42),
    param_dtype=jnp.float32,
)


@pytest.mark.parametrize(
    "pipeline_cls, params, train_dataset, val_dataset",
    [
        (VAE1DPipeline, ae_params_1D, train_dataset_1D, val_dataset_1D),
        (VAE2DPipeline, ae_params_2D, train_dataset_2D, val_dataset_2D),
    ],
)
@pytest.mark.experimental
def test_vae_pipeline(pipeline_cls, params, train_dataset, val_dataset):

    home = os.path.expanduser("~")
    with tempfile.TemporaryDirectory(dir=home) as model_dir:
        training_config = pipeline_cls.get_default_training_config()
        training_config["checkpoint_dir"] = model_dir
        training_config["val_every"] = 1  # validate every epoch

        pipeline = pipeline_cls(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            params=params,
            training_config=training_config,
        )

        # try to train the model
        pipeline.train(nnx.Rngs(0), 2, save_model=True)

        x_in = next(iter(val_dataset))
        key = jax.random.PRNGKey(0)
        x_out = pipeline.model(x_in, key)
        x_out_ema = pipeline.ema_model(x_in, key)

        assert (
            x_out.shape == x_in.shape
        ), "Output shape does not match input shape. Got {} expected {}".format(
            x_out.shape, x_in.shape
        )
        assert (
            x_out_ema.shape == x_in.shape
        ), "Output shape from the ema model does not match input shape. Got {} expected {}".format(
            x_out_ema.shape, x_in.shape
        )

        pipeline2 = pipeline_cls(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            params=params,
            training_config=training_config,
        )

        pipeline2.restore_model()

        out_restored = pipeline2.model(x_in, key)
        out_ema_restored = pipeline2.ema_model(x_in, key)

        assert jnp.allclose(
            x_out, out_restored
        ), "Restored model output does not match original model output."

        assert jnp.allclose(
            x_out_ema, out_ema_restored
        ), "Restored ema model output does not match original ema model output."


@pytest.mark.experimental
def test_vae_build_does_not_create_checkpoint_dir(tmp_path):
    training_config = VAE1DPipeline.get_default_training_config()
    training_config["checkpoint_dir"] = str(tmp_path / "ckpt")

    VAE1DPipeline(
        train_dataset=train_dataset_1D,
        val_dataset=val_dataset_1D,
        params=ae_params_1D,
        training_config=training_config,
    )

    assert not (tmp_path / "ckpt").exists()


def _make_small_vae_pipeline(tmp_path, **config_overrides):
    """Build a fresh, cheap ``VAE1DPipeline`` with overrides of the default config."""
    params = AutoEncoderParams(
        resolution=16,
        in_channels=2,
        ch=32,
        out_ch=2,
        ch_mult=[1, 2],
        num_res_blocks=1,
        z_channels=4,
        scale_factor=1.0,
        shift_factor=0.0,
        rngs=nnx.Rngs(0),
        param_dtype=jnp.float32,
    )
    dataset = (
        grain.MapDataset.source(np.array(df_train_1D[:64, :16]))
        .repeat()
        .to_iter_dataset()
        .batch(8)
    )
    training_config = VAE1DPipeline.get_default_training_config()
    training_config["checkpoint_dir"] = str(tmp_path / "ckpt")
    training_config.update(config_overrides)
    return VAE1DPipeline(dataset, dataset, params, training_config)


def _copy_params(model):
    return jax.tree.map(np.array, nnx.to_pure_dict(nnx.state(model, nnx.Param)))


@pytest.mark.experimental
@pytest.mark.parametrize("nsteps", [30, 12])  # 12: the 11th bad step is the last one
def test_vae_early_stopping_restores_the_best_weights(tmp_path, nsteps):
    pipeline = _make_small_vae_pipeline(
        tmp_path, val_every=1, max_lr=1e-3, warmup_steps=1, ema_decay=0.9
    )
    models = (pipeline.model, pipeline.ema_model)

    recorded = []  # (model, ema_model) parameters at each validation call

    def val_step(model, batch, key, kl_weight):
        # This pipeline counts a bad step when the validation loss exceeds the
        # training loss by more than 10%, so all of these do. Call 0 is the
        # pre-training loss, call 1 is the only improvement on it.
        loss = 1e8 if len(recorded) == 1 else 1e9
        recorded.append((_copy_params(model), _copy_params(pipeline.ema_model)))
        return jnp.asarray(loss)

    pipeline.get_val_step_fn = lambda: val_step
    pipeline.train(nnx.Rngs(0), nsteps=nsteps, save_model=False)

    assert len(recorded) == 12  # stopped early
    assert pipeline.model is models[0] and pipeline.ema_model is models[1]
    for model, best, last in zip(models, recorded[1], recorded[-1]):
        final = _copy_params(model)
        jax.tree.map(np.testing.assert_array_equal, final, best)
        assert not all(jax.tree.leaves(jax.tree.map(np.array_equal, final, last)))


@pytest.mark.experimental
def test_vae_no_snapshots_without_early_stopping(tmp_path, monkeypatch):
    taken = []
    monkeypatch.setattr(
        "gensbi.experimental.recipes.vae_pipeline._snapshot_state", taken.append
    )
    pipeline = _make_small_vae_pipeline(tmp_path, val_every=1, early_stopping=False)
    losses = iter([3.0, 2.0, 1.0])  # validation improves
    pipeline.get_val_step_fn = lambda: lambda *args: jnp.asarray(next(losses))
    pipeline.train(nnx.Rngs(0), nsteps=3, save_model=False)
    assert taken == []


@pytest.mark.experimental
def test_vae_ema_sees_every_weight_update(tmp_path):
    # without decay the EMA is a copy of the weights it was last updated from
    pipeline = _make_small_vae_pipeline(tmp_path, multistep=2, ema_decay=0.0)
    pipeline.train(nnx.Rngs(0), nsteps=3, save_model=False)
    jax.tree.map(
        np.testing.assert_array_equal,
        _copy_params(pipeline.ema_model),
        _copy_params(pipeline.model),
    )


@pytest.mark.experimental
@pytest.mark.parametrize("multistep", [1, 2])
def test_vae_lr_schedule_is_laid_out_in_weight_updates(tmp_path, multistep):
    pipeline = _make_small_vae_pipeline(
        tmp_path,
        multistep=multistep,
        nsteps=20,
        warmup_steps=2,
        decay_transition=0.5,
        max_lr=1e-3,
        min_lr=1e-5,
    )
    lr = pipeline._get_lr_schedule()
    np.testing.assert_allclose(lr(1), 5.0005e-4, rtol=1e-4)  # half-way through warm-up
    for u in (2, 9, 10):
        np.testing.assert_allclose(lr(u), 1e-3, rtol=1e-6)  # constant until the decay
    np.testing.assert_allclose(lr(15), 5.05e-4, rtol=1e-4)  # cosine mid-point
    np.testing.assert_allclose(lr(20), 1e-5, rtol=1e-4)  # end of training


@pytest.mark.experimental
def test_vae_train_runs_nsteps_weight_updates(tmp_path):
    pipeline = _make_small_vae_pipeline(
        tmp_path, multistep=2, val_every=1, early_stopping=False
    )
    built = {}
    for name in ("_get_optimizer", "_get_ema_optimizer"):

        def wrapper(name=name, build=getattr(pipeline, name)):
            built[name] = build()
            return built[name]

        setattr(pipeline, name, wrapper)

    _, val_losses = pipeline.train(nnx.Rngs(0), nsteps=2, save_model=False)

    assert int(built["_get_optimizer"].step[...]) == 4  # loop iterations
    assert int(built["_get_optimizer"].opt_state.gradient_step[...]) == 2
    assert int(built["_get_ema_optimizer"].step[...]) == 2
    assert len(val_losses) == 1  # weight update 1


@pytest.mark.experimental
def test_vae_parse_training_config_does_not_scale_steps_by_multistep(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "training:\n  nsteps: 10\n  val_every: 5\n  multistep: 2\n"
        "optimizer:\n  warmup_steps: 3\n"
    )
    tc = parse_training_config(str(cfg))
    expected = dict(nsteps=10, val_every=5, warmup_steps=3, multistep=2)
    assert {k: tc[k] for k in expected} == expected


@pytest.mark.experimental
def test_vae_warns_that_checkpoint_training_is_not_supported(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("training:\n  checkpoint_training: true\n")
    pipeline = _make_small_vae_pipeline(tmp_path, **parse_training_config(str(cfg)))
    with pytest.warns(UserWarning, match="checkpoint_training"):
        pipeline.train(nnx.Rngs(0), nsteps=1, save_model=False)

    cfg.write_text("training:\n  multistep: 1\n")
    pipeline = _make_small_vae_pipeline(tmp_path, **parse_training_config(str(cfg)))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*checkpoint_training")
        pipeline.train(nnx.Rngs(0), nsteps=1, save_model=False)
