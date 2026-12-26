"""Tests for the training loop and checkpointing of the pipelines."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import sys
from pathlib import Path

import grain
import jax
import numpy as np
import pytest
from flax import nnx

from gensbi.core import FlowMatchingMethod
from gensbi.recipes import JointPipeline

sys.path.append(str(Path(__file__).parent))
from mock_models import MockJointModel

nsamples = 1000
dim_obs = 2
dim_cond = 7
data = np.asarray(
    jax.random.normal(jax.random.PRNGKey(0), (nsamples, dim_obs + dim_cond, 2))
)


def _make_dataset(samples):
    return grain.MapDataset.source(samples).shuffle(42).repeat().to_iter_dataset().batch(32)


def _make_pipeline(tmp_path, **config_overrides):
    """Build a fresh mock ``JointPipeline``.

    ``config_overrides`` are applied on top of the default training config.
    ``checkpoint_dir`` is ``tmp_path / "ckpt"``, which is not created here.
    """
    training_config = JointPipeline.get_default_training_config()
    training_config["checkpoint_dir"] = str(tmp_path / "ckpt")
    training_config.update(config_overrides)

    return JointPipeline(
        model=MockJointModel(),
        train_dataset=_make_dataset(data[:800]),
        val_dataset=_make_dataset(data[800:]),
        dim_obs=dim_obs,
        dim_cond=dim_cond,
        method=FlowMatchingMethod(),
        ch_obs=2,
        training_config=training_config,
    )


def test_build_does_not_create_checkpoint_dir(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    assert not (tmp_path / "ckpt").exists()
    pipeline.train(nnx.Rngs(0), nsteps=2, save_model=False)
    assert not (tmp_path / "ckpt").exists()


def test_restore_from_missing_checkpoint_dir_raises(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    with pytest.raises(FileNotFoundError):
        pipeline.restore_model()
    with pytest.raises(FileNotFoundError):
        pipeline.restore_intermediate()
    assert not (tmp_path / "ckpt").exists()


def test_save_model_creates_checkpoint_dir(tmp_path):
    pipeline = _make_pipeline(tmp_path)
    pipeline.train(nnx.Rngs(0), nsteps=2, save_model=True)
    assert (tmp_path / "ckpt" / "ema").is_dir()
