"""Checkpoints written by a released GenSBI still load."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import shutil
from pathlib import Path

import numpy as np
from flax import nnx

from gensbi.core import FlowMatchingMethod
from gensbi.recipes import ConditionalPipeline

from tests.recipes.mock_models import DropoutConditionalModel

# written by data/make_final_checkpoint_fixture.py
FIXTURE = Path(__file__).parent / "data" / "final_checkpoint_0_5_4"


def test_final_checkpoint_of_0_5_4_restores(tmp_path):
    shutil.copytree(FIXTURE / "ckpt", tmp_path / "ckpt")
    cfg = ConditionalPipeline.get_default_training_config()
    cfg.update(checkpoint_dir=str(tmp_path / "ckpt"))
    pipeline = ConditionalPipeline(
        DropoutConditionalModel(0),
        None,
        None,
        2,
        7,
        method=FlowMatchingMethod(),
        ch_obs=2,
        ch_cond=2,
        training_config=cfg,
    )

    pipeline.restore_model()

    models = {"model": pipeline.model, "ema_model": pipeline.ema_model}
    restored = {
        f"{name}/{'/'.join(map(str, path))}": np.asarray(param[...])
        for name, model in models.items()
        for path, param in nnx.to_flat_state(nnx.state(model, nnx.Param))
    }
    with np.load(FIXTURE / "expected.npz") as expected:
        assert sorted(restored) == sorted(expected.files)
        for key, value in restored.items():
            np.testing.assert_array_equal(value, expected[key], err_msg=key)
