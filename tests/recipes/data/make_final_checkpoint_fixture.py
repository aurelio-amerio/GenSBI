"""
Write ``final_checkpoint_0_5_4/``: a final checkpoint of GenSBI 0.5.4.

``tests/recipes/test_old_checkpoints.py`` restores it with the current code. It
holds ``ckpt/``, written by ``save_model`` of the released package, and
``expected.npz``, the weights that were saved.

Run it from the repository root, in an environment with the released package and
without ``src/`` on ``PYTHONPATH``::

    uv run --no-project --with gensbi==0.5.4 --with jax==0.12.1 --with jaxlib==0.12.1 \
        python -m tests.recipes.data.make_final_checkpoint_fixture

jax is pinned because flax 0.12.12 cannot be imported with jax 0.12.2.

The script must only use what GenSBI 0.5.4 has.
"""

import os

# the checkpoint records the devices its arrays were on
os.environ["JAX_PLATFORMS"] = "cpu"

import shutil
from pathlib import Path

import gensbi
import grain
import jax
import numpy as np
from flax import nnx
from gensbi.core import FlowMatchingMethod
from gensbi.recipes import ConditionalPipeline

from tests.recipes.mock_models import DropoutConditionalModel

OUT = Path(__file__).resolve().parent / "final_checkpoint_0_5_4"


def main():
    source = Path(__file__).resolve().parents[3] / "src"
    assert not Path(gensbi.__file__).resolve().is_relative_to(source), (
        f"gensbi comes from {gensbi.__file__}, not from the released package"
    )
    assert gensbi.__version__ == "0.5.4", gensbi.__version__

    shutil.rmtree(OUT, ignore_errors=True)
    cfg = ConditionalPipeline.get_default_training_config()
    cfg.update(checkpoint_dir=str(OUT / "ckpt"))
    dataset = grain.MapDataset.source(np.zeros((4, 9, 2), np.float32)).to_iter_dataset()
    loader = dataset.batch(4).map(lambda batch: (batch[:, :2], batch[:, 2:]))
    pipeline = ConditionalPipeline(
        DropoutConditionalModel(0),
        loader,
        loader,
        2,
        7,
        method=FlowMatchingMethod(),
        ch_obs=2,
        ch_cond=2,
        training_config=cfg,
    )

    # Random weights, different in the two models and from those of a new one,
    # so that a state that is not loaded, or swapped, cannot pass the test.
    expected = {}
    for seed, (name, model) in enumerate(
        (("model", pipeline.model), ("ema_model", pipeline.ema_model)), start=1
    ):
        params = nnx.to_flat_state(nnx.state(model, nnx.Param))
        keys = jax.random.split(jax.random.PRNGKey(seed), len(params))
        for key, (path, param) in zip(keys, params):
            param[...] = jax.random.normal(key, param.shape, param.dtype)
            expected[f"{name}/{'/'.join(map(str, path))}"] = np.asarray(param[...])

    pipeline.save_model()
    # orbax writes the absolute path of the checkpoint into these files, and
    # only looks at whether they exist
    for marker in OUT.rglob("commit_success.txt"):
        marker.write_text("Checkpoint commit was successful\n")
    np.savez(OUT / "expected.npz", **expected)


if __name__ == "__main__":
    main()
