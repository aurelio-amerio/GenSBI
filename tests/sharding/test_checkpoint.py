# tests/sharding/test_checkpoint.py
import shutil
import numpy as np
import pytest
import jax, jax.numpy as jnp
from flax import nnx
from jax.sharding import NamedSharding
from gensbi import sharding as sh
from gensbi.recipes import Flux1FlowPipeline
from .helpers import *
from .test_pipeline import _assert_params_close
from tests.recipes.test_training_resume import _assert_trees_equal, _host, _model_weights, _trees


def _flat_ndims(node):
    return {"/".join(map(str, p)): v[...].ndim for p, v in nnx.to_flat_state(nnx.state(node))}


def _assert_same_placement(before, after, node, sharded=True):
    nd = _flat_ndims(node)
    assert set(before) == set(after)
    for k in before:
        assert after[k].is_equivalent_to(before[k], nd[k]), k
    # non-vacuous: something is really sharded, or for a replicating rule, on a mesh
    if sharded:
        assert any(not before[k].is_fully_replicated for k in before)
    else:
        assert all(isinstance(s, NamedSharding) for s in before.values())


def _flux(tc, **kw):
    return Flux1FlowPipeline(train_dataset_cond, val_dataset_cond, dim_obs, dim_cond, ch_obs=2, ch_cond=2,
                             params=small_flux1_params(), training_config=tc, **kw)


@requires_8_devices
def test_restore_follows_current_placement(tmp_path):
    tc = test_training_config(tmp_path, 10)
    a = _flux(tc)
    a.train(nnx.Rngs(0), save_model=True)
    mesh = sh.make_mesh()
    b = _flux(dict(tc), mesh=mesh, sharding_rule="fsdp")
    before = sh.sharding_of(b.model); b.restore_model()
    after = sh.sharding_of(b.model)
    _assert_same_placement(before, after, b.model)
    _assert_params_close(a.model, b.model, rtol=0, atol=0)
    b.save_model(experiment_id=2)
    c = _flux(dict(tc))
    c.restore_model(experiment_id=2)
    assert isinstance(c.model.obs_in.kernel[...].sharding, jax.sharding.SingleDeviceSharding)
    _assert_params_close(b.model, c.model, rtol=0, atol=0)


@requires_8_devices
def test_safetensors_roundtrip_keeps_placement(tmp_path):
    mesh = sh.make_mesh()
    p = _flux(test_training_config(tmp_path, 10), mesh=mesh, sharding_rule="fsdp")
    before = sh.sharding_of(p.ema_model)
    p.export_safetensors(tmp_path / "w.safetensors"); p.import_safetensors(tmp_path / "w.safetensors")
    after = sh.sharding_of(p.ema_model)
    _assert_same_placement(before, after, p.ema_model)


@requires_8_devices
def test_fit_standardization_keeps_placement(tmp_path):
    from gensbi.recipes import ConditionalFlowPipeline
    from gensbi.models import MAFlow, MAFlowParams
    mesh = sh.make_mesh()
    flow = MAFlow(MAFlowParams(rngs=nnx.Rngs(0), dim=dim_obs, cond_dim=dim_cond, n_layers=2, nn_width=16, channels=2, cond_channels=2))
    p = ConditionalFlowPipeline(flow, train_dataset_cond, val_dataset_cond, dim_obs, dim_cond, ch_obs=2, ch_cond=2,
                                training_config=test_training_config(tmp_path, 10), mesh=mesh)
    p.fit_standardization(jnp.ones((64, dim_obs, 2)), axis=(0, 1))
    for node in (p.model, p.ema_model):
        for name, s in sh.sharding_of(node).items():
            assert isinstance(s, NamedSharding) and s.mesh == mesh, name


def _resumable_config(folder, **overrides):
    tc = test_training_config(folder, 10)
    tc.update(checkpoint_training=True, **overrides)
    return tc


def _scale_validation(pipeline, factors):
    """Multiply the ``i``-th validation loss by ``factors[i]``, so that the best one is chosen."""
    factors = iter(factors)
    get_val_step_fn = pipeline.get_val_step_fn

    def scaled(loss_fn):
        val_step = get_val_step_fn(loss_fn)
        return lambda model, batch, key: val_step(model, batch, key) * next(factors)

    pipeline.get_val_step_fn = scaled


def _record_placement_before_loading(pipeline):
    before = {}
    load = pipeline._load_train_state

    def recording(state, extend_from=None):
        before.update(model=sh.sharding_of(pipeline.model),
                      ema_model=sh.sharding_of(pipeline.ema_model),
                      optimizer=sh.sharding_of(state.optimizer))
        return load(state, extend_from)

    pipeline._load_train_state = recording
    return before


@requires_8_devices
@pytest.mark.parametrize("rule", ["fsdp", "replicated"])
def test_resume_on_a_mesh_keeps_placement_and_result(tmp_path, rule):
    mesh = sh.make_mesh()

    def make(name, factors):
        tc = _resumable_config(tmp_path / name, val_every=2, early_stopping=True)
        p = _flux(tc, mesh=mesh, sharding_rule=rule)
        _scale_validation(p, factors)
        return p

    # the validation after update 3 is the best one, so at the stop the best
    # weights are not the current ones; patience is never exhausted
    factors = [1, 0.5, 100, 100, 100]
    a = make("a", factors)
    a_losses = a.train(nnx.Rngs(0), save_model=False)
    b = make("b", factors[:3])
    b.train(nnx.Rngs(0), save_model=False, stop_at=5)

    c = make("b", factors[3:])
    before = _record_placement_before_loading(c)
    c.train(nnx.Rngs(1), save_model=False, stop_at=5)  # loads and trains nothing
    s = c.train_state
    for name, node in (("model", c.model), ("ema_model", c.ema_model), ("optimizer", s.optimizer)):
        _assert_same_placement(before[name], sh.sharding_of(node), node, sharded=rule == "fsdp")
    _assert_trees_equal(_trees(c), _trees(b))
    for name, node, best, saved in (
        ("model", c.model, s.best_state, b.train_state.best_state),
        ("ema_model", c.ema_model, s.best_state_ema, b.train_state.best_state_ema),
    ):
        best_node = nnx.merge(nnx.graphdef(node), best)
        _assert_same_placement(before[name], sh.sharding_of(best_node), best_node, sharded=rule == "fsdp")
        _assert_trees_equal(jax.tree.map(_host, nnx.to_pure_dict(best)),
                            jax.tree.map(_host, nnx.to_pure_dict(saved)))
        with pytest.raises(AssertionError):
            _assert_params_close(node, best_node, rtol=0, atol=0)

    c_losses = c.train(nnx.Rngs(1), save_model=False)
    assert c.train_state.step == 10 and not c.train_state.stopped_early
    assert c_losses == a_losses
    _assert_trees_equal(_trees(c), _trees(a))


@pytest.fixture(scope="module")
def stopped_mesh_run(tmp_path_factory):
    """A pipeline on a mesh, stopped after 5 of 10 weight updates."""
    tc = _resumable_config(tmp_path_factory.mktemp("mesh"))
    p = _flux(tc, mesh=sh.make_mesh(), sharding_rule="fsdp")
    p.train(nnx.Rngs(0), save_model=False, stop_at=5)
    return p


def _assert_on_single_device(*nodes):
    for node in nodes:
        for name, s in sh.sharding_of(node).items():
            assert isinstance(s, jax.sharding.SingleDeviceSharding), name


@requires_8_devices
def test_single_device_resume_of_a_mesh_checkpoint(tmp_path, stopped_mesh_run):
    b = stopped_mesh_run
    # a copy, because training on writes into it
    shutil.copytree(b.training_config["checkpoint_dir"], tmp_path / "ckpt")
    c = _flux(_resumable_config(tmp_path))

    c.train(nnx.Rngs(1), save_model=False, stop_at=5)  # loads and trains nothing
    _assert_trees_equal(_trees(c), _trees(b))
    _assert_on_single_device(c.model, c.ema_model, c.train_state.optimizer)

    losses, _ = c.train(nnx.Rngs(1), save_model=False)
    assert c.train_state.step == 10 and np.isfinite(losses).all()
    _assert_on_single_device(c.model, c.ema_model, c.train_state.optimizer)


@requires_8_devices
def test_restore_intermediate_on_a_mesh(stopped_mesh_run):
    b = stopped_mesh_run
    c = _flux(dict(b.training_config), mesh=b.mesh, sharding_rule="fsdp")
    before, before_ema = sh.sharding_of(c.model), sh.sharding_of(c.ema_model)

    assert c.restore_intermediate() == 5
    _assert_same_placement(before, sh.sharding_of(c.model), c.model)
    _assert_same_placement(before_ema, sh.sharding_of(c.ema_model), c.ema_model)
    _assert_trees_equal(_model_weights(c), _model_weights(b))
    samples = c.sample(jax.random.PRNGKey(0), jnp.zeros((1, dim_cond, 2)), nsamples=8)
    assert samples.shape == (8, dim_obs, 2) and jnp.isfinite(samples).all()
