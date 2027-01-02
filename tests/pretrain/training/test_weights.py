import random
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

from isaacvision.models.worldtoken import spec

# The project checks reject skipped tests; collect these only with the training extra.
__test__ = find_spec("torch") is not None

RUN = "a" * 20


@pytest.fixture(scope="module")
def torch():
    import torch

    return torch


@pytest.fixture(scope="module")
def weights():
    from isaacvision.pretrain.training import weights

    return weights


def test_configure_rejects_emulated_bf16_before_initialization(monkeypatch, weights):
    # Emulation is enabled by default in the registered PyTorch version.
    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda including_emulation=True: including_emulation,
    )
    runtime = SimpleNamespace(
        cuda=cuda,
        set_num_threads=lambda n: None,
        use_deterministic_algorithms=lambda flag: None,
        set_float32_matmul_precision=lambda level: None,
        backends=SimpleNamespace(cudnn=SimpleNamespace()),
    )
    monkeypatch.setattr(weights, "torch", runtime)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    settings = SimpleNamespace(cpu_threads=1, device="cuda")
    with pytest.raises(RuntimeError, match="native BF16"):
        weights.configure(settings, training=True)


@pytest.fixture
def make_model(torch, monkeypatch):
    # Keep the real inventory check, substituting only the architecture it expects.
    monkeypatch.setattr(spec, "trainable_shapes", lambda: {"action.weight": (1, 2)})
    monkeypatch.setattr(spec, "MATRICES", {"action": 2})

    def make(value=(1.25, -2.5), *, slots=4):
        model = torch.nn.Module()
        model.slots = slots
        model.action = torch.nn.Module()
        model.action.weight = torch.nn.Parameter(torch.tensor([value], dtype=torch.float32))
        model.register_buffer("layout", torch.tensor([True, False]), persistent=False)
        return model

    return make


@pytest.fixture
def rng(torch, weights, monkeypatch):
    # Exercise the actual RNG snapshot/restore with a CPU generator at the CUDA boundary.
    fake_cuda = torch.Generator(device="cpu").manual_seed(123)
    monkeypatch.setattr(torch.cuda, "get_rng_state", fake_cuda.get_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", fake_cuda.set_state)
    original = weights.random_state()
    np.random.seed(349)
    np.random.standard_normal()  # Leave a cached Gaussian in the saved state.

    def draw():
        return (
            random.random(),
            np.random.standard_normal(),
            torch.rand(1).item(),
            torch.rand(1, generator=fake_cuda).item(),
        )

    try:
        yield draw
    finally:
        weights.restore_random(original)


def _optimizer(torch, model, *, lr=0.003, step=2):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False, fused=False)
    parameter = model.action.weight
    optimizer.state[parameter] = {
        "step": torch.tensor(float(step), dtype=torch.float32),
        "exp_avg": torch.full_like(parameter, 0.25),
        "exp_avg_sq": torch.full_like(parameter, 0.125),
    }
    return optimizer


def test_optimizer_construction_uses_the_callers_validated_model(weights, make_model):
    model = make_model()
    settings = SimpleNamespace(
        warmup=0.1,
        end_fraction=0.1,
        learning_rate=0.003,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.01,
    )
    optimizer = weights.optimizer_for(model, settings)
    assert optimizer.param_groups[0]["params"] == [model.action.weight]


def test_restart_round_trip_restores_optimizer_gradients_and_rng(
    torch, weights, make_model, tmp_path, rng
):
    model = make_model()
    optimizer = _optimizer(torch, model)
    registration = {"run": RUN, "schedule": "registered", "quotas": [8, 8]}
    cursor = {"cursor": {"step": 2}, "next": ["train.tiny"]}
    expected = weights.training_state(model, optimizer)
    path = tmp_path / "restart.pt"

    receipt = weights.save_restart(path, model, optimizer, registration, cursor)
    for component in ("weights", "optimizer", "random"):
        assert receipt[component] == weights.fingerprint(expected[component])
    assert receipt["frozen"] == expected["frozen"]
    assert receipt["values"] == weights.fingerprint(
        {"registration": registration, "cursor": cursor, "state": expected}
    )
    assert weights.fingerprint(weights.training_state(model, optimizer)) == weights.fingerprint(
        expected
    )
    next_random = rng()
    rng()
    assert all(
        weights.fingerprint(value) != weights.fingerprint(expected["random"][name])
        for name, value in weights.random_state().items()
    )

    recovered = make_model((0.0, 0.0))
    recovered.action.weight.grad = torch.ones_like(recovered.action.weight)
    recovered_optimizer = _optimizer(torch, recovered, lr=0.2, step=9)
    assert (
        weights.load_restart(path, receipt, recovered, recovered_optimizer, registration, cursor)
        >= 0
    )

    assert recovered.action.weight.grad is None
    assert recovered_optimizer.param_groups[0]["lr"] == 0.003
    assert recovered_optimizer.state[recovered.action.weight]["step"].item() == 2
    assert weights.fingerprint(weights.training_state(recovered, recovered_optimizer)) == (
        weights.fingerprint(expected)
    )
    assert rng() == next_random


@pytest.mark.parametrize(
    "tamper", ["registration", "cursor", "weights", "optimizer", "random", "frozen"]
)
def test_restart_refuses_different_registration_cursor_or_component(
    torch, weights, make_model, tmp_path, rng, tamper
):
    model = make_model()
    optimizer = _optimizer(torch, model)
    registration = {"run": RUN, "quotas": [8, 8]}
    cursor = {"cursor": {"step": 2}, "next": ["train.tiny"]}
    path = tmp_path / "restart.pt"
    receipt = weights.save_restart(path, model, optimizer, registration, cursor)
    if tamper == "registration":
        registration["quotas"][0] = 7
    elif tamper == "cursor":
        cursor["next"][0] = "train.other"
    else:
        receipt[tamper] = "0" * 64
    error = (
        "wrong restart owner, schedule, quotas or committed cursor"
        if tamper in ("registration", "cursor")
        else "checkpoint component changed"
    )

    recovered = make_model((0.0, 0.0))
    recovered.action.weight.grad = torch.ones_like(recovered.action.weight)
    recovered_optimizer = _optimizer(torch, recovered, lr=0.2, step=9)
    before = weights.fingerprint(weights.training_state(recovered, recovered_optimizer))
    with pytest.raises(ValueError, match=error):
        weights.load_restart(path, receipt, recovered, recovered_optimizer, registration, cursor)
    assert weights.fingerprint(weights.training_state(recovered, recovered_optimizer)) == before
    torch.testing.assert_close(recovered.action.weight.grad, torch.ones((1, 2)))


def test_restore_discards_moments_when_snapshot_has_no_optimizer_state(
    torch, weights, make_model, rng
):
    model = make_model()
    optimizer = _optimizer(torch, model)
    optimizer.state.clear()
    initial = weights.training_state(model, optimizer)
    assert initial["optimizer"]["state"] == {}

    restored = _optimizer(torch, model, lr=0.2)
    model.action.weight.grad = torch.ones_like(model.action.weight)
    weights.restore_training(model, restored, initial)
    assert dict(restored.state) == {}
    assert restored.param_groups[0]["lr"] == initial["optimizer"]["param_groups"][0]["lr"]
    assert model.action.weight.grad is None


def test_restore_rejects_a_different_nonpersistent_buffer(torch, weights, make_model, rng):
    model = make_model()
    optimizer = _optimizer(torch, model)
    state = weights.training_state(model, optimizer)
    model.layout.logical_not_()
    assert weights.buffer_digest(model) != state["frozen"]

    with pytest.raises(ValueError, match="frozen buffers"):
        weights.restore_training(model, optimizer, state)


def test_restore_reads_back_device_weights_once(weights, make_model, rng, monkeypatch, torch):
    source = make_model()
    state = weights.training_state(source, _optimizer(torch, source))
    recovered = make_model((0.0, 0.0))
    state_dict = recovered.state_dict
    reads = 0

    def read():
        nonlocal reads
        reads += 1
        return state_dict()

    monkeypatch.setattr(recovered, "state_dict", read)
    weights.restore_training(recovered, _optimizer(torch, recovered), state)
    assert reads == 1
    torch.testing.assert_close(recovered.action.weight, source.action.weight)


def test_restart_reuses_each_checked_component_for_device_readback(
    weights, make_model, rng, monkeypatch, torch, tmp_path
):
    from isaacvision.models.worldtoken import weights as snapshots

    source = make_model()
    path = tmp_path / "checked.pt"
    registration, cursor = {"run": RUN}, {"step": 2}
    receipt = weights.save_restart(path, source, _optimizer(torch, source), registration, cursor)
    recovered = make_model((0.0, 0.0))
    fingerprint = weights.fingerprint
    inputs = {receipt[key]: [] for key in ("weights", "random", "optimizer")}

    def inspect(value):
        signature = fingerprint(value)
        if signature in inputs:
            inputs[signature].append(value)
        return signature

    monkeypatch.setattr(weights, "fingerprint", inspect)
    monkeypatch.setattr(snapshots, "fingerprint", inspect)
    weights.load_restart(
        path, receipt, recovered, _optimizer(torch, recovered), registration, cursor
    )
    for calls in inputs.values():
        assert len(calls) == 2
        assert calls[0] is not calls[1]


@pytest.mark.parametrize("component", ["optimizer", "random"])
def test_restore_detects_inexact_optimizer_and_rng(
    component, weights, make_model, rng, monkeypatch, torch
):
    source = make_model()
    state = weights.training_state(source, _optimizer(torch, source))
    recovered = make_model((0.0, 0.0))
    optimizer = _optimizer(torch, recovered, lr=0.2)
    if component == "optimizer":
        monkeypatch.setattr(optimizer, "load_state_dict", lambda state: None)
    else:
        rng()
        monkeypatch.setattr(weights, "restore_random", lambda state: None)

    with pytest.raises(ValueError, match="inexact optimizer, frozen buffers or random state"):
        weights.restore_training(recovered, optimizer, state)


@pytest.mark.parametrize("cursor", [{"step": 3}, {"cursor": {"step": 3}}])
def test_restart_rejects_optimizer_step_out_of_sync_with_its_cursor(
    cursor, weights, make_model, rng, tmp_path, torch
):
    model = make_model()
    optimizer = _optimizer(torch, model, step=2)
    registration = {"run": RUN}
    path = tmp_path / "restart.pt"
    receipt = weights.save_restart(path, model, optimizer, registration, cursor)

    with pytest.raises(ValueError, match="AdamW step"):
        weights.load_restart(path, receipt, model, optimizer, registration, cursor)


def test_restart_audits_moments_restored_from_a_matching_receipt(
    weights, make_model, rng, tmp_path, torch
):
    model = make_model()
    optimizer = _optimizer(torch, model)
    optimizer.state[model.action.weight]["exp_avg"][0, 0] = float("inf")
    registration, cursor = {"run": RUN}, {"step": 2}
    path = tmp_path / "restart.pt"
    receipt = weights.save_restart(path, model, optimizer, registration, cursor)

    with pytest.raises(FloatingPointError, match="nonfinite .* AdamW statistic"):
        weights.load_restart(path, receipt, model, optimizer, registration, cursor)


def test_restart_audits_nonfinite_weights_before_installing_a_matching_checkpoint(
    weights, make_model, rng, tmp_path, torch
):
    source = make_model((float("nan"), 2.0))
    path = tmp_path / "invalid.pt"
    registration, cursor = {"run": RUN}, {"step": 2}
    receipt = weights.save_restart(path, source, _optimizer(torch, source), registration, cursor)
    recovered = make_model()
    optimizer = _optimizer(torch, recovered)
    before = weights.fingerprint(weights.training_state(recovered, optimizer))
    with pytest.raises(ValueError, match="nonfinite weights"):
        weights.load_restart(path, receipt, recovered, optimizer, registration, cursor)
    assert weights.fingerprint(weights.training_state(recovered, optimizer)) == before
