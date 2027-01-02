from copy import deepcopy
from dataclasses import asdict
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from isaacvision.pretrain.data.windows import Window
from isaacvision.pretrain.runtime.artifacts import digest

# The project checks reject skipped tests; collect these only with the training extra.
__test__ = find_spec("torch") is not None


@pytest.fixture(scope="module")
def torch():
    import torch

    return torch


@pytest.fixture(scope="module")
def learner():
    from isaacvision.pretrain.training import learner

    return learner


@pytest.fixture
def pair(torch):
    """Use the comparison report schema with small CPU tensors and no update."""

    def tensor(value):
        return torch.tensor(value, dtype=torch.float32)

    predictions = [[0, 1]]
    microbatch = {
        "hashes": {
            key: digest(key) for key in ("frames", "fields", "ids", "labels", "allowed", "previous")
        },
        "windows": [asdict(Window("synthetic.tiny", 0, 2))],
        "targets": 2,
        "predictions": predictions,
    }
    left = {
        "report": {
            "step": 1,
            "targets": 2,
            "lr": 0.003,
            "frozen": "frozen",
            "initial": "initial",
            "predictions": digest([predictions]),
            "microbatches": [microbatch],
            "loss": 0.5,
            "grad": 4.0,
            "change": 0.01,
        },
        "pre": {"weight": tensor([0.0, 4.0]), "bias": tensor([-0.5])},
        "post": {"weight": tensor([0.0, 1.0]), "bias": tensor([-0.125])},
        "state": {
            "weights": {"weight": tensor([8.0, 1.0]), "bias": tensor([-1.0])},
            "optimizer": {
                "param_groups": [{"params": [0, 1], "lr": 0.003}],
                "state": {
                    0: {
                        "step": tensor(1),
                        "exp_avg": tensor([0.0, 0.1]),
                        "exp_avg_sq": tensor([0.0, 0.2]),
                    },
                    1: {"step": tensor(1), "exp_avg": tensor([0.2]), "exp_avg_sq": tensor([0.3])},
                },
            },
            "random": {"torch": torch.tensor([1, 2, 3], dtype=torch.uint8)},
            "frozen": "frozen",
        },
    }
    return left, deepcopy(left)


def test_compare_updates_applies_absolute_and_relative_tolerances(learner, pair):
    left, right = pair
    right["report"]["loss"] += 2e-6
    # Use FP32-exact differences at these values, including relative-only matches.
    pre_delta, post_delta, weight_delta, adam_delta = 2**-16, 2**-21, 2**-18, 2**-24
    right["pre"]["weight"] += right["pre"]["weight"].new_tensor([post_delta, pre_delta])
    right["post"]["bias"] += post_delta
    right["state"]["weights"]["weight"][0] += weight_delta
    right["state"]["optimizer"]["state"][0]["exp_avg"][0] += adam_delta

    comparison = learner.compare_updates(left, right)
    assert comparison["raw_and_mask_equal"] and comparison["preprocessing_equal"]
    assert comparison["denominator"] == 2
    assert comparison["loss_abs"] == pytest.approx(2e-6)
    for key, worst, count, delta, atol, rtol in (
        ("gradients", "weight", 2, pre_delta, 1e-6, 1e-5),
        ("clipped", "bias", 2, post_delta, 1e-6, 1e-5),
        ("weights", "weight", 2, weight_delta, 1e-7, 1e-6),
        ("adam", "0.exp_avg", 6, adam_delta, 1e-7, 1e-6),
    ):
        row = comparison[key]
        assert (row["worst"], row["tensors"], row["atol"], row["rtol"]) == (
            worst,
            count,
            atol,
            rtol,
        )
        assert row["max_abs"] == delta


@pytest.mark.parametrize(
    "attribute, different",
    [
        ("step", 2),
        ("targets", 3),
        ("lr", 0.004),
        ("frozen", "changed buffers"),
        ("initial", "changed starting state"),
        ("predictions", "changed predicted labels"),
    ],
)
def test_compare_updates_requires_exact_report_identity(learner, pair, attribute, different):
    left, right = pair
    right["report"][attribute] = different
    with pytest.raises(ValueError, match=f"equivalence: {attribute} mismatch"):
        learner.compare_updates(left, right)


@pytest.mark.parametrize(
    "attribute, different",
    [
        ("hashes", None),
        ("windows", [asdict(Window("synthetic.tiny", 1, 3))]),
        ("targets", 1),
    ],
)
def test_compare_updates_rejects_missing_or_misaligned_input_evidence(
    learner, pair, attribute, different
):
    left, right = pair
    right["report"]["microbatches"][0][attribute] = different
    with pytest.raises(ValueError, match="input, label or legal mask mismatch"):
        learner.compare_updates(left, right)


@pytest.mark.parametrize("key", ["frames", "fields", "ids", "labels", "allowed", "previous"])
def test_compare_updates_binds_each_input_hash(learner, pair, key):
    left, right = pair
    right["report"]["microbatches"][0]["hashes"][key] = digest("different")
    with pytest.raises(ValueError, match="input, label or legal mask mismatch"):
        learner.compare_updates(left, right)


@pytest.mark.parametrize("key", ["frames", "fields", "ids", "labels", "allowed", "previous"])
def test_compare_updates_rejects_missing_hashes_even_when_both_sides_match(learner, pair, key):
    left, right = pair
    for update in (left, right):
        del update["report"]["microbatches"][0]["hashes"][key]
    with pytest.raises(ValueError, match="input, label or legal mask mismatch"):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_different_microbatch_counts(learner, pair):
    left, right = pair
    right["report"]["microbatches"].append(deepcopy(right["report"]["microbatches"][0]))
    with pytest.raises(ValueError, match="longer"):
        learner.compare_updates(left, right)


def test_compare_updates_requires_some_input_evidence_on_both_sides(learner, pair):
    left, right = pair
    for update in (left, right):
        update["report"]["microbatches"].clear()
    with pytest.raises(ValueError):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_matching_infinite_losses(learner, pair):
    for update in pair:
        update["report"]["loss"] = float("inf")
    with pytest.raises(ValueError, match="loss, gradient norm or update norm mismatch"):
        learner.compare_updates(*pair)


@pytest.mark.parametrize(
    "attribute, different", [("loss", 0.51), ("grad", float("inf")), ("change", float("nan"))]
)
def test_compare_updates_rejects_bad_scalar_evidence(learner, pair, attribute, different):
    left, right = pair
    right["report"][attribute] = different
    with pytest.raises(ValueError, match="loss, gradient norm or update norm mismatch"):
        learner.compare_updates(left, right)


@pytest.mark.parametrize("component", ["random", "grouping", "frozen"])
def test_compare_updates_requires_exact_restart_state_metadata(learner, pair, component):
    left, right = pair
    state = right["state"]
    if component == "random":
        state["random"]["torch"][0] += 1
    elif component == "grouping":
        state["optimizer"]["param_groups"][0]["params"].reverse()
    else:
        state["frozen"] = "changed buffers"
    with pytest.raises(ValueError, match="optimizer grouping, frozen or random state mismatch"):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_different_gradient_membership(learner, pair):
    left, right = pair
    del right["pre"]["bias"]
    with pytest.raises(ValueError, match="gradient membership differs"):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_clipped_gradient_shape_mismatch(learner, pair):
    left, right = pair
    right["post"]["weight"] = right["post"]["weight"].reshape(1, 2)
    with pytest.raises(ValueError, match=r"clipped\.weight type or shape differs"):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_master_weight_dtype_mismatch(learner, pair):
    left, right = pair
    right["state"]["weights"]["weight"] = right["state"]["weights"]["weight"].double()
    with pytest.raises(ValueError, match=r"master\.weight type or shape differs"):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_nonfinite_gradient_even_on_both_sides(learner, pair):
    left, right = pair
    for update in (left, right):
        update["pre"]["weight"][0] = float("inf")
    with pytest.raises(ValueError, match=r"gradient\.weight maximum difference nan"):
        learner.compare_updates(left, right)


def test_compare_updates_rejects_adam_moment_outside_its_tolerance(learner, pair):
    left, right = pair
    # This difference at zero would pass the looser gradient tolerance.
    right["state"]["optimizer"]["state"][0]["exp_avg"][0] = 5e-7
    with pytest.raises(ValueError, match=r"AdamW\.0\.exp_avg maximum difference"):
        learner.compare_updates(left, right)


@pytest.mark.parametrize(
    "fault, error",
    [
        ("missing state", "incomplete or extra AdamW parameter state"),
        ("step", "inconsistent master parameter or AdamW step"),
        ("shape", "wrong AdamW statistic dtype or shape"),
        ("dtype", "wrong AdamW statistic dtype or shape"),
        ("nonfinite", "nonfinite gradient, parameter delta or AdamW statistic"),
    ],
)
def test_adam_audit_rejects_invalid_statistics(torch, learner, fault, error):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW(model.parameters())
    state = {
        "step": torch.tensor(2.0),
        "exp_avg": torch.tensor([3.0, 4.0]),
        "exp_avg_sq": torch.tensor([0.0, 2.0]),
    }
    optimizer.state[model.weight] = state
    assert learner._moments(model, optimizer, 2) == {
        "weight.exp_avg": 5.0,
        "weight.exp_avg_sq": 2.0,
    }

    if fault == "missing state":
        optimizer.state.clear()
    elif fault == "step":
        state["step"].fill_(1)
    elif fault == "shape":
        state["exp_avg"] = state["exp_avg"].reshape(1, 2)
    elif fault == "dtype":
        state["exp_avg"] = state["exp_avg"].double()
    else:
        state["exp_avg_sq"][0] = float("nan")
    error_type = FloatingPointError if fault == "nonfinite" else ValueError
    with pytest.raises(error_type, match=error):
        learner._moments(model, optimizer, 2)


@pytest.mark.parametrize("verify", [False, True])
def test_each_update_audits_moments_once_after_adam(torch, learner, monkeypatch, verify):
    model = torch.nn.Module()
    model.action = torch.nn.Linear(2, 1, bias=False)
    model.register_buffer("layout", torch.tensor([True]), persistent=False)
    optimizer = torch.optim.AdamW(model.parameters())
    settings = SimpleNamespace(warmup=0.1, end_fraction=0.1, learning_rate=0.003, clip_norm=1.0)
    windows = (Window("synthetic.tiny", 0, 2),)
    audits = []
    debits = []
    moments = learner._moments
    reads = []
    buffers = model.named_buffers

    def named_buffers(*args, **kwargs):
        reads.append(len(debits))
        return buffers(*args, **kwargs)

    def fake_microbatches(*args, **kwargs):
        loss = model.action(torch.ones(1, 2)).sum()
        loss.backward()
        return {"microbatches": [], "loss": loss.item()}

    def audit(model, optimizer, step):
        audits.append(step)
        return moments(model, optimizer, step)

    monkeypatch.setattr(learner, "_microbatches", fake_microbatches)
    monkeypatch.setattr(model, "named_buffers", named_buffers)
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(learner, "_moments", audit)
    monkeypatch.setattr(learner.Meter, "device", learner.Meter.host)
    for name in (
        "reset_peak_memory_stats",
        "memory_allocated",
        "max_memory_allocated",
        "max_memory_reserved",
        "synchronize",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)

    def update(step):
        return learner.update(
            model,
            optimizer,
            settings,
            None,
            None,
            {},
            windows,
            scope="synthetic",
            step=step,
            guard=lambda: None,
            debit=debits.append,
            verify=verify,
        )["report"]

    first = update(1)
    assert first["moment_norms"]["action.weight.exp_avg"] > 0
    assert first["gradient_by_module"]["action"]["nonzero"] == 1
    assert first["delta_by_module"]["action"]["nonzero"] == 1
    with pytest.raises(ValueError, match="initial optimizer state is not empty"):
        update(1)
    with pytest.raises(ValueError, match="AdamW step"):
        update(3)
    assert update(2)["optimizer_step"] == 2
    assert audits == debits == [1, 2]
    assert reads == [0, 1, 1, 2]

    def change_buffer(*args, **kwargs):
        model.layout.logical_not_()
        return fake_microbatches(*args, **kwargs)

    monkeypatch.setattr(learner, "_microbatches", change_buffer)
    with pytest.raises(ValueError, match="frozen buffer change"):
        update(3)
