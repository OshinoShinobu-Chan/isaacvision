from hashlib import sha256
from importlib.util import find_spec
from stat import S_IMODE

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
    from isaacvision.models.worldtoken import weights

    return weights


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


def test_cpu_snapshot_is_detached_and_independent_of_nested_source(torch, weights):
    parameter = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    source = {"weights": [parameter.T], "cursor": (2, {"next": 3})}
    snapshot = weights.cpu_copy(source)
    tensor = snapshot["weights"][0]
    before = weights.fingerprint(snapshot)

    assert tensor.device.type == "cpu"
    assert not tensor.requires_grad
    with torch.no_grad():
        parameter.fill_(-1.0)
    source["cursor"][1]["next"] = 4

    torch.testing.assert_close(tensor, torch.tensor([[1.0, 3.0], [2.0, 4.0]]))
    assert snapshot["cursor"] == (2, {"next": 3})
    assert weights.fingerprint(snapshot) == before
    tensor.zero_()
    torch.testing.assert_close(parameter, torch.full((2, 2), -1.0))


def test_fingerprint_uses_logical_tensor_bytes_and_exact_structure(torch, weights):
    values = torch.arange(4, dtype=torch.uint8).reshape(2, 2).T
    original = {"weights": values, "metadata": (2,)}
    expected = weights.fingerprint(original)

    assert not values.is_contiguous()
    assert weights.fingerprint({"metadata": (2,), "weights": values.contiguous()}) == expected
    for change in (
        {"weights": values.reshape(4)},
        {"weights": values.contiguous().view(torch.int8)},
        {"weights": values + 1},
        {"metadata": [2]},
        {"metadata": (3,)},
    ):
        assert weights.fingerprint({**original, **change}) != expected
    assert weights.fingerprint(torch.tensor(0.0)) != weights.fingerprint(torch.tensor(-0.0))


def test_actor_export_is_an_independent_inference_only_snapshot(
    torch, weights, make_model, tmp_path
):
    source = make_model()
    before = weights.fingerprint(weights.cpu_copy(source.state_dict()))
    source.action.weight.grad = torch.ones_like(source.action.weight)
    frozen = weights.buffer_digest(source)

    receipt = weights.export_actor(tmp_path, source, RUN, 0)
    path = tmp_path / "00.pt"
    assert receipt["step"] == 0
    assert receipt["parameters"] == before
    assert receipt["bytes"] == path.stat().st_size
    assert receipt["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert S_IMODE(path.stat().st_mode) & 0o077 == 0
    assert weights.fingerprint(weights.cpu_copy(source.state_dict())) == before
    assert weights.buffer_digest(source) == frozen
    assert source.training and source.action.weight.requires_grad
    torch.testing.assert_close(source.action.weight.grad, torch.ones((1, 2)))

    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload.keys() == {"identity", "weights"}
    assert payload["identity"]["run"] == RUN
    assert payload["identity"]["slots"] == 4
    assert payload["weights"].keys() == {"action.weight"}

    with torch.no_grad():
        source.action.weight.fill_(99)
    with pytest.raises(FileExistsError):
        weights.export_actor(tmp_path, source, RUN, 0)
    assert sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
    assert set(tmp_path.iterdir()) == {path}

    actor = make_model((0.0, 0.0)).eval().requires_grad_(False)
    assert weights.load_actor(tmp_path, receipt, actor, RUN) >= 0
    torch.testing.assert_close(actor.action.weight, torch.tensor([[1.25, -2.5]]))
    assert not actor.training and not actor.action.weight.requires_grad
    assert weights.buffer_digest(actor) == frozen


@pytest.mark.parametrize("run, step", [("bad-run", 0), (RUN, True), (RUN, -1), (RUN, 65)])
def test_actor_rejects_invalid_snapshot_identity(weights, make_model, tmp_path, run, step):
    with pytest.raises(ValueError, match="invalid snapshot identity"):
        weights.load_actor(tmp_path, {"step": step}, make_model(), run)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "tamper, error",
    [
        ("run", "wrong actor version"),
        ("slots", "wrong actor version"),
        ("parameter receipt", "wrong actor version"),
        ("byte checksum", "weight file checksum mismatch"),
        ("decoded values", "weight values or metadata changed"),
        ("permissions", "unauthorized or oversized weights"),
    ],
)
def test_actor_rejects_tampering_before_loading_weights(
    torch, weights, make_model, tmp_path, tamper, error
):
    receipt = weights.export_actor(tmp_path, make_model(), RUN, 2)
    path = tmp_path / "02.pt"
    actor = make_model((0.0, 0.0), slots=5 if tamper == "slots" else 4)
    run = "b" * 20 if tamper == "run" else RUN
    if tamper == "parameter receipt":
        receipt["parameters"] = "0" * 64
    elif tamper == "byte checksum":
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    elif tamper == "decoded values":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        payload["weights"]["action.weight"].add_(1)
        torch.save(payload, path)
        receipt.update(bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())
    elif tamper == "permissions":
        path.chmod(0o644)

    with pytest.raises(ValueError, match=error):
        weights.load_actor(tmp_path, receipt, actor, run)
    torch.testing.assert_close(actor.action.weight, torch.zeros((1, 2)))


def test_actor_is_not_published_if_readback_differs(
    torch, weights, make_model, tmp_path, monkeypatch
):
    load = torch.load

    def corrupt_readback(stream, *, map_location, weights_only):
        assert (map_location, weights_only) == ("cpu", True)
        payload = load(stream, map_location=map_location, weights_only=weights_only)
        payload["weights"]["action.weight"].zero_()
        return payload

    monkeypatch.setattr(torch, "load", corrupt_readback)
    with pytest.raises(ValueError, match="weight values or metadata changed"):
        weights.export_actor(tmp_path, make_model(), RUN, 2)
    assert list(tmp_path.iterdir()) == []


def test_export_hashes_one_private_file_and_checks_the_reopened_payload(
    weights, make_model, tmp_path, monkeypatch
):
    digests = []
    real_digest = weights.file_digest

    def inspect(stream, algorithm):
        result = real_digest(stream, algorithm)
        digests.append(result.hexdigest())
        return result

    monkeypatch.setattr(weights, "file_digest", inspect)
    receipt = weights.export_actor(tmp_path, make_model(), RUN, 2)
    assert digests == [receipt["sha256"]] == [sha256((tmp_path / "02.pt").read_bytes()).hexdigest()]


def test_oversized_snapshot_is_not_read_or_published(weights, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("oversized snapshot reached checksum or decoding")

    monkeypatch.setattr(weights, "file_digest", unexpected)
    with pytest.raises(ValueError, match="oversized"):
        weights.save_snapshot(tmp_path / "large.pt", {"step": 1}, 1)
    assert not list(tmp_path.iterdir())


def test_actor_compares_the_host_snapshot_once_and_checks_the_device_copy(
    weights, make_model, tmp_path, monkeypatch
):
    source = make_model()
    receipt = weights.export_actor(tmp_path, source, RUN, 2)
    actor = make_model((0.0, 0.0))
    inputs = []
    fingerprint = weights.fingerprint

    def inspect(value):
        if isinstance(value, dict) and value.keys() == {"action.weight"}:
            inputs.append(value)
        return fingerprint(value)

    monkeypatch.setattr(weights, "fingerprint", inspect)
    weights.load_actor(tmp_path, receipt, actor, RUN)
    assert len(inputs) == 2
    assert inputs[0]["action.weight"].data_ptr() != inputs[1]["action.weight"].data_ptr()
    assert all(fingerprint(value) == receipt["parameters"] for value in inputs)


@pytest.mark.parametrize(
    "invalid, error",
    [
        ([[1.0], [2.0]], "unexpected N1 parameter names or shapes"),
        ([[1, 2]], "invalid checkpoint dtype"),
        ([[0.0, float("nan")]], "nonfinite weights"),
    ],
)
def test_checkpoint_rejects_invalid_parameter_shape_dtype_or_values(
    torch, weights, make_model, tmp_path, invalid, error
):
    source = make_model()
    source.action.weight = torch.nn.Parameter(torch.tensor(invalid), requires_grad=False)
    receipt = weights.export_actor(tmp_path, source, RUN, 2)
    model = make_model()
    before = model.action.weight.detach().clone()
    with pytest.raises(ValueError, match=error):
        weights.load_actor(tmp_path, receipt, model, RUN)
    torch.testing.assert_close(model.action.weight, before)


def test_checkpoint_rejects_inexact_device_parameters(torch, weights, make_model, tmp_path):
    model = make_model()
    receipt = weights.export_actor(tmp_path, model, RUN, 2)

    def corrupt_load(model, incompatible_keys):
        with torch.no_grad():
            model.action.weight[0, 0] += 1

    model.register_load_state_dict_post_hook(corrupt_load)
    with pytest.raises(ValueError, match="device parameter reload mismatch"):
        weights.load_actor(tmp_path, receipt, model, RUN)
