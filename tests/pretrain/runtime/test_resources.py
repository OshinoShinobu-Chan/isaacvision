"""Tests for bounded system-resource sampling and budget enforcement."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from isaacvision.pretrain.runtime import resources


def _settings(**overrides):
    values = dict(memory_gib=12, disk_gib=2, pool_frames=776, producers=2, preview_width=320)
    values.update(overrides)
    return SimpleNamespace(**values)


def _sample(**overrides):
    result = dict(
        at_ns=1,
        available=20 * resources._GIB,
        swap_used=0,
        shm_free=2 * resources._GIB,
        shm_used=0,
        disk_bytes=0,
        disk_free=10 * resources._GIB,
        cpu_idle=100,
        cpu_total=200,
        gpu_percent=None,
        sm_mhz=None,
        power_w=None,
        temperature_c=None,
        bandwidth_percent=None,
        memory_psi={"some": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 0}},
    )
    result.update(overrides)
    return result


def test_metrics_cpu_gpu_and_memory_accounting():
    initial = _sample(available=20 * resources._GIB)
    previous = _sample(cpu_idle=200, cpu_total=400)
    current = _sample(
        available=17 * resources._GIB,
        cpu_idle=250,
        cpu_total=500,
        gpu_percent=37.0,
        disk_bytes=resources._GIB,
    )
    assert resources.metrics(initial, previous, current) == {
        "cpu_percent": 50.0,
        "gpu_percent": 37.0,
        "memory_gib": 3.0,
        "disk_gib": 1.0,
        "memory_free_gib": 17.0,
    }
    assert resources.metrics(initial, current, current)["cpu_percent"] is None


def test_enforce_preflight_and_runtime_boundaries():
    settings = _settings()
    initial = _sample()
    current = _sample(
        available=8 * resources._GIB + 1,
        shm_free=64 * resources._MIB,
        disk_free=256 * resources._MIB,
    )
    resources.enforce(settings, initial, current)
    with pytest.raises(RuntimeError, match="preflight system available"):
        resources.enforce(settings, initial, current, preflight=True)
    preflight = _sample(
        available=20 * resources._GIB,
        shm_free=3 * resources._GIB,
        disk_free=4 * resources._GIB,
    )
    resources.enforce(settings, preflight, preflight, preflight=True)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"available": 8 * resources._GIB - 1}, "8 GiB"),
        ({"available": 18 * resources._GIB}, "memory budget"),
        ({"swap_used": 1}, "swap usage increased"),
        ({"disk_bytes": 2 * resources._GIB}, "disk budget"),
        ({"shm_free": 64 * resources._MIB - 1}, "64 MiB"),
        ({"disk_free": 256 * resources._MIB - 1}, "256 MiB"),
    ],
)
def test_enforce_rejects_runtime_limits(updates, message):
    initial = _sample(available=30 * resources._GIB) if message == "memory budget" else _sample()
    with pytest.raises(RuntimeError, match=message):
        resources.enforce(_settings(), initial, _sample(**updates))


def test_enforce_preflight_storage_thresholds():
    settings = _settings()
    initial = _sample()
    with pytest.raises(RuntimeError, match="frame pool"):
        resources.enforce(settings, initial, _sample(shm_free=1), preflight=True)
    with pytest.raises(RuntimeError, match="disk budget plus 1 GiB"):
        resources.enforce(
            settings, initial, _sample(disk_free=3 * resources._GIB - 1), preflight=True
        )


def test_artifact_bytes_counts_hardlinks_once_and_tolerates_disappearing_file(
    tmp_path, monkeypatch
):
    root = tmp_path / "root"
    models = tmp_path / "models"
    root.mkdir()
    models.mkdir()
    blob = root / "published"
    blob.write_bytes(b"x" * 19)
    (models / "atomic-link").hardlink_to(blob)
    disappearing = root / "gone"
    disappearing.write_bytes(b"temporary")
    original_stat = resources.os.scandir

    class Iterator:
        def __init__(self, path):
            self._iterator = original_stat(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self._iterator.close()

        def __iter__(self):
            for entry in self._iterator:
                if entry.name == "gone":
                    disappearing.unlink(missing_ok=True)
                yield entry

    monkeypatch.setattr(resources.os, "scandir", lambda path: Iterator(path))
    assert resources._artifact_bytes((root, models)) == 19


def test_artifact_bytes_rejects_symlinks(tmp_path):
    root = tmp_path / "root"
    models = tmp_path / "models"
    root.mkdir()
    models.mkdir()
    (root / "bad").symlink_to(models, target_is_directory=True)
    with pytest.raises(RuntimeError, match="symbolic link"):
        resources._artifact_bytes((root, models))


def test_snapshot_reads_system_and_returns_json_types(tmp_path, monkeypatch):
    root = tmp_path / "root"
    models = tmp_path / "models"
    root.mkdir()
    models.mkdir()
    (root / "artifact").write_bytes(b"abc")
    sources = {
        "meminfo": "MemAvailable: 123 kB\nSwapTotal: 9 kB\nSwapFree: 4 kB\n",
        "memory": "some avg10=0.10 avg60=0.20 avg300=0.30 total=4\n",
        "stat": "cpu 7 0 4 10 1\n",
    }
    monkeypatch.setattr(resources, "_read_text", lambda path: sources[path.name])
    monkeypatch.setattr(resources, "_directory_free", lambda _path: 987)
    monkeypatch.setattr(
        resources.os,
        "statvfs",
        lambda _path: SimpleNamespace(f_blocks=100, f_bavail=60, f_frsize=10),
    )
    result = resources.snapshot(root, models)
    assert result["disk_bytes"] == 3
    assert result["disk_free"] == 987
    assert result["available"] == 123 * 1024
    assert result["swap_used"] == 5 * 1024
    assert result["shm_free"] == 600
    assert result["cpu_idle"] == 11
    assert result["cpu_total"] == 22
    assert result["memory_psi"] == {"some": {"avg10": 0.1, "avg60": 0.2, "avg300": 0.3, "total": 4}}
    assert all(
        value is None
        for key, value in result.items()
        if key in {"gpu_percent", "sm_mhz", "power_w", "temperature_c", "bandwidth_percent"}
    )


def test_gpu_query_is_single_bounded_and_na_fields_are_none(monkeypatch):
    seen = []

    def run(args, **kwargs):
        seen.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, "55, 1200, N/A, 62, 8\n", "")

    monkeypatch.setattr(resources.subprocess, "run", run)
    assert resources._gpu() == (55.0, 1200.0, None, 62.0, 8.0)
    assert len(seen) == 1
    assert seen[0][1]["timeout"] <= 2
    assert any("utilization.memory" in arg for arg in seen[0][0])


def test_gpu_query_failure_returns_none(monkeypatch):
    monkeypatch.setattr(
        resources.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired("nvidia-smi", 2)),
    )
    assert resources._gpu() == (None,) * 5


def test_gpu_query_disregards_invalid_external_readings(monkeypatch):
    monkeypatch.setattr(
        resources.subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, "101, inf, -1, NaN, 55\n", ""),
    )
    assert resources._gpu() == (None, None, None, None, 55.0)


@pytest.mark.parametrize(
    ("reader", "text", "message"),
    [
        (resources._cpu, "", "malformed aggregate CPU"),
        (resources._cpu, "cpu 1 0 2 -3\n", "negative CPU"),
        (
            resources._meminfo,
            "MemAvailable: 123 kB\nSwapTotal: 9 kB\nSwapFree: 10 kB\n",
            "free swap exceeds",
        ),
        (
            resources._meminfo,
            "MemAvailable: 123 kB\nMemAvailable: 9 kB\n",
            "duplicate MemAvailable",
        ),
        (
            resources._pressure,
            "some avg10=nan avg60=0.1 avg300=0.1 total=4\n",
            "malformed PSI",
        ),
        (
            resources._pressure,
            "some avg10=0.1 avg60=0.1 avg300=0.1 total=-4\n",
            "malformed PSI",
        ),
        (
            resources._pressure,
            "some avg10=0.1 avg60=0.1 avg300=0.1 total=4 total=5\n",
            "malformed PSI",
        ),
    ],
)
def test_invalid_kernel_resource_data_is_rejected_at_its_source(monkeypatch, reader, text, message):
    monkeypatch.setattr(resources, "_read_text", lambda path: text)
    with pytest.raises(RuntimeError, match=message):
        reader()


def test_system_read_failure_is_explicit(monkeypatch):
    monkeypatch.setattr(
        resources.Path,
        "read_text",
        lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError("denied")),
    )
    with pytest.raises(RuntimeError, match="cannot read system resource source"):
        resources._meminfo()
