"""Offline tests of the spawned benchmark runner with a fake RGB environment."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns
import unittest
from unittest.mock import patch

from isaacvision.benchmark import sweep
from isaacvision.throughput import RoundRunner, _Resources


class _FakeEnv:
    def __init__(self, mode, scratch):
        self.instance = f"{os.getpid():032x}"
        index = int(scratch.name)
        self.isolation = {"display": ":1" if mode == "duplicate" else f":{index}",
                          "port": 9000 + index, "prefix": f"prefix-{index}"}
        self.mode, self.scratch = mode, scratch
        self.reset_count, self.step_count = 0, 0
        self.rgb = b"fake RGB"

    def _log(self, name, value):
        with (self.scratch / "events").open("a") as stream:
            stream.write(f"{name} {value} {monotonic_ns()}\n")

    def reset(self, *, seed):
        self.reset_count += 1
        self._log("reset", seed)
        return self.rgb, {"instance": self.instance}

    def step(self, action):
        self.step_count += 1
        self._log("step", action)
        if self.mode == "hang":
            proc = subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"],
                                    start_new_session=True)
            (self.scratch / "child").write_text(str(proc.pid))
            proc.wait()
        if self.mode == "memory":
            raise MemoryError("fake allocation failure")
        if self.mode == "fault" and self.scratch.name == "1":
            return self.rgb, 0, False, True, dict(
                instance=self.instance, paired=False, valid=False, reason="foreign or stale step")
        if self.mode == "death" and self.step_count == 2:
            return self.rgb, 0, True, False, dict(
                instance=self.instance, paired=False, valid=False, reason="death")
        return bytes(self.rgb), 0, False, False, dict(instance=self.instance, paired=True, valid=True)


@contextmanager
def _fake_game(*, wine, scratch, control, verified, recorder, probe, startup_timeout, timeout):
    if (control, verified, recorder, probe, timeout) != ("mod", (0, 8), None, False, 30):
        raise AssertionError("benchmark must only sample verified masks without recording")
    if startup_timeout < 150:
        raise AssertionError("large cohorts need sufficient Wine startup time")
    env = _FakeEnv(wine, scratch)
    env._log("open", os.getpid())
    yield env


class _ThroughputTests(unittest.TestCase):
    def test_spawns_synchronizes_and_reuses_workers(self):
        with RoundRunner("ok", (0, 8), 2**32 - 1, 3, warmup=2, opener=_fake_game) as runner:
            baseline = runner(1)
            first = runner(2)
            second = runner(2)
            self.assertIsNone(baseline["issue"], baseline)
            self.assertIsNone(first["issue"], first)
            self.assertIsNone(second["issue"], second)
            self.assertEqual(baseline["workers"][0]["pid"], first["workers"][0]["pid"])
            self.assertEqual([a["pid"] for a in first["workers"]], [a["pid"] for a in second["workers"]])
            self.assertEqual([a["seed"] for a in first["workers"]], [2**32 - 1, 1])
            self.assertEqual(len({a["seed_text"] for a in first["workers"]}), 2)
            self.assertEqual(len({a["first_rgb_crc32"] for a in first["workers"]}), 1)
            self.assertEqual(len({a["isolation"]["prefix"] for a in first["workers"]}), 2)
            self.assertEqual(len({a["pid"] for a in first["workers"]} | {os.getpid()}), 3)
            self.assertIsNotNone(first["startup_resources"])
            self.assertIsNone(second["startup_resources"])
            self.assertIn("cpu_periods", second["resources"])
            for trial in (first, second):
                for stats in trial["workers"]:
                    self.assertEqual([stats[key] for key in ("attempts", "paired", "valid", "failures")],
                                     [3, 3, 3, 0])
                    self.assertGreaterEqual(trial["wall_ns"], stats["reset_ns"] + stats["step_ns"])
                    self.assertGreater(stats["wait_ns"], 0)
            root = Path(runner._root.name)
            events = [[line.split() for line in (root / str(i) / "events").read_text().splitlines()]
                      for i in range(2)]
            self.assertEqual(len(events[0]), len(events[1]) + 7)
            events[0] = events[0][:1] + events[0][8:]
            for history in events:
                self.assertEqual([entry[0] for entry in history],
                                 ["open"] + ["reset", "step", "step", "reset", "step", "step", "step"] * 2)
                self.assertEqual([entry[1] for entry in history[5:8]],
                                 [entry[1] for entry in history[12:15]])
            self.assertLess(max(int(history[3][2]) for history in events),
                            min(int(history[4][2]) for history in events))
            third = runner(1)
            self.assertIsNone(third["issue"], third)
            self.assertTrue(root.exists())
            self.assertFalse((root / "1").exists())
            self.assertIsNone(third["startup_resources"])
            self.assertEqual(third["workers"][0]["pid"], first["workers"][0]["pid"])
            self.assertFalse(Path(f"/proc/{first['workers'][1]['pid']}").exists())
            increased = runner(2)
            self.assertIsNone(increased["issue"], increased)
            self.assertEqual(increased["workers"][0]["pid"], first["workers"][0]["pid"])
            self.assertNotEqual(increased["workers"][1]["pid"], first["workers"][1]["pid"])
        self.assertFalse(root.exists())
        self.assertFalse(Path(f"/proc/{third['workers'][0]['pid']}").exists())

    def test_duplicate_display_stops_before_sampling(self):
        with RoundRunner("duplicate", (0, 8), 9, 2, opener=_fake_game) as runner:
            result = runner(2)
            self.assertIn("duplicate display", result["issue"])
            self.assertEqual(result["wall_ns"], 0)
            self.assertEqual(result["workers"], [])
            self.assertEqual(runner._workers, [])

    def test_native_sweep_recovers_after_an_ordinary_failure(self):
        with RoundRunner("fault", (0, 8), 9, 3, warmup=0, opener=_fake_game) as runner:
            with patch.object(_Resources, "report", return_value={
                "memory_limit_bytes": 100, "memory_charge_failures": 12
            }):
                report = sweep(runner, max_instances=2, repeats=2)
            self.assertFalse(report["confirmed"])
            self.assertEqual([trial["n"] for trial in report["rounds"]], [1, 1, 2, 1, 1])
            error = report["rounds"][2]["raw"]
            self.assertIn("foreign or stale step", error["issue"])
            self.assertFalse(error["resource_limit"])
            failed = next(worker for worker in error["workers"] if worker["failures"])
            self.assertEqual(failed["failure_reasons"], {"foreign or stale step": 1})
            self.assertFalse(Path(f"/proc/{failed['pid']}").exists())
            json.dumps(report, allow_nan=False)

    def test_memory_limit_requires_a_worker_allocation_failure_and_cgroup_evidence(self):
        with RoundRunner("memory", (0, 8), 9, 1, warmup=0, opener=_fake_game) as runner:
            with patch.object(_Resources, "report", return_value={
                "memory_limit_bytes": 100, "memory_charge_failures": 0
            }):
                error = runner(1)
            self.assertIn("MemoryError", error["issue"])
            self.assertFalse(error["resource_limit"])
            with patch.object(_Resources, "report", return_value={
                "memory_limit_bytes": 100, "memory_charge_failures": 1
            }):
                limited = runner(1)
            self.assertTrue(limited["resource_limit"])
            self.assertIsNone(limited["issue"])
            self.assertIn("MemoryError", limited["limit_reason"])

    def test_death_resets_and_keeps_workload(self):
        with RoundRunner("death", (0, 8), 9, 100, warmup=0, opener=_fake_game) as runner:
            result = runner(1)
            self.assertIsNone(result["issue"], result)
            worker, = result["workers"]
            self.assertEqual((worker["attempts"], worker["paired"], worker["valid"]), (100, 99, 99))
            self.assertEqual(worker["failure_reasons"], {"death": 1})
            history = (Path(runner._root.name) / "0/events").read_text().splitlines()
            self.assertEqual(sum(line.startswith("reset ") for line in history), 2)

    def test_hung_worker_is_interrupted_and_reaped(self):
        with RoundRunner("hang", (0, 8), 9, 1, warmup=0, round_timeout=1, shutdown_timeout=2,
                         opener=_fake_game) as runner:
            pids = []
            resource_report = _Resources.report

            def capture_pids(resources):
                scratch = Path(runner._root.name) / "0"
                if (scratch / "child").exists():
                    pids.extend([runner._workers[0][0].pid, int((scratch / "child").read_text())])
                return resource_report(resources)

            with patch.object(_Resources, "report", capture_pids):
                result = runner(1)
            self.assertIn("sample: timed out", result["issue"])
            self.assertFalse(result["resource_limit"])
            self.assertEqual(runner._workers, [])
            self.assertIsNone(runner._root)
            self.assertEqual(len(pids), 2)
            self.assertTrue(all(not Path(f"/proc/{pid}").exists() for pid in pids))


if __name__ == "__main__":
    unittest.main()
