"""Run explicitly authorized local single-player fault-injection acceptance tests."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import traceback

from Xlib import X, display

from .actions import KEYS
from .launch import GAME, GAME_SHA, open_game
from .probe import version
from .replay import Recorder

_KEYSYMS = (ord("w"), ord("a"), ord("s"), ord("d"), 0xFF52, 0xFF51, 0xFF54, 0xFF53)
_SCENARIOS = ("focus_loss", "short_timeout", "takeover", "tcp_disconnect", "stop_instance")
_LIMIT = 16 * 1024 * 1024


def _down_keys(display_name: str) -> list[str]:
    """Query key state on a fresh connection to the instance's private X server."""
    connection = display.Display(display_name)
    try:
        keymap = connection.query_keymap()
        return [
            name for name, keysym in zip(KEYS, _KEYSYMS)
            if (keycode := connection.keysym_to_keycode(keysym)) and
            keymap[keycode // 8] & (1 << (keycode % 8))
        ]
    finally:
        connection.close()


def _inject(env, scenario: str) -> tuple[str, str | None]:
    """Inject a fault and verify the post-fault control path."""
    if scenario == "focus_loss":
        connection = display.Display(env.isolation["display"])
        try:
            connection.set_input_focus(connection.screen().root, X.RevertToParent, X.CurrentTime)
            connection.sync()
        finally:
            connection.close()
        if not env._window.interrupted.wait(timeout=3):
            raise AssertionError("focus-loss release was not signaled within 3 seconds")
        if released := _down_keys(env.isolation["display"]):
            raise AssertionError(f"focus-loss idle release left keys down: {released}")
    elif scenario == "short_timeout":
        read = env._read

        def expire_after_dispatch():
            env._timeout = 1e-6
            return read()

        env._read = expire_after_dispatch
        _, _, terminated, truncated, info = env.step(24)
        if (not truncated or terminated or info.get("kind") != "fault"
                or info.get("dispatched") != 24 or info.get("reason") is None):
            raise AssertionError(f"post-dispatch short timeout not detected: {info}")
        if not env._closed:
            raise AssertionError("short timeout did not invalidate the environment")
        return "dispatched_then_timed_out", str(info["reason"])
    elif scenario == "takeover":
        env.takeover()
        try:
            env.step(24)
        except RuntimeError as exc:
            return "rejected_after_takeover", str(exc)
        raise AssertionError("takeover unexpectedly allowed another control")
    elif scenario == "tcp_disconnect":
        env._conn.shutdown(2)
        if not env._window.interrupted.wait(timeout=3):
            raise AssertionError("disconnect release was not signaled within 3 seconds")
        if released := _down_keys(env.isolation["display"]):
            raise AssertionError(f"disconnect idle release left keys down: {released}")
    elif scenario == "stop_instance":
        env.stop_game()
    _, _, terminated, truncated, info = env.step(24)
    if info.get("dispatched") is not None:
        raise AssertionError(f"fault path dispatched another control: {info}")
    if not (truncated or terminated or info.get("kind") == "fault"):
        raise AssertionError(f"fault was not detected: {info}")
    reason = info.get("reason")
    return "detected_without_dispatch", str(reason) if reason is not None else None


def _run_scenario(wine: str, output: str, scenario: str,
                  game_sha: str, fingerprint: dict) -> dict:
    """Run exactly one fresh local game instance and retain its trace on failure."""
    result = {
        "scenario": scenario, "held": [], "released": [], "reason": None,
        "reset_rejected": False, "instance": None, "passed": False,
    }
    metadata = {
        "authorized": True,
        "training_eligible": False,
        "controller": "keyboard",
        "binding": "private Xvfb display and unique loopback TCP instance",
        "bindings": list(KEYS),
        "seed": 12345,
        "game_sha256": game_sha,
        "environment_fingerprint": fingerprint,
        "scenario": scenario,
    }
    recorder = Recorder(Path(output) / scenario, metadata, max_bytes=_LIMIT)
    with recorder:
        try:
            with open_game(wine=wine, control="keyboard", probe=True, recorder=recorder) as env:
                result["instance"] = env.instance
                env.reset(seed=12345)
                _, _, terminated, truncated, info = env.step(24)
                if terminated or truncated or not info.get("valid") or info.get("received") != 24:
                    raise AssertionError(f"pre-fault step(24) failed: {info}")
                held = _down_keys(env.isolation["display"])
                result["held"] = held
                if held != ["D", "Up"]:
                    raise AssertionError(f"expected exactly D and Up held, got {held}")
                outcome, reason = _inject(env, scenario)
                result["outcome"] = outcome
                result["reason"] = reason
                result["released"] = _down_keys(env.isolation["display"])
                if result["released"]:
                    raise AssertionError(f"keys remain down after fault: {result['released']}")
                if not env._closed:
                    raise AssertionError("fault did not invalidate the old environment")
                try:
                    env.reset(seed=12345)
                except RuntimeError as exc:
                    result["reset_rejected"] = True
                    if result["reason"] is None:
                        result["reason"] = str(exc)
                else:
                    raise AssertionError("reset unexpectedly revived the old environment")
                result["passed"] = True
        except Exception:
            result["reason"] = traceback.format_exc(limit=5)
            result["passed"] = False
            try:
                recorder.append({
                    "kind": "fault", "scenario": scenario, "reason": result["reason"],
                    "instance": result["instance"],
                }, None)
            except ValueError:
                # The trace may already contain the environment's fault record.
                pass
    return result


def run(wine: str, output: Path) -> dict:
    """Execute five isolated scenarios in spawned worker processes.

    Notes:
        Requires explicit caller authorization before invocation. Each scenario
        creates a fresh private Xvfb/Wine instance; no caller display or unrelated
        process is inspected or controlled. Output must be a nonexistent directory.

    Attributes:
        wine (str): Path/name of the local Wine launcher used by each worker.
        output (Path): New directory receiving scenario traces and result.json.
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    executable = GAME / "isaac-ng.exe"
    with executable.open("rb") as stream:
        game_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if game_sha != GAME_SHA:
        raise ValueError("local game executable does not match the verified build")
    fingerprint = version()
    output.mkdir(parents=True)
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=5, mp_context=context) as pool:
        futures = [
            pool.submit(_run_scenario, wine, str(output), scenario, game_sha, fingerprint)
            for scenario in _SCENARIOS
        ]
        results = [future.result() for future in futures]
    with (output / "result.json").open("x", encoding="utf-8") as stream:
        json.dump({"authorized": True, "training_eligible": False,
                   "game_sha256": game_sha, "environment_fingerprint": fingerprint,
                   "results": results}, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return {"results": results, "passed": all(item["passed"] for item in results)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Authorized local Isaac single-player fault acceptance")
    parser.add_argument("--wine", required=True)
    parser.add_argument("--authorize-local", action="store_true", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = run(args.wine, args.output)
    except (OSError, ValueError) as exc:
        print(f"fault acceptance error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
