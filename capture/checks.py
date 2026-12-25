"""Run one capture test layer; compare benchmarks on the same machine."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import unittest

LAYERS = ("unit", "integration", "windows", "hardware", "benchmark")


def _layer(case: unittest.TestCase) -> str:
    name = type(case).__name__
    if name in {"ThroughputTests", "VideoThroughputTests"}:
        return "benchmark"
    if name == "VideoCodecTests":
        return "hardware"
    if name in {"CaptureConsentUiTests", "CaptureSetupTests", "CaptureStatusIoTests",
                "PreviewTests", "ReinstallUiTests", "TrayWin32SmokeTests", "WindowSizeTests"}:
        return "windows"
    if name in {"LuaObservationTests", "PipelineTests", "ArchiveTests", "ModMonitorTests",
                "AspectWorkerTests"}:
        return "integration"
    return "unit"


def _cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _cases(item)
        else:
            yield item


def _run(layer: str) -> dict[str, float]:
    loader = unittest.TestLoader()
    tests = loader.discover(str(Path(__file__).resolve().parents[1] / "tests"), "test_capture_*.py")
    if loader.errors:
        raise RuntimeError("\n".join(loader.errors))
    cases = [test for test in _cases(tests) if _layer(test) == layer]
    if not cases:
        raise RuntimeError(f"No tests for {layer}")
    result = unittest.TextTestRunner().run(unittest.TestSuite(cases))
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(f"{layer} incomplete: {result.skipped}")
    if layer != "benchmark":
        return {}
    return {key: rate for test in cases for key, rate in test.rates.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layer", choices=LAYERS)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--record", type=Path)
    paths.add_argument("--baseline", type=Path)
    parser.add_argument("--max-drop", type=float, help="Allowed fractional drop from baseline, e.g. 0.2")
    args = parser.parse_args()
    if args.layer != "benchmark":
        if args.record or args.baseline or args.max_drop is not None:
            parser.error("Baseline options require benchmark")
        _run(args.layer)
        return
    if (args.baseline is None) != (args.max_drop is None) or (
        args.max_drop is not None and not 0 <= args.max_drop < 1
    ):
        parser.error("Use --baseline with --max-drop in [0, 1)")
    runs = [_run("benchmark") for _ in range(3)]
    rates = {key: median(run[key] for run in runs) for key in runs[0]}
    output = json.dumps(rates, indent=2, allow_nan=False)
    print("Median of three runs:", output)
    if args.record:
        with args.record.open("x", encoding="utf-8") as stream:
            stream.write(output + "\n")
    if args.baseline:
        expected = json.loads(args.baseline.read_text("utf-8"))
        if expected.keys() != rates.keys() or not all(math.isfinite(v) and v > 0 for v in expected.values()):
            raise ValueError("Incompatible benchmark baseline")
        failures = [f"{k}: {rates[k]:.2f} vs {v:.2f}" for k, v in expected.items()
                    if rates[k] < v * (1 - args.max_drop)]
        if failures:
            raise SystemExit("Performance regression:\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
