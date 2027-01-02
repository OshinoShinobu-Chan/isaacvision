"""The comparison CLI must resolve one consistent configuration before launch."""

import hashlib
import io
import json
import signal
import sys
import unittest
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import call, patch

from isaacvision.gym.config import load_config
from isaacvision.gym.diagnostics import compare, verify
from tests.gym.diagnostics.test_verify import _BASELINE, _report


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "profile.toml"
        self.path.write_text(
            '[paths]\nwine="./bin/wine"\ngame_dir="game"\n'
            'action_report="actions-{width}x{height}.json"\n'
            "[display]\nwidth=960\nheight=540\n[runtime]\ncomparison_seed=567\n"
            '[admission]\nbaseline_file="baseline.dat"\n'
        )
        self.args = ["--config", str(self.path)]
        self.runtime = dict(machine="x86_64", wine_sha256="b" * 64, wineserver_sha256="c" * 64)
        self.enterContext(patch.object(compare, "runtime_identity", return_value=self.runtime))
        self.enterContext(patch.object(compare, "_STOP_REQUESTED", None))
        self.pool = self.enterContext(patch.object(compare, "ProcessPoolExecutor"))
        self.executor = self.pool.return_value.__enter__.return_value
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def _complete_workers(self, result):
        jobs = [Future(), Future()]
        for job in jobs:
            job.set_result(result)
        self.executor.submit.side_effect = jobs

    def test_cli_rejects_existing_paths(self):
        output = self.root / "actions-960x540.json"
        output.write_text("keep")
        self.assertEqual(compare.main(self.args), 1)
        self.assertEqual(output.read_text(), "keep")
        self.pool.assert_not_called()

    def test_cli_rejects_invalid_seed_and_wine_overrides_before_loading(self):
        with patch.object(compare, "load_config") as load:
            for option, value in (
                ("--seed", "0"),
                ("--seed", str(2**32)),
                ("--wine", "   "),
                ("--wine", "wine\nnot-a-command"),
            ):
                with self.subTest(option=option, value=value):
                    self.assertEqual(compare.main([*self.args, option, value]), 1)
            load.assert_not_called()
        self.pool.assert_not_called()

    def test_cli_termination_requests_worker_cleanup_and_restores_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        first, second = Future(), Future()
        self.executor.submit.side_effect = [first, second]

        def interrupt(_jobs):
            handler = signal.getsignal(signal.SIGTERM)
            self.assertTrue(callable(handler))
            handler(signal.SIGTERM, None)
            self.fail("termination did not interrupt the coordinator")

        with patch.object(compare, "as_completed", side_effect=interrupt):
            self.assertEqual(compare.main(self.args), 1)
        self.assertIs(signal.getsignal(signal.SIGTERM), previous)
        self.assertTrue(first.cancelled() and second.cancelled())
        self.assertTrue(self.pool.call_args.kwargs["initargs"][0].is_set())
        self.assertFalse(load_config(self.path).paths.action_report.exists())

    def test_run_comparison_rejects_dangling_symlinks(self):
        config = load_config(self.path)
        output = config.paths.action_report
        self.assertFalse(output.exists())
        output.symlink_to(self.root / "missing.json")
        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            compare.run_comparison(config)
        self.assertTrue(output.is_symlink())
        self.assertFalse(output.exists())
        self.pool.assert_not_called()

    def test_output_cannot_target_the_game_installation_or_the_save_baseline(self):
        game = self.root / "game"
        game.mkdir()
        alias = self.root / "game-alias"
        alias.symlink_to(game)
        baseline = self.root / "baseline.dat"
        baseline_alias = self.root / "save-alias"
        baseline_alias.symlink_to(baseline)
        for path in (
            game / "new-dir/report.json",
            alias / "report.json",
            baseline,
            baseline / "report.json",
            baseline_alias / "report.json",
        ):
            with self.subTest(path=path):
                status = compare.main([*self.args, "--output", str(path)])
                self.assertEqual(status, 1)
                self.assertFalse(path.exists())
        self.assertEqual(list(game.iterdir()), [])
        self.pool.assert_not_called()

    def test_cli_output_cannot_enter_a_private_directory_directly_or_via_alias(self):
        protected = self.root / "steam-client" / "userdata"
        protected.mkdir(parents=True)
        alias = self.root / "alias"
        alias.symlink_to(protected)
        with patch.dict("os.environ", {"STEAM_COMPAT_CLIENT_INSTALL_PATH": str(protected.parent)}):
            for path in (protected / "report.json", alias / "report.json"):
                with self.subTest(path=path):
                    status = compare.main([*self.args, "--output", str(path)])
                    self.assertEqual(status, 1)
                    self.assertIn("personal cloud data", sys.stderr.getvalue())
        self.assertEqual(list(protected.iterdir()), [])
        self.pool.assert_not_called()

    def test_publication_does_not_replace_an_output_created_after_the_final_check(self):
        config = load_config(self.path)
        self._complete_workers({})
        link = compare.os.link

        def concurrent_creation(source, destination):
            destination.write_text("keep")
            link(source, destination)

        with (
            patch.object(compare, "check_comparison", return_value=[]),
            patch.object(compare.os, "link", side_effect=concurrent_creation),
            self.assertRaises(FileExistsError),
        ):
            compare.run_comparison(config)
        self.assertEqual(config.paths.action_report.read_text(), "keep")
        self.assertCountEqual(self.root.iterdir(), [self.path, config.paths.action_report])

    def test_run_comparison_returns_the_default_path_after_verification(self):
        config = load_config(self.path)
        self._complete_workers({})
        with patch.object(compare, "check_comparison", side_effect=ValueError("unverified")):
            with self.assertRaisesRegex(ValueError, "unverified"):
                compare.run_comparison(config)
            self.assertFalse(config.paths.action_report.exists())
        self._complete_workers({})
        with patch.object(compare, "check_comparison", return_value=[]) as verify:
            output = compare.run_comparison(config)
        self.assertEqual(output, config.paths.action_report)
        result = json.loads(output.read_bytes())
        self.assertIs(result["passed"], True)
        self.assertIs(result["training_eligible"], False)
        self.assertEqual(
            set(result),
            {
                "task",
                "seed",
                "training_eligible",
                "started_ns",
                "finished_ns",
                "keyboard",
                "mod",
                "passed",
                "actions",
            },
        )
        self.assertEqual(result["seed"], config.runtime.comparison_seed)
        self.assertIs(verify.call_args.args[1], config)

    def test_explicit_settings_reach_both_workers_and_only_the_requested_output(self):
        output = self.root / "override.json"
        self._complete_workers({})
        with patch.object(compare, "check_comparison", return_value=[]) as verify:
            status = compare.main(
                [
                    *self.args,
                    "--wine",
                    "other-wine",
                    "--seed",
                    "321",
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(status, 0)
        published = output.read_text()
        self.assertEqual(json.loads(published)["seed"], 321)
        self.assertNotIn(": ", published)
        self.assertFalse((self.root / "actions-960x540.json").exists())
        self.assertEqual(self.executor.submit.call_count, 2)
        for submitted, key in zip(
            self.executor.submit.call_args_list, ("mod", "keyboard"), strict=True
        ):
            _, config, control, seed = submitted.args
            self.assertEqual((control, seed), (key, 321))
            self.assertEqual(config.display.size, (960, 540))
            self.assertEqual(config.paths.wine, "other-wine")
            self.assertIs(config, verify.call_args.args[1])

    def test_minimap_cli_override_reaches_both_workers_and_verification(self):
        for flag, expected in (
            (None, True),
            ("--hide-minimap", True),
            ("--no-hide-minimap", False),
        ):
            with self.subTest(flag=flag):
                setting = "" if flag is None else f"hide_minimap={str(not expected).lower()}\n"
                self.path.write_text(f"[display]\n{setting}")
                self.executor.submit.reset_mock()
                self._complete_workers({})
                output = self.root / f"{flag or 'default'}.json"
                with patch.object(compare, "check_comparison", return_value=[]) as verify:
                    switches = [] if flag is None else [flag]
                    status = compare.main([*self.args, *switches, "--output", str(output)])
                    self.assertEqual(status, 0)
                configs = [submitted.args[1] for submitted in self.executor.submit.call_args_list]
                self.assertEqual(len(configs), 2)
                self.assertTrue(all(cfg.display.hide_minimap is expected for cfg in configs))
                self.assertIs(verify.call_args.args[1], configs[0])
                self.assertIs(configs[0], configs[1])

    def test_explicit_output_overrides_the_unused_minimap_template(self):
        self.path.write_text('[paths]\naction_report="actions-{minimap}.json"\n')
        synced = self.root / "synced"
        synced.mkdir()
        (synced / "unused.json").write_text("{}")
        (self.root / "actions-hidden.json").symlink_to(synced / "unused.json")
        output = self.root / "new.json"
        self._complete_workers({})
        with (
            patch.dict("os.environ", {"OneDrive": str(synced)}),
            patch.object(compare, "check_comparison", return_value=[]) as verify,
        ):
            status = compare.main([*self.args, "--hide-minimap", "--output", str(output)])
        self.assertEqual(status, 0)
        self.assertEqual(verify.call_args.args[1].paths.action_report, output)
        self.assertTrue(output.is_file())

    def test_over_limit_report_is_never_published(self):
        output = self.root / "override.json"
        self._complete_workers({"padding": "x" * compare.MAX_REPORT_BYTES})
        with patch.object(compare, "check_comparison", return_value=[]):
            status = compare.main([*self.args, "--output", str(output)])
        self.assertEqual(status, 1)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_first_failure_signals_and_reaps_peer_before_returning_original_error(self):
        started, reaped = Event(), Event()

        def run(config, control, seed):
            if control == "mod":
                started.set()
                try:
                    if not compare._STOP_REQUESTED.wait(timeout=2):
                        raise TimeoutError("peer did not receive cancellation")
                finally:
                    reaped.set()
            else:
                if not started.wait(timeout=2):
                    raise TimeoutError("peer never started")
                failure = ValueError("keyboard failed first")
                failure.add_note("native startup cause")
                raise failure

        def pool(size, *, mp_context, **kwargs):
            return ThreadPoolExecutor(size, **kwargs)

        self.pool.side_effect = pool
        with patch.object(compare, "_run", side_effect=run):
            self.assertEqual(compare.main(self.args), 1)
        self.assertTrue(reaped.is_set())
        errors = sys.stderr.getvalue()
        self.assertIn("keyboard failed first", errors)
        self.assertIn("native startup cause", errors)
        self.assertNotIn("peer did not receive cancellation", errors)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_source_hashes_bind_admission_and_install_without_machine_paths(self):
        config = load_config(self.path)
        core = self.root / "external-luasocket.dll"
        core.write_bytes(b"synthetic socket core")
        config = replace(config, paths=replace(config.paths, luasocket=core))
        hashes = compare.source_hashes(config)
        for source in (
            "isaacvision/config/loader.py",
            "isaacvision/config/paths.py",
            "isaacvision/gym/config/commands.py",
            "isaacvision/gym/config/settings.py",
            "isaacvision/gym/observation/public.py",
            "isaacvision/gym/_paths.py",
            "isaacvision/gym/mod/main.lua",
            "isaacvision/gym/mod/metadata.xml",
            "isaacvision/gym/env/install.py",
            "isaacvision/gym/env/sandbox.py",
            "isaacvision/gym/admission/save.py",
            "isaacvision/gym/admission/import_save.py",
            "isaacvision/gym/admission/evidence.py",
            "isaacvision/gym/admission/session.py",
            "isaacvision/gym/diagnostics/runtime_identity.py",
        ):
            with self.subTest(source=source):
                self.assertRegex(hashes[source], r"^[0-9a-f]{64}$")
        self.assertFalse(any(Path(source).is_absolute() for source in hashes))
        self.assertNotIn("isaacvision/config/project.py", hashes)
        self.assertFalse(
            any(
                name.startswith(("isaacvision/pretrain/", "isaacvision/models/")) for name in hashes
            )
        )
        self.assertEqual(hashes["socket/core.dll"], hashlib.sha256(core.read_bytes()).hexdigest())
        config.paths.game_dir.mkdir()
        (config.paths.game_dir / "isaac-ng.exe").write_bytes(b"user-supplied executable")
        self.assertEqual(compare.source_hashes(config), hashes)

    def test_hidden_minimap_source_hashes_are_conditional(self):
        config = load_config(self.path)
        core = self.root / "external-luasocket.dll"
        core.write_bytes(b"synthetic socket core")
        config = replace(config, paths=replace(config.paths, luasocket=core))
        hidden = compare.source_hashes(config)
        native = compare.source_hashes(config.with_minimap(False))
        minimap_sources = {
            "isaacvision/gym/minimap/__init__.py",
            "isaacvision/gym/minimap/build.py",
            "isaacvision/gym/minimap/metadata.xml",
        }
        self.assertFalse(minimap_sources & native.keys())
        self.assertEqual(hidden.keys() - native.keys(), minimap_sources)
        self.assertEqual({k: hidden[k] for k in native}, native)
        for source in minimap_sources:
            self.assertRegex(hidden[source], r"^[0-9a-f]{64}$")

    def test_episodes_record_save_admission_and_only_item_episodes_request_inventory(self):
        config = load_config(self.path)
        with (
            patch.object(compare, "source_hashes", return_value={}),
            patch.object(compare, "open_comparison") as session,
        ):
            env = session.return_value.__enter__.return_value
            starts = [
                dict(state={}, ready_ns=index, segment=f"episode-{index}", admission={"run": index})
                for index in range(2, len(compare.SCRIPTS) + 2)
            ]
            starts[0]["cold_start"] = {"run": 1}
            env.reset.side_effect = [(None, start) for start in starts]
            env.step.return_value = (None, 0, False, False, {"valid": True})
            report = compare._run(config, "keyboard", 567)
        session.assert_called_once_with(config=config, control="keyboard")
        self.assertEqual(len(report["episodes"]), len(compare.SCRIPTS))
        self.assertEqual(report["metadata"]["game"], "v1.7.9b.J835")
        self.assertNotIn("game_sha256", report["metadata"])
        self.assertEqual(report["metadata"]["platform"], "Linux/Wine")
        self.assertEqual(report["metadata"]["runtime_identity"], self.runtime)
        self.assertIs(report["metadata"]["training_eligible"], False)
        self.assertEqual(report["episodes"][0]["cold_start"], {"run": 1})
        for episode, start in zip(report["episodes"], starts, strict=True):
            self.assertEqual(episode["admission"], start["admission"])
            self.assertEqual("cold_start" in episode, "cold_start" in start)
        self.assertEqual(
            env.reset.call_args_list,
            [call(seed=567, options=None)] * (len(compare.SCRIPTS) - 3)
            + [call(seed=567, options={"comparison_items": True})] * 3,
        )

    def test_coordinator_refuses_worker_payloads_without_reset_admission(self):
        config = load_config(self.path)
        config = replace(config, admission=replace(config.admission, baseline_sha256=_BASELINE))
        report = _report(config.display.pause_renders, self.runtime)
        jobs = []
        for control in ("mod", "keyboard"):
            result = report[control]
            result["metadata"].update(compare.render_settings(config))
            job = Future()
            job.set_result(result)
            jobs.append(job)
        del report["keyboard"]["episodes"][0]["admission"]
        self.executor.submit.side_effect = jobs
        with (
            patch.object(verify, "source_hashes", return_value={"current": "0123"}),
            patch.object(verify, "runtime_identity", return_value=self.runtime),
            patch.object(compare, "monotonic_ns", side_effect=(1, report["finished_ns"])),
            self.assertRaisesRegex(ValueError, "keyboard episode 1 admission: expected an object"),
        ):
            compare.run_comparison(config, seed=report["seed"])
        self.assertFalse(config.paths.action_report.exists())

    def test_reset_and_step_errors_include_worker_context_and_elapsed_time(self):
        config = load_config(self.path)
        failure = RuntimeError("reset failed")
        with (
            patch.object(compare, "source_hashes", return_value={}),
            patch.object(compare, "open_comparison") as session,
            patch.object(compare, "monotonic_ns", side_effect=(100, 137)),
        ):
            env = session.return_value.__enter__.return_value
            env.reset.side_effect = failure
            with self.assertRaises(RuntimeError) as raised:
                compare._run(config, "keyboard", 567)
        self.assertIs(raised.exception, failure)
        self.assertEqual(
            failure.__notes__,
            ["control=keyboard episode=1 run=2 reset elapsed_ns=37"],
        )

        failure = RuntimeError("step failed")
        with (
            patch.object(compare, "source_hashes", return_value={}),
            patch.object(compare, "open_comparison") as session,
            patch.object(compare, "monotonic_ns", side_effect=(200, 210, 235)),
        ):
            env = session.return_value.__enter__.return_value
            env.reset.return_value = (
                None,
                {
                    "admission": {},
                    "cold_start": {},
                    "state": {},
                    "ready_ns": 1,
                    "segment": "episode",
                },
            )
            env.step.side_effect = failure
            with self.assertRaises(RuntimeError) as raised:
                compare._run(config, "mod", 567)
        self.assertIs(raised.exception, failure)
        self.assertEqual(
            failure.__notes__,
            [f"control=mod episode=1 run=2 step=1 mask={compare.SCRIPTS[0][0]} elapsed_ns=25"],
        )

    def test_truncated_receipt_identifies_the_failing_worker_and_step(self):
        config = load_config(self.path)
        with (
            patch.object(compare, "source_hashes", return_value={}),
            patch.object(compare, "open_comparison") as session,
            patch.object(compare, "monotonic_ns", side_effect=(1, 2, 3, 8)),
        ):
            env = session.return_value.__enter__.return_value
            env.reset.return_value = (None, {"admission": {}, "cold_start": {}})
            env.step.side_effect = [
                (None, 0, False, False, {"valid": True}),
                (None, 0, False, True, {"valid": False, "reason": "timed out"}),
            ]
            with self.assertRaisesRegex(ValueError, "timed out") as caught:
                compare._run(config, "keyboard", 567)
        self.assertEqual(
            caught.exception.__notes__,
            ["control=keyboard episode=1 run=2 step=2 mask=0 elapsed_ns=5"],
        )
        self.assertEqual(env.step.call_count, 2)
        session.return_value.__exit__.assert_called_once()

    def test_worker_cancellation_closes_its_session_before_the_next_step(self):
        config = load_config(self.path)
        stop = Event()

        def step(mask):
            stop.set()
            return None, 0, False, False, {"valid": True}

        with (
            patch.object(compare, "_STOP_REQUESTED", stop),
            patch.object(compare, "source_hashes", return_value={}),
            patch.object(compare, "open_comparison") as session,
        ):
            context = session.return_value
            env = context.__enter__.return_value
            env.reset.return_value = (
                None,
                {
                    "admission": {},
                    "cold_start": {},
                    "state": {},
                    "ready_ns": 1,
                    "segment": "episode",
                },
            )
            env.step.side_effect = step
            with self.assertRaisesRegex(CancelledError, "other comparison worker failed"):
                compare._run(config, "mod", 567)
            env.step.assert_called_once()
            context.__exit__.assert_called_once()
