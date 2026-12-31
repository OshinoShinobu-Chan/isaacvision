"""The comparison CLI must resolve one consistent configuration before launch."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

from isaacvision.config import load_config
from isaacvision.diagnostics import compare


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "profile.toml"
        self.path.write_text(
            '[paths]\nwine="./bin/wine"\naction_report="actions-{width}x{height}.json"\n'
            "[display]\nwidth=960\nheight=540\n[runtime]\ncomparison_seed=567\n"
        )
        self.args = ["--config", str(self.path)]
        self.pool = self.enterContext(patch.object(compare, "ProcessPoolExecutor"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_permissions_and_existing_paths_are_checked_before_launch(self):
        with self.assertRaises(SystemExit) as error:
            compare.main(self.args)
        self.assertEqual(error.exception.code, 2)
        output = self.root / "actions-960x540.json"
        output.write_text("keep")
        self.assertEqual(compare.main([*self.args, "--authorize-local"]), 1)
        self.assertEqual(output.read_text(), "keep")
        self.pool.assert_not_called()

    def test_explicit_settings_reach_both_workers_and_only_the_requested_output(self):
        output = self.root / "override.json"
        pool = self.pool.return_value.__enter__.return_value
        pool.submit.return_value.result.return_value = {}
        with patch.object(compare, "check_comparison", return_value=[]) as verify:
            status = compare.main(
                [
                    *self.args,
                    "--authorize-local",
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
        self.assertEqual(pool.submit.call_count, 2)
        for submitted, key in zip(pool.submit.call_args_list, ("mod", "keyboard"), strict=True):
            _, config, control, seed, authorized = submitted.args
            self.assertEqual((control, seed, authorized), (key, 321, True))
            self.assertEqual(config.display.size, (960, 540))
            self.assertEqual(config.paths.wine, "other-wine")
            self.assertIs(config, verify.call_args.args[1])

    def test_over_limit_report_is_never_published(self):
        output = self.root / "override.json"
        pool = self.pool.return_value.__enter__.return_value
        pool.submit.return_value.result.return_value = {"padding": "x" * compare.MAX_REPORT_BYTES}
        with patch.object(compare, "check_comparison", return_value=[]):
            status = compare.main([*self.args, "--authorize-local", "--output", str(output)])
        self.assertEqual(status, 1)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_only_item_episodes_request_a_fixed_inventory(self):
        config = load_config(self.path)
        with (
            patch.object(compare, "source_hashes", return_value={}),
            patch.object(compare, "open_comparison") as session,
        ):
            env = session.return_value.__enter__.return_value
            env.reset.return_value = (None, {"state": {}, "ready_ns": 1, "segment": "episode"})
            env.step.return_value = (None, 0, False, False, {"valid": True})
            report = compare._run(config, "keyboard", 567, True)
        session.assert_called_once_with(config=config, control="keyboard", authorized=True)
        self.assertEqual(len(report["episodes"]), len(compare.SCRIPTS))
        self.assertEqual(
            env.reset.call_args_list,
            [call(seed=567, options=None)] * (len(compare.SCRIPTS) - 3)
            + [call(seed=567, options={"comparison_items": True})] * 3,
        )
