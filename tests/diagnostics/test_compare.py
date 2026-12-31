"""The comparison CLI must resolve one consistent configuration before launch."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
        self.assertEqual(json.loads(output.read_text())["seed"], 321)
        self.assertFalse((self.root / "actions-960x540.json").exists())
        self.assertEqual(pool.submit.call_count, 2)
        for submitted, key in zip(pool.submit.call_args_list, ("mod", "keyboard"), strict=True):
            _, config, control, seed, authorized = submitted.args
            self.assertEqual((control, seed, authorized), (key, 321, True))
            self.assertEqual(config.display.size, (960, 540))
            self.assertEqual(config.paths.wine, "other-wine")
            self.assertIs(config, verify.call_args.args[1])
