import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from isaacvision.config import load_config
from tools import build_luasocket


class BuildLuaSocketConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.game_dir = self.root / "game"
        self.game_dir.mkdir()
        (self.game_dir / "Lua5.3.3r.dll").write_bytes(b"lua runtime stub")
        self.config_path = self.root / "builder.toml"
        self.write_config()

    def write_config(self, toolchain_bin=""):
        self.config_path.write_text(
            "[paths]\n"
            'game_dir = "game"\n'
            'luasocket = "custom/output/socket-module.dll"\n'
            'build_dir = "private-cache"\n'
            f'toolchain_bin = "{toolchain_bin}"\n',
            encoding="utf-8",
        )

    def test_loads_custom_output_path_and_does_not_download(self):
        config = load_config(self.config_path)
        expected_output = self.root / "custom/output/socket-module.dll"
        self.assertEqual(config.paths.luasocket, expected_output)
        self.assertEqual(config.paths.build_dir, self.root / "private-cache")

        with patch.object(build_luasocket, "fetch", side_effect=RuntimeError("stop")) as fetch:
            with patch.object(build_luasocket.platform, "machine", return_value="x86_64"):
                with self.assertRaisesRegex(RuntimeError, "aarch64-only"):
                    build_luasocket.main(["--config", str(self.config_path)])
        fetch.assert_not_called()
        self.assertFalse(expected_output.exists())

    def test_refuses_existing_dll_and_dangling_license_symlink(self):
        config = load_config(self.config_path)
        output = config.paths.luasocket
        output.parent.mkdir(parents=True)
        output.write_bytes(b"keep")
        with self.assertRaisesRegex(FileExistsError, "socket-module.dll"):
            build_luasocket.main(["--config", str(self.config_path)])
        self.assertEqual(output.read_bytes(), b"keep")

        output.unlink()
        license_path = output.parent / "LICENSE.luasocket"
        license_path.symlink_to(self.root / "missing-target")
        with self.assertRaisesRegex(FileExistsError, "LICENSE.luasocket"):
            build_luasocket.main(["--config", str(self.config_path)])
        self.assertTrue(license_path.is_symlink())

    def test_invalid_configured_toolchain_fails_before_download(self):
        self.write_config("missing-bin")
        config = load_config(self.config_path)
        self.assertEqual(config.paths.toolchain_bin, self.root / "missing-bin")
        with patch.object(build_luasocket, "fetch") as fetch:
            with self.assertRaisesRegex(RuntimeError, "invalid llvm-mingw bin directory"):
                build_luasocket.main(["--config", str(self.config_path)])
        fetch.assert_not_called()
        self.assertFalse(config.paths.build_dir.exists())

    def test_build_and_publication_cannot_write_into_game_install(self):
        alias = self.root / "alias"
        alias.symlink_to(self.game_dir, target_is_directory=True)
        for build, output in (("alias/out", "out.dll"), ("cache", "alias/out")):
            self.config_path.write_text(
                f'[paths]\ngame_dir="game"\nbuild_dir="{build}"\nluasocket="{output}"\n'
            )
            with (
                self.subTest(build=build),
                patch.object(build_luasocket, "fetch", side_effect=AssertionError) as fetch,
            ):
                with self.assertRaisesRegex(ValueError, "game installation"):
                    build_luasocket.main(["--config", str(self.config_path)])
                fetch.assert_not_called()
        self.assertFalse((self.game_dir / "out").exists())


if __name__ == "__main__":
    unittest.main()
