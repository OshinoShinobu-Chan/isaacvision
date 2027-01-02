import hashlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from isaacvision.gym.config import load_config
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

    def test_selects_pinned_linux_toolchain_and_keeps_build_files_separate(self):
        config = load_config(self.config_path)
        expected_output = self.root / "custom/output/socket-module.dll"
        self.assertEqual(config.paths.luasocket, expected_output)
        self.assertEqual(config.paths.build_dir, self.root / "private-cache")

        def cached(name, url, digest, *, work, timeout):
            return work / name

        for host, upstream_arch, name, digest in (
            (
                "arm64",
                "aarch64",
                "llvm-mingw.tar.xz",
                "8285046ceb5fb848bcdb8db2bdaef075725453b128ab339f8d4498140dd62eb5",
            ),
            (
                "x86_64",
                "x86_64",
                "llvm-mingw-20261215-ucrt-ubuntu-22.04-x86_64.tar.xz",
                "7f4e94c4c3a22644d55d161c15c3c0cb4aae2373a83af87e460bb8c0af7058be",
            ),
        ):
            with (
                self.subTest(host=host),
                patch.object(build_luasocket.platform, "machine", return_value=host),
                patch.object(build_luasocket, "fetch", side_effect=cached) as fetch,
                patch.object(build_luasocket, "_compile") as compile_module,
            ):
                self.assertEqual(build_luasocket.main(["--config", str(self.config_path)]), 0)
                self.assertEqual(fetch.call_count, 3)
                self.assertEqual(
                    fetch.call_args,
                    call(
                        name,
                        "https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/"
                        f"llvm-mingw-20261215-ucrt-ubuntu-22.04-{upstream_arch}.tar.xz",
                        digest,
                        work=config.paths.build_dir,
                        timeout=float(config.timeouts.build),
                    ),
                )
                scratch, archives, toolchain, lua_dll, output, license_path, _ = (
                    compile_module.call_args.args
                )
                self.assertEqual(scratch.parent, config.paths.build_dir)
                self.assertFalse(scratch.exists())
                self.assertEqual(archives["llvm-mingw.tar.xz"], config.paths.build_dir / name)
                self.assertIsNone(toolchain)
                self.assertEqual(lua_dll, self.game_dir / "Lua5.3.3r.dll")
                self.assertEqual(output, expected_output)
                self.assertEqual(license_path, expected_output.parent / "LICENSE.luasocket")

    def test_unsupported_host_fails_before_download(self):
        with (
            patch.object(build_luasocket.platform, "machine", return_value="riscv64"),
            patch.object(build_luasocket, "fetch") as fetch,
            self.assertRaisesRegex(RuntimeError, "paths.toolchain_bin"),
        ):
            build_luasocket.main(["--config", str(self.config_path)])
        fetch.assert_not_called()
        self.assertFalse(load_config(self.config_path).paths.build_dir.exists())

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

    def test_configured_toolchain_skips_toolchain_download(self):
        self.write_config("bin")
        toolchain = self.root / "bin"
        toolchain.mkdir()
        for executable in ("i686-w64-mingw32-clang", "llvm-readobj", "i686-w64-mingw32-dlltool"):
            tool = toolchain / executable
            tool.touch(mode=0o700)

        with (
            patch.object(build_luasocket.platform, "machine", return_value="riscv64"),
            patch.object(build_luasocket, "fetch") as fetch,
            patch.object(build_luasocket, "_compile") as compile_module,
        ):
            build_luasocket.main(["--config", str(self.config_path)])
        self.assertEqual(
            [args[0] for args, _ in fetch.call_args_list], ["luasocket.tar.gz", "lua.tar.gz"]
        )
        self.assertEqual(compile_module.call_args.args[2], toolchain)

    def test_build_and_publication_cannot_write_into_originals(self):
        baseline_dir = self.root / "baseline"
        baseline_dir.mkdir()
        cloud_root = self.root / "synced"
        steam_root = self.root / "steam-client"
        (self.root / "game-alias").symlink_to(self.game_dir, target_is_directory=True)
        (self.root / "baseline-alias").symlink_to(baseline_dir, target_is_directory=True)
        with patch.dict(
            "os.environ",
            {
                "OneDrive": str(cloud_root),
                "STEAM_COMPAT_CLIENT_INSTALL_PATH": str(steam_root),
            },
        ):
            for build, output, message in (
                ("game-alias/out", "out.dll", "game installation"),
                ("cache", "game-alias/out", "game installation"),
                ("baseline-alias/out", "out.dll", "baseline save directory"),
                ("cache", "baseline-alias/out", "baseline save directory"),
                ("steam-client/userdata", "out.dll", "personal cloud"),
                ("cache", "synced/output.dll", "personal cloud"),
            ):
                self.config_path.write_text(
                    f'[paths]\ngame_dir="game"\nbuild_dir="{build}"\nluasocket="{output}"\n'
                    '[admission]\nbaseline_file="baseline/rep_persistentgamedata1.dat"\n'
                )
                with (
                    self.subTest(build=build, output=output),
                    patch.object(build_luasocket, "fetch", side_effect=AssertionError) as fetch,
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        build_luasocket.main(["--config", str(self.config_path)])
                    fetch.assert_not_called()
        self.assertFalse((self.game_dir / "out").exists())
        self.assertFalse((baseline_dir / "out").exists())

    def test_output_cannot_alias_cache_archive(self):
        self.config_path.write_text(
            '[paths]\ngame_dir="game"\nbuild_dir="cache"\nluasocket="cache/lua.tar.gz"\n'
        )
        with (
            patch.object(build_luasocket, "fetch", side_effect=AssertionError) as fetch,
            self.assertRaisesRegex(ValueError, "cached archive"),
        ):
            build_luasocket.main(["--config", str(self.config_path)])
        fetch.assert_not_called()
        self.assertFalse((self.root / "cache").exists())


class BuildLuaSocketArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.cache = self.root / "archive.tar.gz"
        self.payload = b"synthetic archive content"
        self.digest = hashlib.sha256(self.payload).hexdigest()

    def fetch(self):
        return build_luasocket.fetch(
            self.cache.name,
            "https://example.test/archive.tar.gz",
            self.digest,
            work=self.root,
            timeout=10,
        )

    def test_verified_archive_is_published_once_and_reused_offline(self):
        with patch.object(
            build_luasocket.urllib.request, "urlopen", return_value=io.BytesIO(self.payload)
        ) as download:
            self.assertEqual(self.fetch(), self.cache)
            self.assertEqual(self.fetch(), self.cache)
        download.assert_called_once()
        self.assertEqual(self.cache.read_bytes(), self.payload)
        self.assertEqual(list(self.root.iterdir()), [self.cache])

    def test_bad_download_leaves_no_cache_and_bad_cache_is_preserved(self):
        with (
            patch.object(
                build_luasocket.urllib.request, "urlopen", return_value=io.BytesIO(b"bad")
            ),
            self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"),
        ):
            self.fetch()
        self.assertEqual(list(self.root.iterdir()), [])

        self.cache.write_bytes(b"old data")
        with (
            patch.object(build_luasocket.urllib.request, "urlopen") as download,
            self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"),
        ):
            self.fetch()
        download.assert_not_called()
        self.assertEqual(self.cache.read_bytes(), b"old data")
        self.assertEqual(list(self.root.iterdir()), [self.cache])

    def test_concurrent_download_keeps_and_verifies_first_published_archive(self):
        def other_download_wins(_temporary, destination):
            destination.write_bytes(self.payload)
            raise FileExistsError(destination)

        with (
            patch.object(
                build_luasocket.urllib.request, "urlopen", return_value=io.BytesIO(self.payload)
            ),
            patch.object(build_luasocket.os, "link", side_effect=other_download_wins),
        ):
            self.assertEqual(self.fetch(), self.cache)
        self.assertEqual(self.cache.read_bytes(), self.payload)
        self.assertEqual(list(self.root.iterdir()), [self.cache])


class BuildLuaSocketCommandTests(unittest.TestCase):
    def test_linker_does_not_stamp_the_action_report_dependency_with_wall_time(self):
        def run(argv, **kwargs):
            if argv[0] == "readobj":
                return (
                    "Format: COFF-i386\nIMAGE_FILE_DLL\n"
                    "Export {\n  Name: luaL_checklstring\n}\nExport {\n  Name: lua_pcallk\n}\n"
                )
            if "-shared" in argv:
                self.assertIn("-Wl,--no-insert-timestamp", argv)
                raise RuntimeError("reached deterministic link command")
            return ""

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(build_luasocket, "extract"),
            patch.object(
                build_luasocket, "_toolchain_paths", return_value=("clang", "readobj", "dlltool")
            ),
            patch.object(build_luasocket, "checked_run", side_effect=run),
            self.assertRaisesRegex(RuntimeError, "reached deterministic link command"),
        ):
            work = Path(directory)
            build_luasocket._compile(
                work,
                {"luasocket.tar.gz": work / "socket", "lua.tar.gz": work / "lua"},
                work / "bin",
                work / "Lua5.3.3r.dll",
                work / "core.dll",
                work / "LICENSE.luasocket",
                10,
            )

    def test_failed_command_reports_tool_output(self):
        command = ["clang", "bad.c"]
        failure = subprocess.CalledProcessError(1, command, stderr="missing dependency\n")
        with (
            patch.object(build_luasocket.subprocess, "run", side_effect=failure),
            self.assertRaisesRegex(RuntimeError, "clang.*status 1: missing dependency"),
        ):
            build_luasocket.checked_run(command, timeout=10)

    def test_non_x86_lua_dll_is_rejected_before_compilation_or_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            lua_dll = work / "input" / "Lua5.3.3r.dll"
            output = work / "output" / "core.dll"
            license_path = output.parent / "LICENSE.luasocket"
            report = (
                "Format: COFF-x86-64\nIMAGE_FILE_DLL\n"
                "Export {\n  Ordinal: 1\n  Name: luaL_checklstring\n  RVA: 0x1000\n}\n"
                "Export {\n  Ordinal: 2\n  Name: lua_pcallk\n  RVA: 0x1001\n}\n"
            )
            with (
                patch.object(build_luasocket, "extract"),
                patch.object(
                    build_luasocket,
                    "_toolchain_paths",
                    return_value=("clang", "readobj", "dlltool"),
                ),
                patch.object(build_luasocket, "checked_run", return_value=report) as checked_run,
                self.assertRaisesRegex(RuntimeError, "expected an x86 DLL"),
            ):
                build_luasocket._compile(
                    work,
                    {"luasocket.tar.gz": work / "socket", "lua.tar.gz": work / "lua-archive"},
                    work / "toolchain",
                    lua_dll,
                    output,
                    license_path,
                    10,
                )
            checked_run.assert_called_once_with(
                ["readobj", "--file-headers", "--coff-exports", str(lua_dll)], cwd=work, timeout=10
            )
            self.assertFalse(output.parent.exists())


if __name__ == "__main__":
    unittest.main()
