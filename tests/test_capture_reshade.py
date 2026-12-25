import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.capture import reshade


class ReshadeInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.game = Path(self.temp.name) / "game"
        self.game.mkdir()

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest().upper()

    def write_dll(self, payload=b"official reshade dll", expected=None):
        path = self.game / "opengl32.dll"
        path.write_bytes(payload)
        return expected if expected is not None else self.sha(path)

    def write_ini(self, text, encoding="utf-8"):
        path = self.game / "ReShade.ini"
        path.write_bytes(text.encode(encoding))
        return path

    def snapshot(self):
        result = {}
        for path in sorted(self.game.rglob("*")):
            relative = path.relative_to(self.game).as_posix()
            result[relative] = None if path.is_dir() else path.read_bytes()
        return result

    def inspect(self, expected):
        return reshade.inspect_reshade(self.game, expected, self.sha)

    def test_clean_directory_returns_install(self):
        self.assertEqual(self.inspect("0" * 64), "install")

    def test_clean_ignores_target_addon_and_observer_mod(self):
        (self.game / "IsaacVision.addon32").write_bytes(b"target")
        mod = self.game / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        (mod / "main.lua").write_bytes(b"-- observer")
        before = self.snapshot()
        self.assertEqual(self.inspect("0" * 64), "install")
        self.assertEqual(self.snapshot(), before)

    def test_reuse_with_user_config_sidecars_shaders_and_other_addons(self):
        expected = self.write_dll()
        self.write_ini(
            "; user configuration, intentionally different from the template\n"
            "[GENERAL]\nCustomOption=keep\n"
            "[ADDON]\nAddonPath=.\\\nDisabledAddons=Other.addon32\n"
            "[OVERLAY]\nShowFPS=1\n"
        )
        (self.game / "ReShade.log").write_bytes(b"log")
        (self.game / "ReShadePreset.ini").write_bytes(b"[preset]\n")
        shaders = self.game / "reshade-shaders"
        (shaders / "Shaders").mkdir(parents=True)
        (shaders / "Shaders/custom.fx").write_bytes(b"// shader")
        (self.game / "Other.addon").write_bytes(b"addon")
        (self.game / "Other.addon32").write_bytes(b"addon32")
        (self.game / "IsaacVision.addon32").write_bytes(b"target")
        before = self.snapshot()
        self.assertEqual(self.inspect(expected), "reuse")
        self.assertEqual(self.snapshot(), before)

    def test_reuse_without_ini_and_with_lowercase_expected_hash(self):
        expected = self.write_dll().lower()
        before = self.snapshot()
        self.assertEqual(self.inspect(expected), "reuse")
        self.assertEqual(self.snapshot(), before)

    def test_reuse_requires_exact_search_directory(self):
        expected = self.write_dll()
        for value in (".", ".\\", str(self.game)):
            with self.subTest(value=value):
                self.write_ini(f"[ADDON]\nAddonPath={value}\n")
                before = self.snapshot()
                self.assertEqual(self.inspect(expected), "reuse")
                self.assertEqual(self.snapshot(), before)
        self.write_ini("[ADDON]\nAddonPath=.\\addons\n")
        with self.assertRaisesRegex(RuntimeError, "子目录"):
            self.inspect(expected)

    def test_utf16_ini_and_keys_outside_addon_section_are_handled(self):
        expected = self.write_dll()
        self.write_ini(
            "[GENERAL]\nAddonPath=C:\\outside\nDisabledAddons=IsaacVision.addon32\n",
            encoding="utf-16",
        )
        self.assertEqual(self.inspect(expected), "reuse")
        self.write_ini("[ADDON]\nAddonPath=.\nDisabledAddons=\n", encoding="utf-16")
        self.assertEqual(self.inspect(expected), "reuse")

    def test_addon_path_outside_game_is_rejected_with_setting_and_preserved(self):
        expected = self.write_dll()
        outside = Path(self.temp.name) / "outside-addons"
        for value in ("..\\outside-addons", str(outside)):
            with self.subTest(value=value):
                self.write_ini(f"[ADDON]\nAddonPath={value}\n")
                before = self.snapshot()
                with self.assertRaises(RuntimeError) as caught:
                    self.inspect(expected)
                message = str(caught.exception)
                self.assertIn("AddonPath", message)
                self.assertIn("游戏目录之外", message)
                self.assertEqual(self.snapshot(), before)

    def test_addon_path_environment_variable_is_rejected_as_ambiguous(self):
        expected = self.write_dll()
        self.write_ini("[ADDON]\nAddonPath=%TEMP%\\addons\n")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        message = str(caught.exception)
        self.assertIn("AddonPath", message)
        self.assertIn("环境变量", message)
        self.assertEqual(self.snapshot(), before)

    def test_disabled_addons_containing_isaacvision_is_rejected(self):
        expected = self.write_dll()
        self.write_ini(
            "[ADDON]\nAddonPath=.\nDisabledAddons=Other.addon32, isaacvision.addon32\n"
        )
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        message = str(caught.exception)
        self.assertIn("DisabledAddons", message)
        self.assertIn("IsaacVision", message)
        self.assertEqual(self.snapshot(), before)

    def test_disabled_addons_for_other_addons_is_allowed(self):
        expected = self.write_dll()
        self.write_ini("[ADDON]\nDisabledAddons=Other@Other.addon32,Third.addon\n")
        self.assertEqual(self.inspect(expected), "reuse")

    def test_reshade_native_disabled_addon_names(self):
        expected = self.write_dll()
        for name in ("IsaacVision", "Display Name@IsaacVision.addon32", "@IsaacVision.addon32"):
            self.write_ini(f"[ADDON]\nDisabledAddons=Other@other.addon,{name}\n")
            with self.assertRaisesRegex(RuntimeError, "DisabledAddons"):
                self.inspect(expected)

    def test_wildcard_disabled_addons_is_rejected_safely(self):
        expected = self.write_dll()
        self.write_ini("[ADDON]\nDisabledAddons=*\n")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        message = str(caught.exception)
        self.assertIn("DisabledAddons", message)
        self.assertIn("通配符", message)
        self.assertEqual(self.snapshot(), before)

    def test_undecodable_ini_is_rejected_without_changes(self):
        expected = self.write_dll()
        ini = self.game / "ReShade.ini"
        ini.write_bytes(b"[ADDON]\nAddonPath=\xff\x80\n")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        self.assertIn("ReShade.ini", str(caught.exception))
        self.assertEqual(self.snapshot(), before)

    def test_duplicate_or_malformed_addon_config_is_rejected(self):
        expected = self.write_dll()
        cases = {
            "duplicate_section": "[ADDON]\nAddonPath=.\n[ADDON]\nAddonPath=.\n",
            "duplicate_key": "[ADDON]\nAddonPath=.\nAddonPath=.\n",
            "missing_equals": "[ADDON]\nAddonPath\n",
            "malformed_header": "[ADDON\nAddonPath=.\n",
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                self.write_ini(text)
                before = self.snapshot()
                with self.assertRaises(RuntimeError) as caught:
                    self.inspect(expected)
                self.assertIn("ReShade.ini", str(caught.exception))
                self.assertEqual(self.snapshot(), before)

    def test_mismatched_dll_is_rejected_without_calling_it_confirmed_reshade(self):
        expected = self.write_dll(b"third party or wrong architecture")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect("0" * 64)
        message = str(caught.exception)
        self.assertIn("opengl32.dll", message)
        self.assertIn("SHA256", message)
        self.assertIn("可能是", message)
        self.assertIn("未改动任何文件", message)
        self.assertEqual(self.snapshot(), before)
        self.assertNotEqual(expected, "0" * 64)

    def test_leftover_reshade_files_without_dll_are_rejected(self):
        self.write_ini("[GENERAL]\n")
        (self.game / "ReShade.log").write_bytes(b"log")
        (self.game / "ReShadePreset.ini").write_bytes(b"preset")
        shaders = self.game / "reshade-shaders"
        shaders.mkdir()
        (self.game / "User.addon").write_bytes(b"addon")
        (self.game / "User.addon32").write_bytes(b"addon32")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect("0" * 64)
        message = str(caught.exception)
        for name in (
            "ReShade.ini", "ReShade.log", "ReShadePreset.ini",
            "reshade-shaders", "User.addon", "User.addon32",
        ):
            self.assertIn(name, message)
        self.assertIn("残留", message)
        self.assertIn("未改动任何文件", message)
        self.assertEqual(self.snapshot(), before)

    def test_proxy_conflicts_are_rejected_with_or_without_valid_dll(self):
        conflict = self.game / "dxgi.dll"
        conflict.write_bytes(b"possible other overlay proxy")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect("0" * 64)
        message = str(caught.exception)
        self.assertIn("dxgi.dll", message)
        self.assertIn("冲突", message)
        self.assertEqual(self.snapshot(), before)

        expected = self.write_dll()
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        message = str(caught.exception)
        self.assertIn("dxgi.dll", message)
        self.assertIn("冲突", message)
        self.assertEqual(self.snapshot(), before)

    def test_non_regular_opengl32_is_rejected(self):
        (self.game / "opengl32.dll").mkdir()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect("0" * 64)
        message = str(caught.exception)
        self.assertIn("opengl32.dll", message)
        self.assertIn("普通文件", message)
        self.assertIn("未改动任何文件", message)
        self.assertTrue((self.game / "opengl32.dll").is_dir())

    def test_linked_opengl32_is_rejected_without_hashing(self):
        self.write_dll(b"official reshade dll")
        calls = []

        def sha(path):
            calls.append(path)
            return hashlib.sha256(path.read_bytes()).hexdigest().upper()

        real_lstat = reshade._lstat

        def fake_lstat(path):
            info = real_lstat(path)
            if path.name == "opengl32.dll" and info is not None:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return info

        with patch.object(reshade, "_lstat", side_effect=fake_lstat):
            with self.assertRaises(RuntimeError) as caught:
                reshade.inspect_reshade(self.game, "0" * 64, sha)
        self.assertIn("opengl32.dll", str(caught.exception))
        self.assertIn("重解析点", str(caught.exception))
        self.assertEqual(calls, [])

    def test_linked_or_non_regular_reuse_sidecars_are_rejected(self):
        expected = self.write_dll()
        self.write_ini("[ADDON]\nAddonPath=.\n")
        (self.game / "ReShade.log").write_bytes(b"log")
        (self.game / "User.addon").write_bytes(b"addon")
        shaders = self.game / "reshade-shaders"
        shaders.mkdir()
        real_lstat = reshade._lstat

        for target_name, key in (
            ("ReShade.ini", "ReShade.ini"),
            ("ReShade.log", "ReShade.log"),
            ("reshade-shaders", "reshade-shaders"),
            ("User.addon", "User.addon"),
        ):
            with self.subTest(target=target_name):
                def fake_lstat(path, target_name=target_name):
                    info = real_lstat(path)
                    if path.name == target_name and info is not None:
                        return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
                    return info

                before = self.snapshot()
                with patch.object(reshade, "_lstat", side_effect=fake_lstat):
                    with self.assertRaises(RuntimeError) as caught:
                        self.inspect(expected)
                message = str(caught.exception)
                self.assertIn(key, message)
                self.assertIn("链接", message)
                self.assertIn("未改动任何文件", message)
                self.assertEqual(self.snapshot(), before)

    def test_non_regular_ini_log_and_shaders_are_rejected(self):
        expected = self.write_dll()
        (self.game / "ReShade.ini").mkdir()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        self.assertIn("ReShade.ini", str(caught.exception))
        (self.game / "ReShade.ini").rmdir()

        (self.game / "ReShade.log").mkdir()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        self.assertIn("ReShade.log", str(caught.exception))
        (self.game / "ReShade.log").rmdir()

        (self.game / "reshade-shaders").write_bytes(b"not a directory")
        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            self.inspect(expected)
        self.assertIn("reshade-shaders", str(caught.exception))
        self.assertEqual(self.snapshot(), before)

    def test_hash_callback_failure_is_reported_safely(self):
        self.write_dll()

        def broken_sha(path):
            raise OSError("access denied")

        before = self.snapshot()
        with self.assertRaises(RuntimeError) as caught:
            reshade.inspect_reshade(self.game, "0" * 64, broken_sha)
        message = str(caught.exception)
        self.assertIn("SHA256", message)
        self.assertIn("未改动任何文件", message)
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
