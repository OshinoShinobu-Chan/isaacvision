"""Resolve synthetic Wine installations without running their commands."""

import hashlib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.diagnostics import runtime_identity


def _executable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0o700)
    return hashlib.sha256(data).hexdigest()


class RuntimeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        profile = self.root / "profile.toml"
        profile.write_text(
            '[paths]\nwine="wine"\ngame_dir="game"\n[admission]\nbaseline_file="baseline.dat"\n'
        )
        self.config = load_config(profile)
        self.enterContext(patch.dict("os.environ", PATH=str(self.root / "bin")))
        self.machine = self.enterContext(
            patch.object(runtime_identity.platform, "machine", return_value="x86_64")
        )

    def test_native_lookup_binds_selected_launcher_server_and_architecture(self):
        wine = _executable(self.root / "bin/wine", b"fixture wine")
        server = _executable(self.root / "bin/wineserver", b"fixture server")
        alternate = _executable(self.root / "bin/alternate-server", b"other server")
        self.assertEqual(
            runtime_identity.runtime_identity(self.config),
            {"machine": "x86_64", "wine_sha256": wine, "wineserver_sha256": server},
        )
        config = replace(
            self.config, paths=replace(self.config.paths, wineserver="alternate-server")
        )
        self.machine.return_value = "aarch64"
        self.assertEqual(
            runtime_identity.runtime_identity(config),
            {"machine": "aarch64", "wine_sha256": wine, "wineserver_sha256": alternate},
        )

    def test_wrapper_binds_configured_and_default_distribution_and_emulator(self):
        wrapper = self.root / "bin/wine-arm64"
        wrapper.parent.mkdir()
        wrapper.symlink_to(DEFAULT_CONFIG.parent / "tools/wine-arm64")
        self.machine.return_value = "aarch64"
        for configured in (False, True):
            with self.subTest(configured=configured):
                wine_home = (
                    self.root / "custom-wine" if configured else wrapper.parent / "wine-dist"
                )
                box64 = (
                    self.root / "custom-emulator/box64"
                    if configured
                    else wrapper.parent / "box64-build/box64"
                )
                config = replace(
                    self.config,
                    paths=replace(
                        self.config.paths,
                        wine="wine-arm64",
                        box64=box64 if configured else None,
                        wine_home=wine_home if configured else None,
                    ),
                )
                (wrapper.parent / "x86-libs/lib/x86_64-linux-gnu").mkdir(
                    parents=True, exist_ok=True
                )
                wine = wine_home / "bin/wine"
                server = wine_home / "bin/wineserver"
                expected = {
                    "machine": "aarch64",
                    "wine_sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest(),
                    "box64_sha256": _executable(box64, b"fixture box64"),
                    "wine_home_wine_sha256": _executable(wine, b"wrapped wine"),
                    "wine_home_wineserver_sha256": _executable(server, b"wrapped wineserver"),
                }
                expected["wineserver_sha256"] = expected["wine_home_wineserver_sha256"]
                identity = runtime_identity.runtime_identity(config)
                libraries_hash = identity.pop("x86_libs_sha256")
                self.assertRegex(libraries_hash, r"^[0-9a-f]{64}$")
                self.assertEqual(identity, expected)
                alternate = _executable(wrapper.parent / "alternate-server", b"overridden server")
                overridden = replace(
                    config, paths=replace(config.paths, wineserver="alternate-server")
                )
                self.assertEqual(
                    runtime_identity.runtime_identity(overridden),
                    dict(expected, wineserver_sha256=alternate, x86_libs_sha256=libraries_hash),
                )
                for key, path in (
                    ("box64_sha256", box64),
                    ("wine_home_wine_sha256", wine),
                    ("wine_home_wineserver_sha256", server),
                ):
                    with self.subTest(component=key):
                        new_digest = _executable(path, b"updated fixture")
                        self.assertNotEqual(new_digest, expected[key])
                        self.assertEqual(runtime_identity.runtime_identity(config)[key], new_digest)

    def _wrapper_config(self, libraries):
        wrapper = self.root / "bin/wine-arm64"
        wrapper.parent.mkdir()
        wrapper.symlink_to(DEFAULT_CONFIG.parent / "tools/wine-arm64")
        _executable(wrapper.parent / "box64-build/box64", b"fixture box64")
        _executable(wrapper.parent / "wine-dist/bin/wine", b"fixture Wine")
        _executable(wrapper.parent / "wine-dist/bin/wineserver", b"fixture wineserver")
        libraries.mkdir(parents=True)
        return replace(
            self.config, paths=replace(self.config.paths, wine="wine-arm64", x86_lib_dir=libraries)
        )

    def test_library_fingerprint_binds_relative_names_and_bytes_but_not_the_root_path(self):
        libraries = self.root / "libraries"
        config = self._wrapper_config(libraries)
        nested = libraries / "nested"
        nested.mkdir()
        library = nested / "libexample.so.1"
        library.write_bytes(b"fixture library")
        alias = libraries / "libexample.so"
        alias.symlink_to(library.relative_to(libraries))
        identity = runtime_identity.runtime_identity(config)

        moved = self.root / "relocated"
        libraries.rename(moved)
        config = replace(config, paths=replace(config.paths, x86_lib_dir=moved))
        self.assertEqual(runtime_identity.runtime_identity(config), identity)
        alias = moved / alias.name
        alias.rename(alias.with_name("librenamed.so"))
        self.assertNotEqual(runtime_identity.runtime_identity(config), identity)
        alias.with_name("librenamed.so").rename(alias)
        (moved / library.relative_to(libraries)).write_bytes(b"updated library")
        self.assertNotEqual(runtime_identity.runtime_identity(config), identity)

    def test_library_fingerprint_rejects_links_outside_the_tree(self):
        libraries = self.root / "libraries"
        config = self._wrapper_config(libraries)
        outside = self.root / "outside"
        outside.write_bytes(b"outside fixture")
        alias = libraries / "libexample.so"
        alias.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "library.*escape"):
            runtime_identity.runtime_identity(config)

    def test_library_fingerprint_has_entry_and_byte_limits(self):
        libraries = self.root / "libraries"
        config = self._wrapper_config(libraries)
        (libraries / "libone.so").write_bytes(b"fixture")
        (libraries / "libtwo.so").write_bytes(b"fixture")
        for name, limit, error in (
            ("_MAX_LIBRARY_ENTRIES", 1, "too many"),
            ("_MAX_LIBRARY_BYTES", 10, "byte limit"),
        ):
            with (
                self.subTest(limit=name),
                patch.object(runtime_identity, name, limit, create=True),
                self.assertRaisesRegex(ValueError, error),
            ):
                runtime_identity.runtime_identity(config)

    def test_unknown_server_implementation_fails_closed(self):
        _executable(self.root / "bin/wine", b"launcher fixture")
        with self.assertRaisesRegex(FileNotFoundError, "wineserver"):
            runtime_identity.runtime_identity(self.config)
