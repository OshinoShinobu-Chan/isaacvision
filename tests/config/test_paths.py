"""Real file selection for readers and writers with different alias policies."""

import pytest

from isaacvision.config.paths import checked_path, nonprivate_path, resolve_nonprivate_path


@pytest.mark.parametrize(
    "name",
    [
        "remote",
        "Remote",
        "userdata",
        "compatdata",
        "OneDrive",
        "OneDrive - Studio",
        "Dropbox",
        "Nextcloud",
        "Steam/userdata/123/250900/remote",
        "SteamLibrary/steamapps/compatdata/250900",
        "Documents/My Games/Binding of Isaac Repentance",
        "prefix/drive_c/users/alice/Documents/My Games/Binding of Isaac Repentance",
        ".steam/steam/steamapps/common/The Binding of Isaac Rebirth",
        "tmp/Binding of Isaac Repentance",
    ],
)
def test_directory_names_do_not_identify_a_personal_location(tmp_path, name):
    path = tmp_path / "work" / name / "run.json"
    assert checked_path(path) == path
    assert nonprivate_path(path) == path


def test_missing_files_still_respect_the_alias_target(tmp_path, monkeypatch):
    cloud = tmp_path / "custom-sync"
    monkeypatch.setenv("OneDrive", str(cloud))
    alias = tmp_path / "file"
    alias.symlink_to(cloud / "missing.dat")
    for read in (resolve_nonprivate_path, checked_path):
        with pytest.raises(ValueError, match="outside personal cloud data"):
            read(alias)
    assert checked_path(tmp_path / "custom-sync-copy" / "file").name == "file"


def test_declared_cloud_root_and_its_target_are_protected(tmp_path, monkeypatch):
    target = tmp_path / "actual"
    target.mkdir()
    name = tmp_path / "local-alias"
    name.symlink_to(target, target_is_directory=True)
    monkeypatch.setenv("OneDriveCommercial", str(name))
    for directory in (name, target):
        with pytest.raises(ValueError, match="personal cloud"):
            checked_path(directory / "actions.json")


def test_active_steam_root_is_not_the_installation_or_an_unrelated_library(tmp_path, monkeypatch):
    steam = tmp_path / "client"
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(steam))
    game = steam / "steamapps/common/The Binding of Isaac Rebirth"
    assert checked_path(game) == game
    for private in ("userdata/123/250900/remote", "steamapps/compatdata/250900"):
        with pytest.raises(ValueError, match="personal cloud"):
            checked_path(steam / private / "file")
        other = tmp_path / "work" / private / "file"
        assert checked_path(other) == other


def test_relocated_steam_userdata_is_protected_at_both_locations(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    link = tmp_path / ".steam/steam/userdata"
    link.parent.mkdir(parents=True)
    target = tmp_path / "relocated"
    target.mkdir()
    link.symlink_to(target, target_is_directory=True)
    for root in (link, target):
        with pytest.raises(ValueError, match="personal cloud"):
            resolve_nonprivate_path(root / "123/250900/remote/save.dat")
    link.unlink()
    assert checked_path(target / "project") == target / "project"


def test_steam_and_wine_prefixes_only_protect_personal_data(tmp_path, monkeypatch):
    wine = tmp_path / "prefix"
    compat = tmp_path / "proton"
    monkeypatch.setenv("WINEPREFIX", str(wine))
    monkeypatch.setenv("STEAM_COMPAT_DATA_PATH", str(compat))
    saves = wine / "drive_c/users/alice/Documents/My Games"
    for root in (compat, saves / "Binding of Isaac Repentance"):
        with pytest.raises(ValueError, match="personal cloud"):
            checked_path(root / "slot.dat")
    assert checked_path(saves / "notes") == saves / "notes"
