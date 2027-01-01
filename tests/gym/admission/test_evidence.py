"""Check the selected slot, not merely the save-select screen's preview pass."""

from pathlib import Path
from unittest.mock import patch

import pytest

from isaacvision.gym.admission.evidence import check_load, selected_slot
from isaacvision.gym.admission.session import RunVerifier, split_scope

_USER = "user"
_VERSION = "Binding of Isaac: Repentance v1.7.9b.J835"
_PATH = r"C:\users\user/Documents/My Games/Binding of Isaac Repentance/persistentgamedata1.dat"
_LOAD = [
    "Loading PersistentData 1 from local folder!",
    f"Loading Repentance PersistentGameData from disk: {_PATH}.",
    "Reading chunk 1",
    "Reading Achievements",
    "Done Reading Achievements",
    *(f"Reading chunk {i}" for i in range(2, 12)),
    "Done Reading Bestiary Counters",
    "Loading GameState 1 from local folder!",
]
_PREAMBLE = [
    _VERSION,
    "[warn] SteamCloud is either not available or disabled in Options.ini.",
    "Menu_Save loading slot drawings",
]
_OTHER_PREVIEWS = [
    "Loading PersistentData 2 from local folder!",
    _LOAD[1].replace("data1.dat", "data2.dat"),
    "No Repentance PersistentGameData, trying to import AB+ save.",
    "No AB+ save found! (example2.dat)",
    "No PersistentGameData found for any version of Isaac, creating new one.",
    "Cannot load GameState if PersistentData is missing!",
    "Loading PersistentData 3 from local folder!",
    _LOAD[1].replace("data1.dat", "data3.dat"),
    "No Repentance PersistentGameData, trying to import AB+ save.",
    "Cannot load GameState if PersistentData is missing!",
    "Menu Custom Challenge Init",
]
_PREVIEWS = [*_PREAMBLE, *_LOAD, *_OTHER_PREVIEWS]
_SELECTION = [*_PREVIEWS, *_LOAD]
_NEW = "RNG Start Seed: B911 99AC (1) [New, 1]"
_FIRST = [*_SELECTION, _NEW]
_RESET = "RNG Start Seed: B91Y 9THH (12345) [New, 1]"
_INSTANCE, _SAVE = "a" * 32, "b" * 64
_MARK = f"Lua Debug: [IV2] run 1 {_INSTANCE} {_SAVE}"
_SECOND = _MARK.replace("run 1 ", "run 2 ")


def _log(lines):
    return "".join(f"[INFO] - {line}\r\n" for line in lines).encode()


def test_local_slot_one_cold_start_and_fresh_log_entry_per_reset():
    proof = check_load(_log(_FIRST), _USER, 1, "B911 99AC")
    assert proof == {
        "version": _VERSION,
        "slot": 1,
        "storage": "local",
        "file": "persistentgamedata1.dat",
        "selection_line": len(_PREVIEWS) + 1,
        "new_run_line": len(_FIRST),
        "native_loads": 2,
        "chunks": 11,
    }
    check_load(_log([*_FIRST, _RESET]), _USER, 2, "B91Y 9THH")
    check_load(_log([*_FIRST, _RESET, _RESET]), _USER, 3, "B91Y 9THH")


@pytest.mark.parametrize(
    "lines",
    [
        [line for line in _SELECTION if line != _PREAMBLE[1]],
        [*_PREAMBLE, _PREAMBLE[1], *_SELECTION[len(_PREAMBLE) :]],
        [*_SELECTION, "SteamCloudFile::Write() exceeds buffer size"],
        [*_PREVIEWS[:-1], *_LOAD],  # May still be restoring the pre-preview slot
        [*_PREVIEWS[:-1], *_LOAD, _PREVIEWS[-1]],
        [*_PREVIEWS, _PREVIEWS[-1], *_LOAD],
        [*_PREAMBLE, _PREVIEWS[-1], *_SELECTION[len(_PREAMBLE) :]],
    ],
)
def test_require_local_storage_and_selection_after_preview_initialization(lines):
    with pytest.raises(ValueError):
        selected_slot(_log(lines), _USER)
    with pytest.raises(ValueError):
        check_load(_log([*lines, _NEW]), _USER, 1, "B911 99AC")


def test_empty_preview_needs_the_expected_path_and_cannot_hide_a_partial_load():
    preview = _OTHER_PREVIEWS
    for invalid in (
        [preview[0], *preview[2:]],
        [preview[0], preview[1].replace("data2.dat", "data3.dat"), *preview[2:]],
        [*preview[:2], "Reading chunk 1", *preview[2:]],
        [*preview[:3], "Reading chunk 1", *preview[3:]],
        [*preview[:5], *preview[6:]],
    ):
        log = _log([*_PREAMBLE, *_LOAD, *invalid, *_LOAD, _NEW])
        with pytest.raises(ValueError):
            check_load(log, _USER, 1, "B911 99AC")


@pytest.mark.parametrize(
    "tail",
    [
        [],
        [_RESET, _RESET],
        [_RESET.replace("New, 1", "New, 2")],
        [_RESET.replace("New", "Continue")],
        [_RESET.replace("12345", "12346")],
        [_RESET.replace("B91Y", "B911")],
        [_LOAD[0], _RESET],
        ["Loading PersistentData 1 from SteamCloud!", _RESET],
        [_RESET, "Loading PersistentData 2 from local folder!"],
        [_RESET, "RNG Victory Lap Start Seed: B911 99AC (1)"],
        [_RESET, "Loading GameState 1 from SteamCloud!"],
        [_RESET, "No PersistentGameData found for any version of Isaac, creating new one."],
        [_RESET, "[warn] GameState File: Checksum invalid!"],
        [_RESET, _VERSION],
    ],
)
def test_reject_stale_wrong_version_slot_and_seed(tail):
    with pytest.raises(ValueError):
        check_load(_log([*_FIRST, *tail]), _USER, 2, "B91Y 9THH")


def test_poll_never_admits_a_valid_startup_prefix_before_the_complete_selection():
    log = _log(_SELECTION)
    for end in range(len(_log(_PREVIEWS)), len(log)):
        assert selected_slot(log[:end], _USER) is False
    assert selected_slot(b"", _USER) is False
    assert selected_slot(log, _USER) is True
    assert selected_slot(log + b"[INFO] - [warn] PersistentGameData checksum", _USER) is False
    with pytest.raises(ValueError):
        check_load(_log(_FIRST)[:-1], _USER, 1, "B911 99AC")
    for start in (_NEW, "RNG Victory Lap Start Seed: B911 99AC (1)"):
        with pytest.raises(ValueError, match="game started"):
            selected_slot(log + _log([start])[:-1], _USER)


@pytest.mark.parametrize("version", [[], [_VERSION, _VERSION], [_VERSION.replace("J835", "J834")]])
def test_both_entry_points_require_the_exact_version_before_loading(version):
    lines = [*version, *_SELECTION[1:]]
    with pytest.raises(ValueError):
        selected_slot(_log(lines), _USER)
    with pytest.raises(ValueError):
        check_load(_log([*lines, _NEW]), _USER, 1, "B911 99AC")


@pytest.mark.parametrize("phase", ["preview", "selection"])
@pytest.mark.parametrize(
    "replacement",
    [
        [],
        [_LOAD[1].replace("user/", "other/"), *_LOAD[2:]],
        [_LOAD[1].replace("persistentgamedata1.dat", "rep_persistentgamedata1.dat"), *_LOAD[2:]],
        [_LOAD[1], *_LOAD[3:]],
        [*_LOAD[1:3], *_LOAD[3:5], *_LOAD[3:]],
        [*_LOAD[1:3], "Done Reading Achievements", "Reading Achievements", *_LOAD[5:]],
        [*_LOAD[1:-2], _LOAD[-1]],  # no bestiary completion
        [*_LOAD[1:-1], "Loading GameState 2 from local folder!"],
        [*_LOAD[1:3], "Different number of achievements 642/638", *_LOAD[3:]],
    ],
)
def test_both_entry_points_require_each_native_slot_one_load(phase, replacement):
    load = [_LOAD[0], *replacement]
    preview = load if phase == "preview" else _LOAD
    selection = load if phase == "selection" else _LOAD
    lines = [*_PREAMBLE, *preview, *_OTHER_PREVIEWS, *selection]
    if phase == "selection" and not replacement:
        assert selected_slot(_log(lines), _USER) is False
    else:
        with pytest.raises(ValueError):
            selected_slot(_log(lines), _USER)
    with pytest.raises(ValueError):
        check_load(_log([*lines, _NEW]), _USER, 1, "B911 99AC")


@pytest.mark.parametrize(
    "marker",
    [
        "[warn] GameState File persistentgamedata1.dat: Checksum invalid!",
        "[warn] PersistentGameData checksum invalid!",
        "[warn] Unsuported save version (probably an AB or Rebirth save)!",
        "Successfully imported from AB+!",
        "Loading PersistentGameData from Steam Cloud: rep_persistentgamedata2.dat.",
        "Saving PersistentGameData to Steam Cloud: rep_persistentgamedata2.dat.",
        "SteamCloud could not find or open rep_persistentgamedata2.dat.",
        "Loading GameState 2 from SteamCloud!",
    ],
)
def test_cloud_and_corruption_cannot_hide_even_in_other_slot_previews(marker):
    first_preview = len(_PREAMBLE) + 1
    second_preview = len(_PREAMBLE) + len(_LOAD) + 1
    selection = len(_PREVIEWS) + 1
    for pos in (0, first_preview, second_preview, selection, len(_SELECTION)):
        lines = [*_SELECTION[:pos], marker, *_SELECTION[pos:]]
        with pytest.raises(ValueError):
            selected_slot(_log(lines), _USER)
        with pytest.raises(ValueError):
            check_load(_log([*lines, _NEW]), _USER, 1, "B911 99AC")


def test_reject_ambiguous_slot_or_fallback_before_selection():
    for lines in (
        [*_PREVIEWS, "Loading PersistentData 2 from local folder!"],
        [*_PREVIEWS, _LOAD[0], "No Repentance PersistentGameData, trying to import AB+ save."],
        [*_SELECTION, "[warn] Cannot load GameState if PersistentData is missing!"],
        [*_SELECTION, _LOAD[0]],
    ):
        with pytest.raises(ValueError):
            selected_slot(_log(lines), _USER)
        with pytest.raises(ValueError):
            check_load(_log([*lines, _NEW]), _USER, 1, "B911 99AC")


@pytest.mark.parametrize("user", ["", "..", "a" * 65, "u/ser", "u\\ser", "u\nser", "user.", None])
def test_log_readers_reject_unsafe_user(user):
    with pytest.raises(ValueError, match="Wine user"):
        selected_slot(_log(_SELECTION), user)
    with pytest.raises(ValueError, match="Wine user"):
        check_load(_log(_FIRST), user, 1, "B911 99AC")


def test_log_readers_reject_bad_type_oversize_and_non_native_line_boundary():
    for log in ("log text", bytearray(), b" " * (16 * 1024 * 1024 + 1)):
        with pytest.raises(ValueError, match="log type or size"):
            selected_slot(log, _USER)
        with pytest.raises(ValueError, match="log type or size"):
            check_load(log, _USER, 1, "B911 99AC")
    altered = _log(_SELECTION).replace(b"\r\n[INFO] - Reading chunk 2", b"\x0bReading chunk 2")
    with pytest.raises(ValueError):
        selected_slot(altered, _USER)
    with pytest.raises(ValueError):
        check_load(altered + _log([_NEW]), _USER, 1, "B911 99AC")


_SCOPE = "SCOPE|1|0|1|0|0|0|1|0|10|B911 99AC|READY|1|mod".split("|")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (0, "OTHER"),
        (1, "2"),
        (2, "1"),
        (3, "0"),
        (3, "2"),
        (3, "3"),
        (3, "01"),
        (4, "1"),
        (5, "1"),
        (6, "-1"),
        (7, "2"),
        (8, "5"),
        (9, "0"),
        (10, "bad seed"),
    ],
)
def test_reject_wrong_mode_missing_fields_extra_players_and_bad_numbers(field, value):
    fields = _SCOPE.copy()
    fields[field] = value
    with pytest.raises(ValueError):
        split_scope(fields)
    with pytest.raises(ValueError):
        split_scope(_SCOPE[11:])


def test_log_must_extend_the_original_and_bind_each_reset_to_the_same_session():
    scope, reply = split_scope(_SCOPE)
    assert reply == ["READY", "1", "mod"]
    verifier = RunVerifier(Path("persistentgamedata1.dat"), _USER, "a" * 64, _INSTANCE, _SAVE)
    with (
        patch(
            "isaacvision.gym.admission.session.read_log", return_value=_log([*_FIRST, _MARK])
        ) as log,
        patch("isaacvision.gym.admission.session.read_replica", return_value=b"copy"),
        patch("isaacvision.gym.admission.session.menu_difficulty", return_value=1),
    ):
        proof = verifier.confirm(1, scope)
        assert proof["unlocked"] == 637
        assert proof["difficulty"] == 1
        assert proof["slot"] == 1
        assert (proof["instance"], proof["save_id"]) == (_INSTANCE, _SAVE)
        with pytest.raises(ValueError):
            verifier.confirm(1, scope)
        scope["seed"] = "B91Y 9THH"
        log.return_value = _log(["replacement", *_FIRST, _MARK, _RESET, _SECOND])
        with pytest.raises(ValueError):
            verifier.confirm(2, scope)
        log.return_value = _log([*_FIRST, _MARK, _RESET, _SECOND])
        assert verifier.confirm(2, scope)["run"] == 2
        verifier.recheck()
        log.return_value += _log(["Saving PersistentGameData to Steam Cloud: slot."])
        with pytest.raises(ValueError):
            verifier.recheck()


@pytest.mark.parametrize(
    "lines",
    [
        _FIRST,
        [*_FIRST, _SECOND],
        [*_FIRST, _MARK, _MARK],
        [*_SELECTION, _MARK, _NEW],
        [*_FIRST, _MARK.replace(_INSTANCE, "2" * 32)],
        [*_FIRST, _MARK.replace(_SAVE, "3" * 64)],
    ],
)
def test_native_log_requires_the_same_instance_and_save_after_its_new_run(lines):
    verifier = RunVerifier(Path("unused"), _USER, "a" * 64, _INSTANCE, _SAVE)
    with (
        patch("isaacvision.gym.admission.session.read_log", return_value=_log(lines)),
        pytest.raises(ValueError, match="instance"),
    ):
        verifier.confirm(1, split_scope(_SCOPE)[0])


@pytest.mark.parametrize(("key", "value"), [("controls", 0), ("paused", 1), ("tick", 9)])
def test_cold_start_must_already_be_controllable(key, value):
    scope, _ = split_scope(_SCOPE)
    scope[key] = value
    verifier = RunVerifier(Path("unused"), _USER, "a" * 64, _INSTANCE, _SAVE)
    with pytest.raises(ValueError):
        verifier.confirm(1, scope)
