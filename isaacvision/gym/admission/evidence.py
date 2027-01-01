"""Bind the private save selection and every new run to J835's native log."""

import re
from io import BytesIO

from ..bridge.protocol import game_seed
from .save import _MAX_LOG_BYTES

_VERSION = "Binding of Isaac: Repentance v1.7.9b.J835"
_LOCAL_ONLY = "[warn] SteamCloud is either not available or disabled in Options.ini."
_PREVIEWS_DONE = "Menu Custom Challenge Init"
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_SLOTS = (1, 2, 3, 1)
_LOCAL = "Loading PersistentData {} from local folder!"
_GAME_STATE = "Loading GameState {} from local folder!"
_SLOT_FILE = "Loading Repentance PersistentGameData from disk: "
_START = ("RNG Start Seed:", "RNG Victory Lap Start Seed:")
_NEW = re.compile(r"RNG Start Seed: ([A-Z0-9]{4} [A-Z0-9]{4}) \(([1-9][0-9]{0,9})\) \[New, 1\]")
_EVENTS = (
    "Reading chunk 1",
    "Reading Achievements",
    "Done Reading Achievements",
    *(f"Reading chunk {i}" for i in range(2, 12)),
    "Done Reading Bestiary Counters",
)
_LOAD_PREFIX = (
    _SLOT_FILE,
    "Reading chunk ",
    "Reading Achievements",
    "Done Reading Achievements",
    "Done Reading Bestiary Counters",
    "Loading GameState ",
)
_EMPTY_PREVIEW = (
    "no repentance persistentgamedata",
    "no persistentgamedata",
    "no ab persistentgamedata",
    "no ab+ persistentgamedata",
    "no ab+ save found!",
    "no ab save found!",
    "cannot load gamestate if persistentdata is missing",
    "starting with a clean save state",
)
_FAILURE = (
    "checksum invalid",
    "wrong file header",
    "unsuported save version",  # spelling in FUN_00881ee0
    "unsupported save version",
    "different number of ",
    "successfully imported",
    "persistentgamedata no filename supplied",
    "[warn] failed to open file.",
    "might be corrupt",
    "bad gamestate offset",
    "gamestate header is incorrect",
    "steamcloud",
    "steam cloud",
    "trying to import ab+ steam save",
)
_REJECT = re.compile("|".join(re.escape(marker) for marker in _FAILURE))


def _scan(log: bytes, user: str, *, starting: bool) -> tuple[int, int, int, str]:
    """Check the native records in physical line order and return selection/run evidence."""
    if type(log) is not bytes or len(log) > _MAX_LOG_BYTES:
        raise ValueError("invalid J835 log type or size")
    if type(user) is not str or len(user) > 64 or not _USER.fullmatch(user) or user.endswith("."):
        raise ValueError("invalid J835 Wine user")
    if not starting and not log.endswith(b"\n"):
        raise ValueError("missing or incomplete J835 log")

    # FUN_00881ee0 checks the native checksum before chunk 1. FUN_008b4500
    # reaches the GameState load only after the persistent data load.
    path = f"C:/users/{user}/Documents/My Games/Binding of Isaac Repentance"
    loads = {
        slot: (
            f"{_SLOT_FILE}{path}/persistentgamedata{slot}.dat.",
            *_EVENTS,
            _GAME_STATE.format(slot),
        )
        for slot in (1, 2, 3)
    }
    version = local_only = previews_done = False
    empty = False
    phase = event = selection = runs = last_start = 0
    expected = ()
    last_seed = ""
    for number, raw in enumerate(BytesIO(log), 1):
        line = raw.decode(errors="replace").removesuffix("\n").removesuffix("\r")
        line = line.removeprefix("[INFO] - ")
        if starting and line.startswith(_START):
            raise ValueError("game started before explicit difficulty selection")
        if not raw.endswith(b"\n"):
            # The game may still be writing a fault or a start after the load.
            return 0, 0, 0, ""

        if line.startswith("Binding of Isaac:"):
            if version or line != _VERSION:
                raise ValueError("missing or ambiguous J835 version")
            version = True
        elif line == _LOCAL_ONLY:
            # FUN_008ad610 reports the game's own storage decision after loading options.
            if not version or local_only or phase:
                raise ValueError("ambiguous J835 local storage check")
            local_only = True
        elif line == _PREVIEWS_DONE:
            # FUN_00930ba0 restores the previous slot before FUN_008df060 logs this
            # marker. Only a subsequent load is evidence of a new menu selection.
            if previews_done or phase != 3 or event != len(expected):
                raise ValueError("unexpected J835 menu initialization order")
            previews_done = True
        elif line.startswith("Loading PersistentData "):
            # Slot 1 must be fully loaded in both passes. Slots 2/3 can be empty,
            # but cannot conceal an interrupted or wrong load.
            if (
                not local_only
                or phase == len(_SLOTS)
                or (phase == 3 and not previews_done)
                or line != _LOCAL.format(_SLOTS[phase])
                or event != len(expected)
            ):
                raise ValueError("unexpected J835 slot order, storage or incomplete preview")
            expected = loads[_SLOTS[phase]]
            event = 0
            empty = False
            phase += 1
            if phase == len(_SLOTS):
                selection = number
        elif line.startswith(_LOAD_PREFIX):
            if empty or event == len(expected) or line.replace("\\", "/") != expected[event]:
                raise ValueError(f"failed or ambiguous J835 save load at line {number}")
            event += 1
        elif line.startswith(_START):
            match = _NEW.fullmatch(line)
            if not selection or event != len(expected) or not match:
                raise ValueError("unexpected J835 run type, slot or start before selection")
            last_seed = match[1]
            if game_seed(int(match[2])) != last_seed:
                raise ValueError("unexpected J835 run seed")
            last_start = number
            runs += 1
        else:
            message = line.casefold()
            detail = message.removeprefix("[warn] ")
            missing = detail.startswith(_EMPTY_PREVIEW)
            if _REJECT.search(message) or (missing and not (phase in (2, 3) and event == 1)):
                raise ValueError(
                    f"J835 rejected the local save or used a fallback at line {number}"
                )
            if missing:
                # FUN_00881bc0 logs the attempted disk path *before* opening
                # an empty preview. No chunk is valid after this failed open.
                if not empty and not detail.startswith("no repentance persistentgamedata"):
                    raise ValueError("missing initial J835 empty preview record")
                empty = True
                if detail.startswith("cannot load gamestate if persistentdata is missing"):
                    event = len(expected)

    return selection if event == len(expected) else 0, runs, last_start, last_seed


def selected_slot(log: bytes, user: str) -> bool:
    """Detect a complete, verified slot 1 selection before the first run starts."""
    selection, _, _, _ = _scan(log, user, starting=True)
    return bool(selection)


def check_load(log: bytes, user: str, run: int, seed: str) -> dict:
    """Require a verified local preview, selection and one fresh start per run."""
    if type(run) is not int or run < 1:
        raise ValueError("invalid J835 run number")
    selection, runs, last_start, last_seed = _scan(log, user, starting=False)
    if not selection:
        raise ValueError("missing or incomplete J835 slot 1 selection")
    if runs != run or last_seed != seed:
        raise ValueError("log and bridge disagree on new run count or seed")
    return {
        "version": _VERSION,
        "slot": 1,
        "storage": "local",
        "file": "persistentgamedata1.dat",
        "selection_line": selection,
        "new_run_line": last_start,
        "native_loads": 2,
        "chunks": 11,
    }
