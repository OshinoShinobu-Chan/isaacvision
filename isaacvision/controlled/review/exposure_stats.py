"""Streaming exposure diagnostics for spawn requests and icon comparisons.

The counters never retain frames, crops, pixels or candidate images. They only
aggregate bounded keys and counts from validated per-frame diagnostics. They
are diagnostic accounting only and never certify semantic identities, visible
labels, coverage or training eligibility.
"""

from __future__ import annotations

import re

from .realization import REALIZATION_STATUSES, parse_scene

__all__ = ["ExposureStats"]

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,256}\Z")
_MAX_FRAMES = 100_000
_MAX_TRIPLES = 16_384
_MAX_GROUPS = 8_192
_MAX_ICON_TESTS = 400_000
_MAX_FRAME_ICON_TESTS = 4_096
_MAX_CANDIDATE_KEYS = 8_192
_MAX_INPUTS = 200_000
_MAX_CANDIDATE_INPUTS = 1_000_000
_MAX_TESTED = 1_000_000
_MAX_DRAWS = 128
_MAX_RGB = 854 * 480

_ICON_KEYS = frozenset((
    "primitive", "draws", "tested", "contribution", "location",
    "matches", "crop", "input_sha256",
))
_SPAWN_KEYS = frozenset(("format", "diagnostic_only", "training_eligible", "counts", "requests"))
_REQUEST_KEYS = frozenset(("index", "triple", "candidate_group_ids", "status"))
_STAGES = (
    "wanted",
    "spawned",
    "entity_retained",
    "animation_present",
    "tagged_group",
    "visible_candidate",
    "partial_candidate_groups",
)
_STATUS_INDEX = {status: index for index, status in enumerate(REALIZATION_STATUSES)}
_STAGE_INDEX = {stage: index for index, stage in enumerate(_STAGES)}
_NO_GROUPS = frozenset((
    "spawn_readback_conflict", "same_seed_ambiguity",
    "entity_changed_or_missing", "untagged_primitive",
))
_RETAINED = frozenset((
    "animation_missing", "untagged_primitive", "zero_contribution",
    "contributing_candidate",
))
_ANIMATED = frozenset(("untagged_primitive", "zero_contribution", "contributing_candidate"))
_TAGGED = frozenset(("zero_contribution", "contributing_candidate"))

_STATUS_STAGES = {}
for _status in REALIZATION_STATUSES:
    _reached = [_STAGE_INDEX["wanted"]]
    if _status != "spawn_readback_conflict":
        _reached.append(_STAGE_INDEX["spawned"])
    if _status in _RETAINED:
        _reached.append(_STAGE_INDEX["entity_retained"])
    if _status in _ANIMATED:
        _reached.append(_STAGE_INDEX["animation_present"])
    if _status in _TAGGED:
        _reached.append(_STAGE_INDEX["tagged_group"])
    if _status == "contributing_candidate":
        _reached.append(_STAGE_INDEX["visible_candidate"])
    _STATUS_STAGES[_status] = tuple(_reached)
_PARTIAL_STAGE = _STAGE_INDEX["partial_candidate_groups"]
del _status, _reached


def _int(value: object, where: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"invalid {where}")
    return value


def _token(value: object, where: str) -> str:
    if type(value) is not str or _TOKEN.fullmatch(value) is None:
        raise ValueError(f"invalid {where}")
    return value


def _crop(value: object) -> str:
    if type(value) is not dict:
        raise ValueError("invalid icon crop")
    frame_uid = value.get("frame_uid")
    if (type(frame_uid) is not str or not frame_uid or len(frame_uid) > 775
            or not frame_uid.isascii()):
        raise ValueError("invalid icon crop frame")
    _token(value.get("route"), "icon crop route")
    subject = value.get("subject")
    if type(subject) is not str or not subject or len(subject) > 512 or not subject.isascii():
        raise ValueError("invalid icon crop subject")
    view = value.get("view")
    if type(view) is not str or view not in ("A", "D"):
        raise ValueError("invalid icon crop view")
    selectors = value.get("selectors", {})
    if type(selectors) is not dict:
        raise ValueError("invalid icon crop selectors")
    return frame_uid


def _parse_groups(groups: object):
    if type(groups) is not dict or len(groups) > _MAX_GROUPS:
        raise ValueError("invalid diagnostic groups")
    changed = {}
    tests = []
    seen_primitives = set()
    frame_uid = None
    for group_id, entry in groups.items():
        _token(group_id, "diagnostic group id")
        if type(entry) is not dict:
            raise ValueError("invalid diagnostic group")
        changed[group_id] = _int(entry.get("changed_rgb"), "changed_rgb", maximum=_MAX_RGB)
        raw_tests = entry.get("icon_tests", ())
        if "icon_tests" in entry and type(raw_tests) is not list:
            raise ValueError("invalid icon_tests list")
        if len(tests) + len(raw_tests) > _MAX_FRAME_ICON_TESTS:
            raise ValueError("too many icon tests in frame")
        for test in raw_tests:
            if type(test) is not dict or set(test) != _ICON_KEYS:
                raise ValueError("invalid icon test fields")
            primitive = _token(test["primitive"], "icon primitive")
            if primitive in seen_primitives:
                raise ValueError("duplicate icon primitive")
            seen_primitives.add(primitive)
            draws = test["draws"]
            if (type(draws) is not list or not 1 <= len(draws) <= _MAX_DRAWS
                    or any(type(draw) is not int or not 0 <= draw <= 2**31 - 1 for draw in draws)
                    or len(set(draws)) != len(draws)):
                raise ValueError("invalid icon draws")
            tested = _int(test["tested"], "tested", minimum=1, maximum=_MAX_TESTED)
            contribution = test["contribution"]
            if type(contribution) is not dict:
                raise ValueError("invalid icon contribution")
            _int(contribution.get("changed_rgb"), "icon contribution changed_rgb",
                 minimum=1, maximum=_MAX_RGB)
            _token(test["location"], "icon location")
            matches = test["matches"]
            if (type(matches) is not list or not 1 <= len(matches) <= tested
                    or any(_token(key, "icon match key") is None for key in matches)
                    or len(set(matches)) != len(matches)):
                raise ValueError("invalid icon matches")
            uid = _crop(test["crop"])
            if frame_uid is None:
                frame_uid = uid
            elif uid != frame_uid:
                raise ValueError("mixed frames in one icon diagnostic")
            sha = test["input_sha256"]
            if type(sha) is not str or _SHA256.fullmatch(sha) is None:
                raise ValueError("invalid icon input_sha256")
            tests.append((tuple(matches), bytes.fromhex(sha)))
    return changed, tests


def _parse_spawn(scene_triples, spawn, groups):
    if type(spawn) is not dict or set(spawn) != _SPAWN_KEYS:
        raise ValueError("invalid spawn realization fields")
    if spawn["format"] != "iv-spawn-realization/1":
        raise ValueError("invalid spawn realization format")
    if spawn["diagnostic_only"] is not True or spawn["training_eligible"] is not False:
        raise ValueError("invalid spawn realization status flags")
    raw_counts = spawn["counts"]
    if type(raw_counts) is not dict or set(raw_counts) != set(REALIZATION_STATUSES):
        raise ValueError("invalid spawn realization counts")
    declared = [
        _int(raw_counts[status], f"spawn count {status}") for status in REALIZATION_STATUSES
    ]
    requests = spawn["requests"]
    if type(requests) is not list or len(requests) != len(scene_triples):
        raise ValueError("spawn requests do not match scene commands")
    measured = [0] * len(REALIZATION_STATUSES)
    parsed = []
    for index, request in enumerate(requests):
        if type(request) is not dict or set(request) != _REQUEST_KEYS:
            raise ValueError("invalid spawn request fields")
        if _int(request["index"], "spawn request index") != index:
            raise ValueError("spawn request index mismatch")
        triple = request["triple"]
        if (type(triple) is not list or len(triple) != 3
                or any(type(value) is not int for value in triple)):
            raise ValueError("invalid spawn request triple")
        triple = tuple(triple)
        if triple != scene_triples[index]:
            raise ValueError("spawn request triple does not match scene")
        status = request["status"]
        if type(status) is not str or status not in _STATUS_INDEX:
            raise ValueError("invalid spawn request status")
        ids = request["candidate_group_ids"]
        if (type(ids) is not list or any(type(key) is not str for key in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("invalid spawn candidate groups")
        for group_id in ids:
            if group_id not in groups:
                raise ValueError("spawn candidate group not in diagnostics")
        values = [groups[group_id] for group_id in ids]
        if status in _NO_GROUPS and ids:
            raise ValueError("spawn status cannot name candidate groups")
        if status == "zero_contribution" and (not values or any(values)):
            raise ValueError("zero_contribution requires hidden candidate groups")
        if status == "contributing_candidate" and (not values or not any(values)):
            raise ValueError("contributing_candidate requires a contributing group")
        partial = status == "contributing_candidate" and any(value == 0 for value in values)
        status_index = _STATUS_INDEX[status]
        measured[status_index] += 1
        parsed.append((triple, status_index, partial))
    if declared != measured:
        raise ValueError("spawn counts disagree with requests")
    return parsed


class ExposureStats:
    """Aggregate per-frame spawn realization and icon comparison diagnostics.

    The class is a bounded streaming accumulator. Each successful ``add`` call
    represents one independent audited frame; repeated commands or icon tests
    inside that frame count once for frame counters. Only keys, digests and
    counters are retained, never frames, crops, pixels or candidate images.
    The summary is diagnostic accounting only: candidate matches, nonzero
    draw contributions and internal identifiers are not labels, visual
    identities, verified coverage or training eligibility.

    Notes:
        Every ``add`` validates the complete scene/diagnostic pair and stages
        all deltas before changing state, so rejected input leaves prior totals
        untouched. Spawn requests must match scene spawn commands in order and
        realization counts must agree with the request statuses. Icon tests
        require the contract ``input_sha256`` (64 lowercase hex covering route
        and final model input); distinct inputs are deduplicated by that value.
        Counts and entry cardinalities are bounded and fail closed without
        partial commits.

    Attributes:
        None.
    """

    def __init__(self):
        """Initialize empty counters without accepting any frame yet."""
        self._frames = 0
        self._spawn_requests = 0
        self._spawn_frames = 0
        self._spawn_statuses = [0] * len(REALIZATION_STATUSES)
        self._spawn_by_triple = {}
        self._icon_tests = 0
        self._icon_frames = 0
        self._icon_unique = 0
        self._icon_ambiguous = 0
        self._icon_inputs = set()
        self._icon_candidate_inputs = 0
        self._icon_by_candidate = {}

    def add(self, scene: dict, diag: dict) -> None:
        """Validate and consume one frame of ``audit._inspect`` diagnostics.

        Args:
            scene: Scene mapping accepted by ``game._validate`` containing the
                ordered spawn commands whose triples are being aggregated.
            diag: Same-frame ``audit._inspect`` result with ``groups`` and
                ``spawn`` realization fields. Every icon test must include
                ``input_sha256`` as 64 lowercase hexadecimal characters.

        Raises:
            ValueError: If the scene, realization counts/requests, group
                structures, icon tests, numeric types, cross-field constraints
                or configured entry limits are invalid.
        """
        _, _, triples = parse_scene(scene)
        if type(diag) is not dict:
            raise ValueError("diagnostic frame must be a mapping")
        groups, icon_tests = _parse_groups(diag.get("groups"))
        requests = _parse_spawn(triples, diag.get("spawn"), groups)

        # Stage all per-frame deltas before checking capacity or committing.
        triple_delta = {}
        status_delta = [0] * len(REALIZATION_STATUSES)
        for triple, status_index, partial in requests:
            delta = triple_delta.get(triple)
            if delta is None:
                delta = [0, [0] * len(REALIZATION_STATUSES), [0] * len(_STAGES), 0]
                triple_delta[triple] = delta
            delta[0] += 1
            delta[1][status_index] += 1
            status_delta[status_index] += 1
            for stage_index in _STATUS_STAGES[REALIZATION_STATUSES[status_index]]:
                delta[2][stage_index] += 1
                delta[3] |= 1 << stage_index
            if partial:
                delta[2][_PARTIAL_STAGE] += 1
                delta[3] |= 1 << _PARTIAL_STAGE

        candidate_delta = {}
        local_inputs = set()
        unique_tests = ambiguous_tests = 0
        for matches, sha in icon_tests:
            unique = len(matches) == 1
            if unique:
                unique_tests += 1
            else:
                ambiguous_tests += 1
            local_inputs.add(sha)
            for key in matches:
                delta = candidate_delta.get(key)
                if delta is None:
                    delta = [0, 0, False, False, set()]
                    candidate_delta[key] = delta
                delta[0 if unique else 1] += 1
                delta[2 if unique else 3] = True
                delta[4].add(sha)

        if self._frames >= _MAX_FRAMES:
            raise ValueError("exposure stats frame limit exceeded")
        new_triples = sum(triple not in self._spawn_by_triple for triple in triple_delta)
        if len(self._spawn_by_triple) + new_triples > _MAX_TRIPLES:
            raise ValueError("exposure stats triple limit exceeded")
        if self._icon_tests + len(icon_tests) > _MAX_ICON_TESTS:
            raise ValueError("exposure stats icon test limit exceeded")
        new_candidates = sum(
            key not in self._icon_by_candidate for key in candidate_delta
        )
        if len(self._icon_by_candidate) + new_candidates > _MAX_CANDIDATE_KEYS:
            raise ValueError("exposure stats icon key limit exceeded")
        new_inputs = sum(sha not in self._icon_inputs for sha in local_inputs)
        if len(self._icon_inputs) + new_inputs > _MAX_INPUTS:
            raise ValueError("exposure stats icon input limit exceeded")
        new_candidate_inputs = 0
        for key, delta in candidate_delta.items():
            existing = self._icon_by_candidate.get(key)
            current = existing["inputs"] if existing is not None else ()
            new_candidate_inputs += sum(sha not in current for sha in delta[4])
        if self._icon_candidate_inputs + new_candidate_inputs > _MAX_CANDIDATE_INPUTS:
            raise ValueError("exposure stats candidate input limit exceeded")

        # Commit after every validation and capacity check has succeeded.
        self._frames += 1
        if requests:
            self._spawn_frames += 1
            self._spawn_requests += len(requests)
            for index, count in enumerate(status_delta):
                self._spawn_statuses[index] += count
        for triple, delta in triple_delta.items():
            entry = self._spawn_by_triple.get(triple)
            if entry is None:
                entry = {
                    "requested": 0, "frames": 0,
                    "statuses": [0] * len(REALIZATION_STATUSES),
                    "stages": [0] * len(_STAGES),
                    "stage_frames": [0] * len(_STAGES),
                }
                self._spawn_by_triple[triple] = entry
            entry["requested"] += delta[0]
            entry["frames"] += 1
            for index, count in enumerate(delta[1]):
                entry["statuses"][index] += count
            for index, count in enumerate(delta[2]):
                entry["stages"][index] += count
            mask = delta[3]
            for index in range(len(_STAGES)):
                if mask & (1 << index):
                    entry["stage_frames"][index] += 1

        if icon_tests:
            self._icon_frames += 1
            self._icon_tests += len(icon_tests)
            self._icon_unique += unique_tests
            self._icon_ambiguous += ambiguous_tests
            self._icon_inputs.update(local_inputs)
            for key, delta in candidate_delta.items():
                entry = self._icon_by_candidate.get(key)
                if entry is None:
                    entry = {
                        "unique_matches": 0, "ambiguous_matches": 0,
                        "frames": 0, "unique_match_frames": 0,
                        "ambiguous_match_frames": 0, "inputs": set(),
                    }
                    self._icon_by_candidate[key] = entry
                entry["unique_matches"] += delta[0]
                entry["ambiguous_matches"] += delta[1]
                entry["frames"] += 1
                entry["unique_match_frames"] += int(delta[2])
                entry["ambiguous_match_frames"] += int(delta[3])
                self._icon_candidate_inputs += sum(
                    sha not in entry["inputs"] for sha in delta[4]
                )
                entry["inputs"].update(delta[4])

    def summary(self) -> dict:
        """Return a fresh JSON-ready snapshot of bounded exposure counters.

        Returns:
            Mapping with ``format`` (``"iv-exposure-stats/1"``),
            ``diagnostic_only=True``, ``training_eligible=False``, committed
            ``frames``, per-status/per-triple ``spawn`` counts (requested
            command totals separated from distinct frame counts and derived
            provable stage counts) and ``icons`` comparison counts keyed by
            candidate match key (unique/ambiguous matches, frame counts and
            deduplicated actual input counts). Returned mappings and lists are
            independent copies.
        """
        return {
            "format": "iv-exposure-stats/1",
            "diagnostic_only": True,
            "training_eligible": False,
            "frames": self._frames,
            "spawn": {
                "requests": self._spawn_requests,
                "frames": self._spawn_frames,
                "statuses": {
                    status: self._spawn_statuses[index]
                    for index, status in enumerate(REALIZATION_STATUSES)
                },
                "by_triple": [
                    {
                        "triple": list(triple),
                        "requested": entry["requested"],
                        "frames": entry["frames"],
                        "statuses": {
                            status: entry["statuses"][index]
                            for index, status in enumerate(REALIZATION_STATUSES)
                        },
                        "stages": {
                            stage: entry["stages"][index]
                            for index, stage in enumerate(_STAGES)
                        },
                        "stage_frames": {
                            stage: entry["stage_frames"][index]
                            for index, stage in enumerate(_STAGES)
                        },
                    }
                    for triple, entry in sorted(self._spawn_by_triple.items())
                ],
            },
            "icons": {
                "tests": self._icon_tests,
                "frames": self._icon_frames,
                "unique_matches": self._icon_unique,
                "ambiguous_matches": self._icon_ambiguous,
                "distinct_inputs": len(self._icon_inputs),
                "by_candidate": {
                    key: {
                        "tests": entry["unique_matches"] + entry["ambiguous_matches"],
                        "unique_matches": entry["unique_matches"],
                        "ambiguous_matches": entry["ambiguous_matches"],
                        "frames": entry["frames"],
                        "unique_match_frames": entry["unique_match_frames"],
                        "ambiguous_match_frames": entry["ambiguous_match_frames"],
                        "distinct_inputs": len(entry["inputs"]),
                    }
                    for key, entry in sorted(self._icon_by_candidate.items())
                },
            },
        }
