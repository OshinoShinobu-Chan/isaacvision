"""Bounded multicover over raw, unverified original-room spawn candidates."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from heapq import heapify, heappop, heappush

from .exposures import EXPOSURE_CURSES
from .rooms import TARGETED_TYPES, VIEWPORTS

_Triple = tuple[int, int, int]
_LAYOUT_LIMIT = 16
_TIMES = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 2, 5, 8, 11, 14, 17)
_VIEW_SETTLE = 30


@dataclass(slots=True)
class _Layout:
    row: dict
    triples: frozenset[_Triple]
    alternatives: dict[_Triple, list[int]]
    tie: int
    views: int
    used: int = 0


def _points(row: dict) -> tuple[frozenset[_Triple], dict[_Triple, list[int]]]:
    # 007e5840 reads the raw entries; 007e7c20 picks one entry from a point.
    # Coalesce coincident points conservatively and never interpret candidate
    # weights/IDs as visibility or as evidence that any seed selects them.
    points = defaultdict(set)
    for point in row["spawn_points"]:
        choices = points[point["x"], point["y"]]
        choices.update((c["type"], c["variant"], c["subtype"]) for c in point["candidates"])
    singletons = {next(iter(choices)) for choices in points.values() if len(choices) == 1}
    alternatives = defaultdict(list)
    for index, choices in enumerate(points.values()):
        if len(choices) > 1:
            for triple in choices - singletons:
                alternatives[triple].append(index)
    return frozenset(singletons | alternatives.keys()), dict(alternatives)


def _assign(triple: _Triple, alternatives: dict, by_point: dict, by_triple: dict) -> bool:
    """Find an unused point without dropping a previously packed triple."""
    queue = [triple]
    parent = {}
    for candidate in queue:
        for point in alternatives[candidate]:
            if point in parent:
                continue
            parent[point] = candidate
            if point in by_point:
                queue.append(by_point[point])
                continue
            while point is not None:
                candidate = parent[point]
                by_point[point] = candidate
                previous = by_triple.get(candidate)
                by_triple[candidate] = point
                point = previous
            return True
    return False


def _pack(layout: _Layout, anchor: _Triple, active: set, weights: dict) -> list[_Triple]:
    wanted = layout.triples & active
    packed = list(wanted - layout.alternatives.keys())
    if layout.alternatives:
        # Prefer the rare anchor; then greedily add the most valuable triples
        # that admit a distinct point, moving previous assignments if needed.
        choices = sorted(wanted & layout.alternatives.keys(),
                         key=lambda t: (t != anchor, -weights[t], t))
        by_point, by_triple = {}, {}
        for triple in choices:
            if _assign(triple, layout.alternatives, by_point, by_triple):
                packed.append(triple)
    return sorted(packed)


def _inventory(inventory: dict, seed: int) -> tuple:
    groups = defaultdict(list)
    for row in sorted(inventory["rooms"], key=lambda r: (r["file"], r["index"])):
        groups[row["layout_sha256"]].append(row)

    layouts = []
    postings = defaultdict(list)
    totals = defaultdict(Counter)
    unaddressable, excluded = [], []
    seed_bytes = seed.to_bytes((seed.bit_length() + 8) // 8, "big", signed=True)
    for digest, rows in groups.items():
        original = rows[0]
        if any(any(row[key] != original[key] for key in ("shape", "split", "spawn_points"))
               for row in rows[1:]):
            raise ValueError(f"inconsistent original room layout {digest}")
        triples, alternatives = _points(original)
        counts = Counter()
        candidates = []
        for row in rows:
            room = {k: row[k] for k in ("file", "index", "type", "variant", "split")}
            counts["templates"] += 1
            if row.get("greedy") is True or row.get("mode") in ("greed", "greedier"):
                excluded.append({**room, "reason": "greed_mode"})
                counts["excluded_templates"] += 1
            elif row["type"] in TARGETED_TYPES or row["split"] == "targeted":
                excluded.append({**room, "reason": "targeted_only"})
                counts["excluded_templates"] += 1
            elif not row.get("destination") or row.get("load_gap"):
                unaddressable.append({
                    **room, "reason": row.get("load_gap") or "missing_destination",
                    "selected": row["selected"],
                })
                counts["unaddressable_templates"] += 1
            else:
                candidates.append(row)
                counts["addressable_templates"] += 1
                counts["baseline_templates"] += row["selected"]

        if candidates and triples:
            counts["addressable_layouts"] = 1
            row = min(candidates, key=lambda r: not r["selected"])
            tie = int.from_bytes(sha256(seed_bytes + digest.encode()).digest(), "big")
            for triple in triples:
                postings[triple].append(len(layouts))
            layouts.append(_Layout(row, triples, alternatives, tie, VIEWPORTS[row["shape"]]))
        for triple in triples:
            totals[triple].update(counts)

    return layouts, postings, totals, unaddressable, excluded


def _tick(layout: _Layout, round_no: int) -> int:
    settle = _VIEW_SETTLE if layout.views > 1 else 0
    return settle + (_TIMES[round_no] if layout.used or layout.row["selected"] else 0)


def _request(layout: _Layout, round_no: int, tick: int) -> dict:
    commands = []
    tags = ["原版模板补采", f"形状 {layout.row['shape']}", f"更新 {tick}"]
    if layout.views > 1:
        view = (layout.tie + layout.used) % layout.views
        commands.append(f"view {view}")
        tags.append(f"视口 {view+1}/{layout.views}")
    if layout.used or layout.row["selected"]:
        curse = EXPOSURE_CURSES[1 + (round_no // 2) % (len(EXPOSURE_CURSES) - 1)] if round_no % 2 else 0
        commands.append(f"curse {curse}")
        tags.append(f"诅咒干扰 {curse}" if curse else "无诅咒对照")
    else:
        tags.append("原版对照")
    return {"row": layout.row, "commands": commands, "tick": tick, "tags": tags}


def _choose(anchor: _Triple, postings: dict, layouts: list[_Layout], scores: list[int],
            active: set, weights: dict, round_no: int) -> tuple[int, int, list[_Triple]]:
    best_rank = None
    for index in postings[anchor]:
        layout = layouts[index]
        if layout.used == _LAYOUT_LIMIT:
            continue
        tick = _tick(layout, round_no)
        # The Lua job reaches arrange at update 75. The optimistic score
        # lets us skip matching when a room cannot beat the current winner.
        rank = (scores[index] * 1024 // (75 + tick), -layout.used,
                layout.row["selected"], layout.tie, -index)
        if best_rank is not None and rank <= best_rank:
            continue
        packed = None
        if layout.alternatives:
            packed = _pack(layout, anchor, active, weights)
            rank = (sum(weights[t] for t in packed) * 1024 // (75 + tick), *rank[1:])
            if best_rank is not None and rank <= best_rank:
                continue
        best_rank = rank
        best = index, tick, packed
    index, tick, packed = best
    return index, tick, sorted(layouts[index].triples & active) if packed is None else packed


def layout_requests(inventory: dict, seed: int, *,
                    repetitions: int = 16) -> tuple[list[dict], dict]:
    """Plan extra independent requests beyond the selected-room baseline.

    Use the non-Greed ``catalog()`` inventory after destination assignment.
    Each request references the original row (including its layout split).
    Derive a fresh generation seed for each request ordinal in a separate
    recipe seed domain. No game, rendering or visibility checks run here.

    ``repetitions`` is a per-regular-triple goal in 0..16. An original layout
    gets at most 16 additional requests across all its templates and triples.
    Each round scans only the candidate postings of still-active anchors.
    Report ``request_triples`` in request order; it records statistical
    planning assignments, never observations or training eligibility.
    """
    if type(seed) is not int or type(repetitions) is not int or not 0 <= repetitions <= 16:
        raise ValueError("expected an integer seed and repetitions in 0..16")

    layouts, postings, totals, unaddressable, excluded = _inventory(inventory, seed)
    live = {triple: len(indices) for triple, indices in postings.items()}
    requests, assignments, scheduled = [], [], Counter()
    for round_no in range(repetitions):
        # Even a scarce triple gets a chance in each round before hitting
        # the next repetition. Live layout counts change only on exhaustion.
        active = {triple for triple, count in live.items() if count}
        weights = {triple: (1 << 32) // live[triple] for triple in active}
        queue = [(live[triple], triple) for triple in active]
        heapify(queue)
        scores = [0] * len(layouts)
        for triple, weight in weights.items():
            for index in postings[triple]:
                scores[index] += weight
        while queue:
            count, anchor = heappop(queue)
            if anchor not in active or not count or count != live[anchor]:
                continue
            index, tick, packed = _choose(
                anchor, postings, layouts, scores, active, weights, round_no,
            )
            layout = layouts[index]
            requests.append(_request(layout, round_no, tick))
            assignments.append([list(triple) for triple in packed])
            active.difference_update(packed)
            scheduled.update(packed)
            layout.used += 1
            for triple in packed:
                for other in postings[triple]:
                    scores[other] -= weights[triple]
            if layout.used == _LAYOUT_LIMIT:
                for triple in layout.triples:
                    live[triple] -= 1
                    if triple in active and live[triple]:
                        heappush(queue, (live[triple], triple))

    coverage = []
    for triple, counts in sorted(totals.items()):
        regular = counts["templates"] > counts["excluded_templates"]
        goal = repetitions if regular else 0
        shortfall = goal - scheduled[triple]
        if not regular:
            status = "excluded_only"
        elif not counts["addressable_templates"]:
            status = "no_destination"
        elif not goal:
            status = "not_requested"
        else:
            status = "layout_limit" if shortfall else "requested"
        coverage.append({
            "triple": list(triple), **{key: counts[key] for key in (
                "templates", "addressable_templates", "addressable_layouts", "baseline_templates",
                "unaddressable_templates", "excluded_templates",
            )},
            "goal": goal, "scheduled": scheduled[triple], "shortfall": shortfall, "status": status,
        })
    return requests, {
        "status": "planned_candidates_only", "training_eligible": False, "repetitions": repetitions,
        "per_layout_limit": _LAYOUT_LIMIT, "requests": len(requests),
        "request_triples": assignments, "triple_coverage": coverage,
        "unaddressable": unaddressable, "excluded": excluded,
    }
