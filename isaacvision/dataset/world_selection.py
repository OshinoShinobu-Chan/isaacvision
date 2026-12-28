"""Limit controlled B winners by measured model-grid load, independent of the recipe."""

from collections import Counter
from functools import lru_cache

from . import coverage, views

_AXES = (("x_min", views.FRAME_WIDTH), ("y_min", views.FRAME_HEIGHT),
         ("x_max", views.FRAME_WIDTH), ("y_max", views.FRAME_HEIGHT))


def _box(item):
    box = item.get("box") if type(item) is dict else None
    if type(box) is not dict or box.keys() != {key for key, _ in _AXES}:
        raise ValueError("missing controlled detector box")
    edges = []
    for key, size in _AXES:
        v = box[key]
        if type(v) not in (int, float) or not 0 <= v <= 1 or round(v * size) / size != v:
            raise ValueError("controlled detector edge outside the model grid")
        edges.append(round(v * size))
    return views.validate_pixel_box(tuple(edges))


def measure(item):
    """Derive a bin and ranking features from the projected B labels.

    The local projector and domain certifier still verify all task evidence.
    Selection features depend on complete geometry and lane presence;
    diagnostic conditions such as door transitions do not affect ranking.
    """
    labels = item["supervision"].get("labels")
    lanes = labels.get("world") if type(labels) is dict else None
    if (item["subject"] != "frame" or item["route"] != "world"
            or type(lanes) is not dict or lanes.keys() != set(coverage.WORLD_LANES)
            or any(type(items) is not list for items in lanes.values())):
        raise ValueError("controlled B requires all 21 detector lanes")
    boxes = {k: [_box(x) for x in lane] for k, lane in lanes.items()}
    n = sum(map(len, boxes.values()))
    # Overlap is quadratic. Once N itself reaches the final threshold
    # neither overlap nor the other non-negative terms can change the bin.
    last = len(coverage.WORLD_BIN_THRESHOLDS)
    level = last if n >= coverage.WORLD_BIN_THRESHOLDS[-1] else coverage.world_load(boxes)["bin"]
    features = [lane for lane in coverage.WORLD_LANES if boxes[lane]]
    if level == last and n >= coverage.WORLD_MINIMA["high_N"]:
        features.append("high_N")
    if level == 0 and all(not boxes[lane] for lane in boxes if lane != "player"):
        features.append("no_attack_effects")
    return level, ",".join(features)


def _minima(room_count):
    minima = coverage.WORLD_MINIMA
    goals = {"high_N": minima["high_N_frames"], "no_attack_effects": minima["no_attack_effects"],
             "reuse": max(coverage.MIN_REUSED_FRAMES, coverage.room_fraction_minimum(room_count))}
    for lane in coverage.WORLD_POSITIVE_LANES:
        goals[lane] = minima["positive_frames"]
        for split in ("validation", "test"):
            goals[split, lane] = minima["positive_held_out"]
    return goals


def _exclusions(db, excess):
    """Remove common examples first, protecting the remaining coverage minima.

    This is deterministic prioritization, not a proof of feasibility. If the
    minima compete for one slot, the exact bin size takes precedence and
    the independent coverage audit must reject any unresolved deficit.
    """
    rooms, = db.execute("""SELECT count(*) FROM samples JOIN frames USING(uid)
                           WHERE origin='controlled' AND selected=1 AND view='E'""").fetchone()
    goals = _minima(rooms)

    @lru_cache(maxsize=4096)
    def features(split, traits, shared):
        keys = tuple(filter(None, traits.split(",")))
        if split != "train":
            keys += tuple((split, k) for k in keys if k in coverage.WORLD_POSITIVE_LANES)
        return (*keys, "reuse") if shared else keys

    candidates, counts = [], Counter()
    # rowid is an address only; ties discard higher SHA ranks first.
    rows = db.execute("""
        SELECT b.rowid, f.split, d.level, d.traits,
               EXISTS(SELECT 1 FROM samples e WHERE e.uid=b.uid AND e.selected=1 AND e.view='E')
           AND EXISTS(SELECT 1 FROM samples a WHERE a.uid=b.uid AND a.selected=1 AND a.view IN ('A','D'))
        FROM detectors d JOIN samples b ON b.rowid=d.id JOIN frames f USING(uid)
        WHERE b.selected=1 ORDER BY b.rank DESC,b.uid DESC,b.n DESC""")
    for sid, split, level, traits, shared in rows:
        keys = features(split, traits, shared)
        counts.update(keys)
        cell = split, level
        if cell in excess:
            candidates.append((sid, cell, keys))

    # The inverse-frequency tie break also protects rare lanes without a
    # hard positive-frame quota. Integer arithmetic keeps the order portable.
    weights = {k: 1_000_000 // count for k, count in counts.items()}
    candidates.sort(key=lambda row: sum(weights[k] for k in row[2]))
    forced = []
    for row in candidates:
        sid, cell, keys = row
        if not excess[cell]:
            continue
        if any(counts[k] <= goals.get(k, 0) for k in keys):
            forced.append(row)
            continue
        counts.subtract(keys)
        excess[cell] -= 1
        yield sid, "reuse" in keys
    # No safe removal remains. Prefer the fewest harmed requirements.
    forced.sort(key=lambda row: sum(counts[k] <= goals.get(k, 0) for k in row[2]))
    for sid, cell, keys in forced:
        if excess[cell]:
            excess[cell] -= 1
            yield sid, "reuse" in keys


def limit(db):
    """Withhold surplus controlled B winners. Return whether matching can change."""
    targets = {(s, i): goal for i, row in enumerate(coverage.WORLD_BIN_QUOTAS)
               for s, goal in zip(coverage.SPLITS, row, strict=True)}
    cells = db.execute("""SELECT f.split,d.level,count(*) FROM detectors d
                          JOIN samples b ON b.rowid=d.id JOIN frames f USING(uid)
                          WHERE b.selected=1 GROUP BY f.split,d.level""")
    excess = {(s, i): n - targets[s, i] for s, i, n in cells if n > targets[s, i]}
    if not excess:
        return False
    drops = list(_exclusions(db, excess))
    if any(excess.values()):
        raise ValueError("incomplete controlled B selection")
    db.executemany("UPDATE detectors SET withheld=1 WHERE id=?", ((sid,) for sid, _ in drops))
    db.execute("UPDATE samples SET selected=0 WHERE rowid IN (SELECT id FROM detectors WHERE withheld=1)")
    # The cap applies only to controlled B. If a removed winner also has
    # player copies in this split, select one using its own evidence. Never
    # transfer the removed winner's conditions or credit between domains.
    restored = db.execute("""UPDATE samples SET selected=1 WHERE rowid IN (
                  SELECT id FROM (
                      SELECT h.rowid AS id, row_number() OVER
                          (PARTITION BY h.input ORDER BY h.rank,h.uid,h.n) AS i
                      FROM detectors d JOIN samples b ON b.rowid=d.id
                      JOIN samples h ON h.input=b.input JOIN frames f ON f.uid=h.uid
                      WHERE d.withheld=1 AND f.origin='human' AND h.view='B'
                  ) WHERE i=1)""")
    return restored.rowcount > 0 or any(shared for _, shared in drops)


def account(db, counts):
    """Keep over-quota inputs separate from extra copies of the same input."""
    for split, total in db.execute("""
            SELECT split,count(*) FROM detectors d JOIN samples b ON b.rowid=d.id
            JOIN frames USING(uid) WHERE d.withheld=1 GROUP BY split"""):
        counts["withheld_B"] += total
        counts[f"controlled/{split}/withheld_B"] = total
        counts["duplicates"] -= total
