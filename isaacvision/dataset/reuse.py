"""Keep views on one parent within each controlled or player domain."""

import sqlite3
from collections import deque


def _matching(rooms, neighbors, *, auxiliary=()):
    """Maximum matching between fixed E parents and distinct local inputs.

    Hopcroft–Karp with iterative paths: a chain of contested crops can be
    longer than Python's recursion limit. Only the active layer and matches
    need to stay in memory; the ordered edges can be streamed from SQLite.
    """
    matched, owner = {}, {}
    _augment(rooms, neighbors, matched, owner)
    if auxiliary:
        # Augmentation preserves every already matched parent. A full
        # room can still yield a contested crop and take a different one.
        _augment([*rooms, *auxiliary], neighbors, matched, owner)
    return matched.values()


def _augment(rooms, neighbors, matched, owner):
    while True:
        distance = dict.fromkeys((r for r in rooms if r not in matched), 0)
        queue = deque(distance)
        shortest = None
        while queue:
            r = queue.popleft()
            step = distance[r] + 1
            if shortest is not None and step > shortest:
                break
            for crop, _ in neighbors(r):
                other = owner.get(crop)
                if other is None:
                    shortest = step
                    break
                if other not in distance:
                    distance[other] = step
                    queue.append(other)
        if shortest is None:
            return

        for root in rooms:
            if root in matched:
                continue
            path = [(root, iter(neighbors(root)))]
            edges = []
            while path:
                r, options = path[-1]
                for crop, alternative in options:
                    other = owner.get(crop)
                    step = distance[r] + 1
                    if other is None and step == shortest:
                        edges.append((crop, alternative))
                        for (parent, _), edge in zip(path, edges, strict=True):
                            matched[parent] = edge
                            owner[edge[0]] = parent
                        path.clear()
                        break
                    if other is not None and step < shortest and distance.get(other) == step:
                        edges.append((crop, alternative))
                        path.append((other, iter(neighbors(other))))
                        break
                else:
                    distance.pop(r)
                    path.pop()
                    if edges:
                        edges.pop()


def align(db):
    """Keep the original E winners, then align B and one A/D when possible.

    Every replacement must preserve its own view's scope and conditions.
    For example, the door_transition audit condition belongs to its B
    reference. A selected input already has a single split and
    supervision; quarantined inputs have no winner and cannot join. SQLite
    row IDs identify edges within this call, never order them.
    """
    if not db.execute("SELECT 1 FROM samples WHERE selected=1 AND view='E' LIMIT 1").fetchone():
        return
    try:
        _align(db)
    except sqlite3.IntegrityError as exc:
        raise ValueError("conflicting representatives for identical inputs") from exc


def _align(db):
    db.executescript("""
        CREATE UNIQUE INDEX winners ON samples(input) WHERE selected=1;
        CREATE TEMP TABLE pairs AS
          SELECT e.rowid AS room, e.rank, e.uid, e.full_room, b.rowid AS detector, w.rowid AS original
          FROM samples e JOIN frames f ON f.uid=e.uid
          JOIN samples b ON b.uid=e.uid AND b.view='B'
          JOIN samples w ON w.input=b.input AND w.selected=1 AND w.view='B' AND w.proof=b.proof
          JOIN frames g ON g.uid=w.uid AND g.scope=f.scope
          WHERE e.selected=1 AND e.view='E';
        CREATE TEMP TABLE edges(room INTEGER, rank TEXT, n INTEGER, original INTEGER,
                                alternative INTEGER, PRIMARY KEY(room,rank,n)) WITHOUT ROWID;
        INSERT INTO edges
          SELECT p.room, a.rank, a.n, w.rowid, a.rowid
          FROM pairs p JOIN frames f ON f.uid=p.uid
          JOIN samples a ON a.uid=p.uid AND a.view IN ('A','D')
          JOIN samples w ON w.input=a.input AND w.selected=1 AND w.view=a.view AND w.proof=a.proof
          JOIN frames g ON g.uid=w.uid AND g.scope=f.scope;
        CREATE TEMP TABLE moves(original INTEGER PRIMARY KEY, alternative INTEGER UNIQUE);
    """)
    db.execute("INSERT INTO moves SELECT original,detector FROM pairs WHERE original!=detector")
    rooms, auxiliary = [], []
    for r, full in db.execute("SELECT room,full_room FROM pairs ORDER BY rank,uid"):
        (rooms if full else auxiliary).append(r)

    def neighbors(room):
        return db.execute("SELECT original,alternative FROM edges WHERE room=? ORDER BY rank,n", (room,))

    moves = _matching(rooms, neighbors, auxiliary=auxiliary)
    db.executemany("INSERT INTO moves VALUES (?,?)", ((a, b) for a, b in moves if a != b))
    db.execute("UPDATE samples SET selected=0 WHERE rowid IN (SELECT original FROM moves)")
    db.execute("UPDATE samples SET selected=1 WHERE rowid IN (SELECT alternative FROM moves)")
    db.executescript("DROP TABLE moves; DROP TABLE edges; DROP TABLE pairs; DROP INDEX winners;")
