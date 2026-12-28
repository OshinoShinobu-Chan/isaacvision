"""Audit unresolved static visual references without replacing any resource."""

from collections import defaultdict

from ..replay.validation import require_type

_SOURCE_FIELDS = ("kind", "id", "type", "name", "animation", "image", "sha256")


def _base(name: str) -> str:
    return name.rsplit("/", 1)[-1]


def _source_key(source: dict) -> tuple:
    return tuple(str(source.get(field)) for field in _SOURCE_FIELDS)


def reference_gaps(visual: dict) -> list[dict]:
    """Return one sorted audit record per missing or invalid static reference.

    Sources are direct references already present in the inventory (actor,
    icon, or animation texture list). ``same_name`` lists recorded paths with
    the same filename and their SHA-256 values only as verification leads;
    it never establishes usability or authorizes replacement. The inventory
    is read once, so indexing time is linear in its entry count.

    Args:
        visual: A ``visual_inventory`` result mapping. Missing keys default to
            empty, and malformed non-mapping animation entries are ignored.

    Returns:
        Records sorted by ``name`` with keys ``name``, ``status`` (``missing``
        or ``invalid``), ``category`` (``empty_animation_reference``,
        ``same_name_other_directory``, ``not_found``, or ``invalid``),
        ``sources``, and ``same_name``.
    """
    visual = require_type(visual, dict, "visual inventory must be a mapping")
    missing = set(visual.get("missing", ()))
    invalid = set(visual.get("invalid", ()))
    names = missing | invalid
    sources, empty = defaultdict(dict), set()

    def add(target, source):
        if target in names:
            sources[target][_source_key(source)] = source

    for actor in visual.get("actors", ()):
        animation = actor.get("animation")
        target = animation or f"actor:{actor.get('id')}"
        if not animation:
            empty.add(target)
        add(target, {"kind": "actor", "id": actor.get("id"), "animation": animation})
    for icon in visual.get("icons", ()):
        add(icon.get("image"), {"kind": "icon", "type": icon.get("type"),
                                "id": icon.get("id"), "image": icon.get("image")})
    animations = visual.get("animations", {})
    textures = visual.get("textures", {})
    for name, spec in animations.items():
        if not isinstance(spec, dict):
            continue
        source = {"kind": "animation", "name": name, "sha256": spec.get("sha256")}
        for sheet in spec.get("textures", ()):
            add(sheet, source)

    by_base = defaultdict(dict)
    for table in (animations, textures):
        for path, spec in table.items():
            sha = spec.get("sha256") if isinstance(spec, dict) else None
            by_base[_base(path)][path] = sha

    gaps = []
    for name in sorted(names):
        recorded = [{"path": path, "sha256": sha}
                    for path, sha in sorted(by_base.get(_base(name), {}).items())]
        if name in invalid:
            category = "invalid"
        elif name in empty:
            category = "empty_animation_reference"
        elif any(item["path"] != name for item in recorded):
            category = "same_name_other_directory"
        else:
            category = "not_found"
        gaps.append({"name": name, "status": "invalid" if name in invalid else "missing",
                     "category": category,
                     "sources": sorted(sources[name].values(), key=_source_key),
                     "same_name": recorded})
    return gaps
