"""Resolve already extracted v1.7.9b visual resources without modifying the install."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from ..io import canonical, digest, fingerprint, read

RESOURCE_TREES = ("resources", "resources-dlc3")
_ITEMS = ("active", "passive", "familiar", "trinket")
# FUN_008f9cc0 also loads these HUD overrides by name, outside the XML
# resource graph. Include the extractor's unnamed files in the same overlay
# as all other supplements, so the game copy and audit see identical bytes.
_DIRECT_HUD = frozenset((
    "gfx/ui/hud_breathoflife.png", "gfx/ui/hud_mamamega.png",
    "gfx/ui/hud_urnofsouls_belial.png", "gfx/ui/hud_bagofcrafting.png",
))


def asset_name(path: str, suffix: str) -> str:
    name = path.replace("\\", "/").lower()
    if (not name.endswith(suffix) or len(name) > 255 or ":" in name or "\0" in name
            or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError(f"invalid graphical asset name: {name!r}")
    return name


def _key(name: str) -> str:
    """Path table keys, FUN_00963e70 -> 009637e0 and 00963830, printed as %x%x."""
    first, second = 5381, 0x5bb2220e
    for c in name.lower().replace("\\", "/").encode():
        first = (33 * first + c) & 0xffffffff
        second = ((second ^ c) * 0x1000193) & 0xffffffff
    return f"{first:x}{second:x}"


def read_xml(path: Path):
    raw = read(path, 16 << 20)
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("unexpected XML declaration")
    return ET.fromstring(raw)


def item_sheets(game):
    for item in read_xml(game / "resources-dlc3/items.xml"):
        if item.tag in _ITEMS:
            folder = "trinkets" if item.tag == "trinket" else "collectibles"
            gfx = asset_name(item.attrib["gfx"], ".png")
            yield item.tag, int(item.attrib["id"]), f"gfx/items/{folder}/{gfx}"


def _actors(game):
    for actor in read_xml(game / "resources-dlc3/entities2.xml"):
        key = [int(actor.get(field, "0")) for field in ("id", "variant", "subtype")]
        path = actor.get("anm2path")
        yield key, "gfx/" + asset_name(path, ".anm2") if path else None


def _sheets(path, name):
    root = read_xml(path)
    sheets = []
    for sheet in root.findall("./Content/Spritesheets/Spritesheet"):
        rel = sheet.get("Path", "")
        if not rel or not rel.lower().endswith(".png"):
            continue
        parts = name.split("/")[:-1]
        for part in rel.lower().replace("\\", "/").split("/"):
            if part == ".." and len(parts) > 1:
                parts.pop()
            elif part not in ("", "."):
                parts.append(part)
        sheets.append(asset_name("/".join(parts), ".png"))
    return sheets, [[a.attrib["Name"], int(a.attrib["FrameNum"])]
                    for a in root.findall("./Animations/Animation")]


def supplements(game: Path) -> dict[str, Path]:
    """Resolve only referenced, unnamed local PNG/ANM2 files left by the extractor."""
    sources = [(game / d).resolve(strict=True) for d in RESOURCE_TREES]
    if sources[0].parent != sources[1].parent:
        return {}
    extracted = sources[0].parent
    paths = {}
    used = {}

    def resolve(name):
        for tree in RESOURCE_TREES:
            rel = f"{tree}/{name}"
            if (game / rel).is_file():
                continue
            candidate = extracted / _key(rel)
            if not candidate.exists():
                continue
            if candidate.is_symlink() or not candidate.is_file() or used.setdefault(candidate, rel) != rel:
                raise ValueError(f"ambiguous extracted file for {rel}")
            if name.endswith(".png"):
                with Image.open(candidate, formats=["PNG"]) as image:
                    if max(image.size) > 4096:
                        raise ValueError("excessive texture dimensions")
                    image.verify()
            elif read_xml(candidate).tag != "AnimatedActor":
                raise ValueError(f"unexpected animation data for {rel}")
            paths[rel] = candidate

    for name in sorted({name for _, name in _actors(game) if name}):
        resolve(name)
    sheets = {name for _, _, name in item_sheets(game)} | _DIRECT_HUD
    for tree in RESOURCE_TREES:
        animations = {f.relative_to(game).as_posix(): f for f in (game / tree / "gfx").rglob("*.anm2")}
        animations.update({k: p for k, p in paths.items() if k.startswith(tree + "/")})
        for rel, path in sorted(animations.items()):
            try:
                sheets.update(_sheets(path, rel.split("/", 1)[1])[0])
            except (ET.ParseError, ValueError, KeyError):
                # Retain invalid references in the catalog's explicit gap list.
                continue
    for name in sorted(sheets):
        resolve(name)
    return paths


def link_resources(game: Path, target: Path, extra: dict[str, Path]) -> None:
    """Materialize only changed directory branches inside an empty private copy."""
    for name in extra:
        if (not name.startswith(("resources/gfx/", "resources-dlc3/gfx/"))
                or not name.endswith((".png", ".anm2")) or asset_name(name, Path(name).suffix) != name):
            raise ValueError("invalid resource overlay")

    def branch(rel, overrides):
        dst = target / rel
        dst.mkdir()
        grouped = defaultdict(dict)
        for item, file in overrides.items():
            first, _, rest = item.partition("/")
            grouped[first][rest] = file
        src = game / rel
        if src.exists():
            for entry in src.iterdir():
                if rel == "resources" and entry.name.casefold() == "scripts":
                    continue
                if entry.name not in grouped:
                    (dst / entry.name).symlink_to(entry.resolve(strict=True))
        for key, nested in grouped.items():
            if "" in nested:
                if len(nested) != 1 or (src / key).exists():
                    raise ValueError("overlay conflicts with an installed resource")
                (dst / key).symlink_to(nested[""].resolve(strict=True))
            else:
                branch(rel + "/" + key, nested)

    for tree in RESOURCE_TREES:
        local = {k.split("/", 1)[1]: v for k, v in extra.items() if k.startswith(tree + "/")}
        branch(tree, local)


def visual_inventory(game: Path) -> dict:
    """Index visual candidates and exact texture collisions; no semantic promotion."""
    extra = supplements(game)
    animations, images, missing, invalid = {}, {}, set(), set()
    actors = [{"id": key, "animation": name} for key, name in _actors(game)]
    icons = [{"type": kind, "id": n, "image": name} for kind, n, name in item_sheets(game)]
    files = {}
    for tree in RESOURCE_TREES:
        gfx = game / tree / "gfx"
        for file in gfx.rglob("*.anm2"):
            files[file.relative_to(game / tree).as_posix()] = file
        for path, file in extra.items():
            if path.startswith(tree + "/") and path.endswith(".anm2"):
                files[path.split("/", 1)[1]] = file
    for actor in actors:
        if actor["animation"] not in files:
            missing.add(actor["animation"] or f"actor:{actor['id']}")
    # Include independently loaded overlays, shading, fonts and shadows too.
    wanted = {op["image"] for op in icons} | _DIRECT_HUD
    for tree in RESOURCE_TREES:
        for folder in ("font", "gfx"):
            wanted.update(f.relative_to(game / tree).as_posix()
                          for f in (game / tree / folder).rglob("*.png"))
    for name, file in sorted(files.items()):
        try:
            sheets, phases = _sheets(file, name)
        except (ET.ParseError, ValueError, KeyError):
            invalid.add(name)
            continue
        animations[name] = {"sha256": fingerprint(file), "textures": sheets, "phases": phases}
        wanted.update(sheets)
    collisions = defaultdict(list)
    uploads = defaultdict(list)
    for name in sorted(wanted):
        for tree in reversed(RESOURCE_TREES):
            rel = f"{tree}/{name}"
            file = extra.get(rel, game / rel)
            if file.is_file():
                break
        else:
            missing.add(name)
            continue
        try:
            with Image.open(file, formats=["PNG"]) as img:
                if max(img.size) > 4096:
                    raise ValueError("excessive texture dimensions")
                # Premultiplied RGBA, including partially transparent texels.
                rgba = img.convert("RGBA").convert("RGBa")
                key = digest(rgba.tobytes())
                upload = padded_texture(rgba)
                upload_hash = key if upload is rgba else digest(upload.tobytes())
        except OSError:
            invalid.add(name)
            continue
        images[name] = {"path": rel, "sha256": fingerprint(file), "size": list(rgba.size),
                        "rgba_sha256": key, "upload_size": list(upload.size),
                        "upload_sha256": upload_hash}
        collisions[f"{rgba.width}x{rgba.height}:{key}"].append(name)
        uploads[f"{upload.width}x{upload.height}:{upload_hash}"].append(name)
    shared = defaultdict(list)
    for entry in icons:
        if entry["image"] in images:
            key = "trinket" if entry["type"] == "trinket" else "collectible"
            shared[key + ":" + images[entry["image"]]["rgba_sha256"]].append(entry["id"])
    return {"format": "iv-visual-candidates/1", "actors": actors, "icons": icons,
            "animations": animations, "textures": images, "missing": sorted(missing),
            "invalid": sorted(invalid), "collisions": {k: v for k, v in collisions.items() if len(v) > 1},
            "upload_collisions": {k: v for k, v in uploads.items() if len(v) > 1},
            "icon_collisions": {k: v for k, v in shared.items() if len(v) > 1},
            "supplements_sha256": digest(canonical({k: fingerprint(v) for k, v in extra.items()})),
            "certified": False}


def padded_texture(rgba):
    """FUN_009a0e10: this renderer uses the power-of-two branch, minimum 8."""
    size = tuple(max(8, 1 << (n - 1).bit_length()) for n in rgba.size)
    if size == rgba.size:
        return rgba
    result = Image.new("RGBa", size)
    result.paste(rgba, (0, 0))
    return result


def upload_index(visual: dict) -> dict:
    """Group *all* texture path candidates, retaining byte-identical aliases."""
    result = defaultdict(list)
    for name, texture in sorted(visual["textures"].items()):
        key = (*texture["upload_size"], texture["upload_sha256"])
        result[key].append(name)
    return dict(result)


def collectible_textures(game: Path, visual: dict) -> dict[str, bytes]:
    """Reconstruct every configured collectible upload from verified local PNGs."""
    extra = supplements(game)
    textures = {}
    for kind, n, name in item_sheets(game):
        if kind == "trinket":
            continue
        key = f"item-{n}"
        spec = visual["textures"].get(name)
        rel = next((r for r in (f"{tree}/{name}" for tree in reversed(RESOURCE_TREES))
                    if r in extra or (game / r).is_file()), None)
        if not rel or not spec or rel != spec["path"] or key in textures:
            raise ValueError("ambiguous collectible resource")
        path = extra.get(rel, game / rel)
        if fingerprint(path) != spec["sha256"]:
            raise ValueError("changed collectible PNG")
        with Image.open(path, formats=["PNG"]) as image:
            if image.size != (32, 32):
                raise ValueError("unexpected icon dimensions")
            data = image.convert("RGBA").convert("RGBa").tobytes()
        if digest(data) != spec["rgba_sha256"]:
            raise ValueError("unexpected collectible texels")
        textures[key] = data
    if len(textures) != 721:
        raise ValueError("incomplete v1.7.9b collectible inventory")
    return textures
