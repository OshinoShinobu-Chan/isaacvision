"""Pack independently seeded single-variable icon requests into shared scenes."""

from ..io import canonical, digest

EXPOSURE_STAGES = ("1", "1a", "3", "1c")
EXPOSURE_CURSES = (0, 1, 4, 8, 32)


def _round(values, seed, name, round_no):
    return sorted(values, key=lambda v: digest(canonical([seed, name, round_no, v])))


def icon_scenes(identities: dict, seed: int):
    """Yield requests only; every positive still needs a visible model-input match.

    Each round includes each configured collectible once on a pedestal, each
    active once in slot zero, and each trinket (base and golden), card and
    pill appearance both on the ground and in its front HUD slot. Do not
    count hidden, replaced, colliding or rejected appearances as training hits.
    """
    items = identities["collectible"]
    actives = identities["active"]
    trinkets = [t | flag for t in identities["trinket"] for flag in (0, 0x8000)]
    pocket = [("card", n) for n in identities["card"] if n]
    pocket += [("pill", n | flag) for n in range(1, 15) for flag in (0, 0x800)]
    if not items or not actives or not actives <= items or not trinkets:
        raise ValueError("missing icon candidates")
    for exposure in range(24):
        phase = exposure // 8
        primary = _round(items, seed, "pedestal", exposure)
        active = _round(actives, seed, "active", exposure)
        worn = _round(trinkets, seed, "worn", exposure)
        held = _round(pocket, seed, "held", exposure)
        ground = _round(trinkets, seed, "ground", exposure)
        drops = _round(pocket, seed, "drops", exposure)
        # Keep one solo-pedestal reference in each round. Shuffle all
        # companions separately; never form a product of identity domains.
        count = max(len(worn), len(active), len(held), 1 + (len(primary) + 1) // 3)
        for i in range(count):
            stage = "1" if phase == 0 else EXPOSURE_STAGES[(exposure + i) % len(EXPOSURE_STAGES)]
            curse = 0 if phase == 0 else EXPOSURE_CURSES[(exposure + i // len(EXPOSURE_STAGES)) % len(EXPOSURE_CURSES)]
            commands = [f"curse {curse}"]
            tags = [("清晰对照", "背景与诅咒", "近邻与遮挡")[phase], f"曝光 {exposure+1}/24",
                    f"关卡 {stage}", f"诅咒 {curse}"]
            if i < len(active):
                commands.append(f"active {active[i]}")
                tags.append(f"主主动 {active[i]}")
            if i < len(worn):
                commands.append(f"trinket {worn[i]}")
                tags.append(f"佩戴饰品 {worn[i]}")
            if i < len(held):
                name, value = held[i]
                commands.append(f"{name} {value}")
                tags.append(f"口袋 {name} {value}")
            if i:
                # Distribute the remaining pedestals evenly across scenes.
                start = 1 + (i-1) * (len(primary)-1) // (count-1)
                stop = 1 + i * (len(primary)-1) // (count-1)
            else:
                start, stop = 0, 1
            for j, value in enumerate(primary[start:stop]):
                x = 185 + 110*j if phase < 2 else 270 + 16*j
                y = 205 + 4 * (exposure % 8) + (9*j if phase == 2 else 0)
                commands.append(f"spawn 5.100.{value} {x} {y}")
                tags.append(f"底座 {value}")
            if i < len(ground):
                commands.append(f"spawn 5.350.{ground[i]} 230 340")
                tags.append(f"落地饰品 {ground[i]}")
            if i < len(drops):
                name, value = drops[i]
                x = 250 if phase == 2 else 405
                commands.append(f"spawn 5.{300 if name == 'card' else 70}.{value} {x} 340")
                tags.append(f"落地 {name} {value}")
            yield stage, commands, tags
