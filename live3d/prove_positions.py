"""Proves the memory reader puts every character on the right square.

Plays the first battle in the emulator with scripted button presses and, whenever the
field is still, checks each unit's square (from COMBATANT_DATA / the cursor) two ways:
  1. against the video chip's own sprite list in VRAM (where the console really draws it)
  2. against the finished picture: the unit's sprite must be there, pixel for pixel
The picture is used only here, as an independent witness. The app never reads it.
"""
import sys, random, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from md_core import Core
from sf1state import *

HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence"
OUT.mkdir(exist_ok=True)


def start_battle(core):
    """Uses the game's own built-in battle test menu (no memory is changed)."""
    r = lambda a: int(core.ram()[L[a] & 0xFFFF])
    core.press("A", "B", "C", "START", port=1); core.run(120)
    core.press("UP", port=1)
    while not r("DEBUG_MODE_ACTIVATED"):
        core.press("START"); core.run(6); core.press(); core.run(6)
        assert core.frames < 4000, "debug menu not reached"
    core.press("START")
    while r("CURRENT_CHAPTER") != 1:
        core.run(1)
        assert core.frames < 6000
    core.press("A"); core.press(port=1); core.run(200)
    core.press(); core.run(60)
    core.press("C"); core.run(6); core.press(); core.run(120)


def picture_levels(rgb):
    return np.rint(rgb.astype(float) * 7 / 255).astype(int)


def check(bt, shown_vram, cram, ram, rgb):
    """Compares each on-camera unit with the sprite list and with the picture on screen."""
    tiles = unpack_tiles(shown_vram)
    chain = sprite_list(shown_vram)
    img, owner = paint_sprites(tiles, chain)
    windows = window_layer(ram, shown_vram, tiles)
    listed = {n: (x, y) for n, x, y, *_ in chain}
    colours = np.dstack([cram & 7, cram >> 3 & 7, cram >> 6 & 7])[0]
    shown = picture_levels(rgb)
    out = []
    for u in bt.units:
        n = 3 if u.moving else 22 + u.slot
        cx, cy = u.x - bt.screen[0], u.y - bt.screen[1]
        cx, cy = cx + round(u.drift[0] * 24) / 24, cy + round(u.drift[1] * 24) / 24
        if not (0 <= cx <= 10 and 0 <= cy <= 9) or n not in listed:
            continue  # off camera, or in the blank half of the "active unit" blink
        # square -> screen: 24-pixel squares, offsets 0x7C and 0x70 as in UpdateBattlefieldSprites
        want = (round(cx * 24) + 0x7C - 128, round(cy * 24) + 0x70 - 128)
        mine = (owner == n) & (windows == 0)
        box = np.zeros_like(mine)
        x, y = want
        box[max(y, 0) : max(y + 24, 0), max(x, 0) : max(x + 24, 0)] = True
        inside = mine & box
        total = int(inside.sum())
        same = int((shown[inside] == colours[img[inside]]).all(1).sum()) if total else 0
        out.append((u, want, listed[n], same, total))
    return out


def disasm_start_squares():
    """Battle 0 start squares as written in the disassembly's battledata.asm."""
    t = (DISASM / "data/battles/global/battledata.asm").read_text(errors="replace")
    t = t[: t.index("Battle 0 AI")]
    return {(int(x), int(y)) for x, y in re.findall(r"(?:ally|enemy)Position\s+(\d+),\s*(\d+)", t)}


def main(frames=60000, seed=7):
    rng = random.Random(seed)
    core = Core(HERE.parent / "SHININGF_U.68K", HERE / "saves")
    rd = Reader(core, HERE.parent / "SHININGF_U.68K")
    start_battle(core)
    stats = dict(still_moments=0, unit_checks=0, sprite_list_wrong=0, pixel_checks=0, pixel_wrong=0, one_square_off_would_be_caught=0, walk_steps=0, facing_wrong=0,
                 cursor_checks=0, cursor_wrong=0, units_on_blocked_terrain=0, start_squares_differ_from_disasm=0)
    seen, squares, facings, wrong, samples = set(), set(), set(), [], []
    prev = walker = first = due = None
    still = 0
    script = []
    vints = {}
    while core.frames < frames:
        if not script:
            k = rng.random()
            d = rng.choice(["UP", "UP", "UP", "LEFT", "RIGHT", "DOWN"])
            script = [((d,), rng.choice([7, 13, 25]))] if k < .55 else [(("C",), 5), ((), 25)] if k < .93 else [(("DOWN",), 6), ((), 10), (("C",), 5), ((), 30)]
            script += [((), 14)]
        keys, n = script.pop(0)
        core.press(*keys)
        for _ in range(n):
            core.run(1)
            bt = rd.read()
            a = rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"])
            vints[hex(a)] = vints.get(hex(a), 0) + 1
            if bt:
                w = next((u for u in bt.units if u.moving), None)
                if due and w and due[0] == w.slot:  # the pose art is loaded one frame after the step begins
                    stats["walk_steps"] += 1
                    stats["facing_wrong"] += FACING_VEC[w.facing] != due[1]
                due = None
                if w and walker and walker[0] == w.slot and walker[1] != (w.x, w.y):
                    step = (w.x - walker[1][0], w.y - walker[1][1])
                    if abs(step[0]) + abs(step[1]) == 1:
                        due = (w.slot, step)
                walker = (w.slot, (w.x, w.y)) if w else None
                if first is None:
                    first = {(u.x, u.y) for u in bt.units}
                    stats["start_squares_differ_from_disasm"] = len(first ^ disasm_start_squares())
            if bt is None or a != 0x9A8A:
                prev = None; still = 0
                continue
            key = (bt.cursor, bt.screen, tuple((u.slot, u.x, u.y, u.moving) for u in bt.units), bt.ram[0xC98:0xCA0].tobytes(), bt.ram[0xD30:0xE30].reshape(32, 8)[:, [0, 1, 6, 7]].tobytes(), bt.ram[0x100:0x104].tobytes(), bt.ram[0x500:0x504].tobytes())
            still = still + 1 if key == prev else 0
            prev = key
            if still != 8:
                continue
            stats["still_moments"] += 1
            cram = np.frombuffer(core.save(), np.uint8)[CRAM_IN_STATE : CRAM_IN_STATE + 128].view("<u2").astype(int)
            rgb = core.rgb()
            res = check(bt, bt.vram, cram, bt.ram, rgb)
            bad = []
            c54 = next((q for q in sprite_list(bt.vram) if q[0] == 54), None)
            if c54 and bt.cursor_visible and bt.ram[L["AREA_CURSOR_INDEX"] & 0xFFFF] == 0:
                stats["cursor_checks"] += 1
                at = ((bt.cursor[0] - bt.screen[0]) * 24 + 120 - 128, (bt.cursor[1] - bt.screen[1]) * 24 + 116 - 128)
                stats["cursor_wrong"] += (c54[1], c54[2]) != at
            for u, e, s, same, total in res:
                stats["unit_checks"] += 1
                seen.add((u.slot, u.name)); squares.add((u.slot, u.x, u.y)); facings.add((u.slot, u.facing))
                if e != s:
                    stats["sprite_list_wrong"] += 1; bad.append((u, e, s))
                stats["units_on_blocked_terrain"] += int(bt.terrain[u.y, u.x]) == 0
                stats["one_square_off_would_be_caught"] += all((e[0] + dx, e[1] + dy) != s for dx, dy in ((24, 0), (-24, 0), (0, 24), (0, -24)))
                if total >= 40:
                    stats["pixel_checks"] += 1
                    if same != total:
                        stats["pixel_wrong"] += 1; bad.append((u, same, total))
            samples.append((core.frames, bt, rgb, res, bad))
            if bad: wrong.append((core.frames, [(b[0].name, b[1], b[2]) for b in bad]))
            if len(samples) > 400: samples.pop(rng.randrange(400))
    for k, v in stats.items():
        print(f"{k.replace('_', ' '):40}{v}")
    print("units seen:", ", ".join(n for _, n in sorted(seen)))
    print("different unit+square pairs:", len(squares), "| different unit+facing pairs:", len(facings))
    print("problems:", wrong or "none")
    return core, rd, samples


def picture(sample, path, zoom=4):
    """Original frame with, over each unit, the name and square that came out of memory."""
    frame, bt, rgb, res, bad = sample
    im = Image.fromarray(rgb).resize((rgb.shape[1] * zoom, rgb.shape[0] * zoom), 0)
    d = ImageDraw.Draw(im)
    ox, oy = -4, -8  # map scroll; the game stands each sprite 8 px above its square
    for i in range(12):
        d.line([((i * 24 + ox) * zoom, 0), ((i * 24 + ox) * zoom, im.height)], fill=(90, 90, 110))
        d.line([(0, (i * 24 + oy) * zoom), (im.width, (i * 24 + oy) * zoom)], fill=(90, 90, 110))
    for i in range(12):
        d.text(((i * 24 + ox + 9) * zoom, im.height - 14), f"x{bt.screen[0] + i}", fill=(255, 255, 0))
        d.text((2, (i * 24 + oy + 10) * zoom), f"y{bt.screen[1] + i}", fill=(255, 255, 0))
    for u, want, *_ in res:
        x, y = want[0] * zoom, (want[1] + 8) * zoom
        c = (255, 90, 90) if u.enemy else (110, 220, 255)
        d.rectangle([x + 1, y + 1, x + 24 * zoom - 2, y + 24 * zoom - 2], outline=c, width=2)
        t = f"{u.name} {u.x},{u.y} {FACING_WORD[u.facing]}"
        d.rectangle([x + 2, y + 24 * zoom - 14, x + 4 + d.textlength(t), y + 24 * zoom - 2], fill=(0, 0, 0))
        d.text((x + 4, y + 24 * zoom - 14), t, fill=c)
    im.save(path)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    core, rd, samples = main(n, seed)
    full = sorted(samples, key=lambda s: -sum(t > 100 for *_, t in s[3]))
    picture(samples[0], OUT / f"squares_seed{seed}_start.png")
    picture(full[0], OUT / f"squares_seed{seed}_busiest.png")
