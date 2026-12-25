"""Proves the memory reader puts everyone in the opening town, castle and cabin on the right square.

    python prove_town.py <state file> <frames> <seed>

Walks Max about at random from a saved state. On every frame, moving or not, it predicts from memory:
  1. the background: the map from MAP_DATA drawn at the camera place read from memory
  2. each person: the pose for their facing, at their place, drawn at that camera
and compares both with the finished picture, pixel for pixel. As a control, each person is also tried
one square off in all four directions, which must fail. The app itself never reads the picture.
"""
import random
import sys
from pathlib import Path
import numpy as np
from md_core import Core
from sf1state import CRAM_IN_STATE, L, Reader, draw_words, paint_sprites, sprite_list, sprite_pixels, unpack_tiles, window_layer
from town import TownReader
from townview import HANDLED

HERE = Path(__file__).resolve().parent


def levels(rgb):
    return np.rint(rgb.astype(float) * 7 / 255).astype(int)


def predict(rd, tr, t):
    """What the next picture should hold, worked out from this frame's memory."""
    tiles = unpack_tiles(t.vram)
    cx, cy = (int(round(v)) for v in tr.cam)
    cram = np.frombuffer(rd.core.save(), "<u2", 64, CRAM_IN_STATE).astype(int)
    colour = np.dstack([cram & 7, cram >> 3 & 7, cram >> 6 & 7])[0]
    x0, y0 = max(cx // 24, 0), max(cy // 24, 0)
    x1, y1 = min((cx + 255) // 24 + 1, t.width), min((cy + 223) // 24 + 1, t.height)
    words = tr.words(t.a[y0:y1, x0:x1], t.b[y0:y1, x0:x1], t.roof)
    part = draw_words(words, tiles)
    high = np.repeat(np.repeat(words >> 15, 8, 0), 8, 1).astype(bool)
    back, front = np.full((224, 256), -1), np.zeros((224, 256), bool)
    ox, oy = x0 * 24 - cx, y0 * 24 - cy
    sx, sy = max(-ox, 0), max(-oy, 0)
    h, w = min(part.shape[0] - sy, 224 - max(oy, 0)), min(part.shape[1] - sx, 256 - max(ox, 0))
    place = np.s_[max(oy, 0) : max(oy, 0) + h, max(ox, 0) : max(ox, 0) + w]
    back[place], front[place] = part[sy : sy + h, sx : sx + w], high[sy : sy + h, sx : sx + w]
    # who covers whom: the people at their predicted places, in the console's order, with its other sprites
    at = {}
    for number, q in enumerate((q for q in t.people if q.shown), 22):
        word = 0x100 + q.look * 0x36 + 9 * q.frame + (0x12, 0x24, 0, 0x824)[q.facing] + (q.pal << 13)
        at[number] = (number, int(round(q.px)) - cx, int(round(q.py)) - 8 - cy, 3, 3, word)
    chain = [at.get(s[0], s) for s in sprite_list(t.vram) if s[0] in at or not 22 <= s[0] <= 53]
    drawn, owner = paint_sprites(tiles, chain)
    return dict(t=t, cam=(cx, cy), tiles=tiles, colour=colour, back=back, front=front, owner=owner, drawn=drawn, win=window_layer(t.ram, t.vram, tiles))


def art(p, person):
    base = 0x100 + person.look * 0x36 + 9 * person.frame
    img = sprite_pixels(p["tiles"], 3, 3, base + (0x12, 0x24, 0, 0x24)[person.facing])
    return (img[:, ::-1] if person.facing == 3 else img) + person.pal * 16


def fits(p, shown, person, number, dx=0, dy=0):
    """(pixels right, pixels compared) for a person drawn at their place, moved by whole squares."""
    img = art(p, person)
    x, y = int(round(person.px)) - p["cam"][0] + dx * 24, int(round(person.py)) - 8 - p["cam"][1] + dy * 24
    ys, xs = np.nonzero(img & 15)
    c = img[ys, xs]
    X, Y = xs + x, ys + y
    ok = (X >= 0) & (X < 256) & (Y >= 0) & (Y < 224)
    X, Y, c = X[ok], Y[ok], c[ok]
    if dx == dy == 0:  # leave out pixels covered by someone else, a window or an overhead part of the map
        free = (p["owner"][Y, X] == number) & (p["win"][Y, X] == 0) & ~p["front"][Y, X]
        X, Y, c = X[free], Y[free], c[free]
    return int((shown[Y, X] == p["colour"][c]).all(1).sum()), len(c)


def main(state, frames, seed):
    core = Core(HERE.parent / "SHININGF_U.68K", HERE / "saves")
    rd = Reader(core, HERE.parent / "SHININGF_U.68K")
    tr, rng = TownReader(rd), random.Random(seed)
    core.load(Path(state).read_bytes())
    n = dict(frames=0, town_frames=0, redraw_frames_left_out=0, maps=set(), background_checked=0, background_wrong=0, people_checked=0, people_wrong=0, moving_checked=0,
             people_seen=set(), squares=set(), facings=set(), square_vs_place_wrong=0, one_square_off_caught=0, one_square_off_tried=0)
    bad, last, keys, left = [], None, (), 0
    for f in range(frames):
        if left <= 0:
            k = rng.random()
            keys, left = ((rng.choice(["UP", "DOWN", "LEFT", "RIGHT"]),), rng.choice([13, 25, 49, 97])) if k < 0.86 else (("C",), 4) if k < 0.88 else (("B",), 4) if k < 0.94 else ((), 30)
        left -= 1
        core.press(*keys)
        core.run(1)
        n["frames"] += 1
        rd.read()
        vint = rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"])
        t = tr.read() if vint in (0, 0x8034) and rd.b("byte_FFF807") in HANDLED else None
        steady = t is not None and tr.match > 0.93
        if last is not None and steady and last["t"].number == t.number:
            p, shown = last, levels(core.rgb())
            now = np.frombuffer(core.save(), "<u2", 64, CRAM_IN_STATE).astype(int)
            if (np.dstack([now & 7, now >> 3 & 7, now >> 6 & 7])[0] == p["colour"]).all() and p["colour"].sum() > 60:  # not mid-fade
                n["maps"].add(t.number)
                free = (p["owner"] < 0) & (p["win"] == 0) & (p["back"] >= 0) & ((p["back"] & 15) != 0)
                wrong = (shown[free] != p["colour"][p["back"][free]]).any(1).mean() if free.any() else 0
                if wrong > 0.05:  # the console is half way through redrawing the whole screen (a roof, a window)
                    n["redraw_frames_left_out"] += 1
                    last = predict(rd, tr, t)
                    continue
                n["town_frames"] += 1
                n["background_checked"] += 1
                n["background_wrong"] += wrong > 0.002
                if wrong > 0.002 and len(bad) < 6:
                    bad.append(("background", f, round(float(wrong), 3), p["cam"]))
                # the console packs the visible people into sprites 22, 23, ... (sub_11092)
                for number, q in enumerate((q for q in p["t"].people if q.shown), 22):
                    if True:
                        good, total = fits(p, shown, q, number)
                        if total < 40:
                            continue
                        moving = q.px % 24 != 0 or q.py % 24 != 0
                        n["people_checked"] += 1
                        n["moving_checked"] += moving
                        n["people_wrong"] += good != total
                        if good != total and len(bad) < 6:
                            bad.append(("person", f, q.slot, (q.x, q.y), (q.px / 24, q.py / 24), q.facing, good, total))
                        # the square the game stores must be the one stood on, or the one being stepped to or from
                        n["square_vs_place_wrong"] += max(abs(q.px / 24 - q.x), abs(q.py / 24 - q.y)) >= (1.01 if moving else 1e-6)
                        n["people_seen"].add((t.number, q.slot)); n["squares"].add((t.number, q.x, q.y)); n["facings"].add(q.facing)
                        if f % 30 == 0:
                            for d in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                                a, b = fits(p, shown, q, number, *d)
                                if b > 100:
                                    n["one_square_off_tried"] += 1
                                    n["one_square_off_caught"] += a < b * 0.9
        last = predict(rd, tr, t) if steady else None
    out = {k: (len(v) if isinstance(v, set) and k != "maps" else sorted(v) if isinstance(v, set) else int(v)) for k, v in n.items()}
    print(Path(state).name, seed, out, *bad, sep="\n  ")
    return out


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
