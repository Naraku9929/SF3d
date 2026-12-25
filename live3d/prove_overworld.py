"""Proves the memory reader puts Max (or the wagon) on the right square of the overworld.

    python prove_overworld.py <state file> <frames> <seed>

Walks about at random from a saved state, starting again whenever a town or cabin is entered. Whenever the
picture is still it checks, against the finished picture and pixel for pixel:
  1. the background: the map tiles from memory drawn at the camera square read from memory
  2. Max: his pose drawn at the square read from memory. One square off in each direction must fail.
While he walks it checks that memory only ever moves him one square at a time, the way he faces.
"""
import random
import sys
from pathlib import Path
import numpy as np
from md_core import Core
from prove_positions import check, picture_levels
from sf1state import CRAM_IN_STATE, FACING_VEC, L, Reader, draw_words, paint_sprites, sprite_list, sprite_pixels, unpack_tiles, window_layer

HERE = Path(__file__).resolve().parent


def way(ground, to):
    """Which key to hold on every square to get to one of them, over squares the terrain table leaves open."""
    keys, edge = {}, [to]
    while edge:
        x, y = edge.pop(0)
        for dx, dy, k in ((1, 0, "LEFT"), (-1, 0, "RIGHT"), (0, 1, "UP"), (0, -1, "DOWN")):
            q = (x + dx, y + dy)
            if q != to and q not in keys and 0 <= q[0] < 32 and 0 <= q[1] < 32 and ground[q[1], q[0]]:
                keys[q] = (k,)
                edge.append(q)
    return keys


def main(state, frames, seed, ride=False):
    core = Core(HERE.parent / "SHININGF_U.68K", HERE / "saves")
    rd, rng = Reader(core, HERE.parent / "SHININGF_U.68K"), random.Random(seed)
    start = Path(state).read_bytes()
    core.load(start)
    n = dict(frames_on_overworld=0, still_moments=0, sprite_list_wrong=0, pixels_wrong=0, background_wrong=0, one_square_off_tried=0, one_square_off_caught=0,
             steps=0, steps_not_one_square=0, facing_wrong=0, on_blocked_square=0)
    squares, facings, bad = set(), set(), []
    keys, left, last, still, prev, due = (), 0, None, 0, None, None
    goal_from = target = ground = None
    route, open_squares, walked = {}, [], 0
    for f in range(frames):
        if left <= 0 or keys and last and last != goal_from:
            goal_from = last
            walked = walked + 1 if keys else 0
            if keys and walked % 4 == 0:
                keys, left = (), 60  # stand still long enough for the picture to stop scrolling
            else:
                if last == target or left <= 0 and keys or not route.get(last):
                    target = rng.choice(open_squares) if open_squares else None
                    route = way(ground, target) if target else {}
                keys, left = (route.get(last) or (rng.choice(["UP", "DOWN", "LEFT", "RIGHT"]),)), 50
        left -= 1
        core.press(*(() if ride else keys))
        core.run(1)
        bt = rd.read()
        if rd.b("byte_FFF807") != 18:
            if not ride and (rd.b("byte_FFF807") != 255):
                core.load(start)
            last = prev = due = None
            continue
        if bt is None or rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) != 0x9A8A:
            prev = None
            continue
        n["frames_on_overworld"] += 1
        u = bt.units[0]
        if ground is None:
            ground = ~np.isin(bt.terrain, (0, 1, 6))
            near = way(ground, (u.x, u.y))
            open_squares = list(near)
        if due and last:
            n["facing_wrong"] += FACING_VEC[u.facing] != due
        due = None
        if last and last != (u.x, u.y):
            step = (u.x - last[0], u.y - last[1])
            n["steps"] += 1
            n["steps_not_one_square"] += abs(step[0]) + abs(step[1]) != 1
            due = step if abs(step[0]) + abs(step[1]) == 1 else None
        last = (u.x, u.y)
        key = (bt.cursor, bt.screen, u.moving, tuple(s[:3] for s in sprite_list(bt.vram)))
        still = still + 1 if key == prev else 0
        prev = key
        if still != 30 and not (ride and still == 26):
            continue
        cram = np.frombuffer(core.save(), np.uint8)[CRAM_IN_STATE : CRAM_IN_STATE + 128].view("<u2").astype(int)
        if cram.sum() < 200:
            continue
        rgb = core.rgb()
        for v, want, got, same, total in check(bt, bt.vram, cram, bt.ram, rgb)[:1]:
            n["still_moments"] += 1
            squares.add((u.x, u.y)); facings.add(u.facing)
            n["sprite_list_wrong"] += want != got
            n["pixels_wrong"] += same != total or total < 40
            n["on_blocked_square"] += int(bt.terrain[u.y, u.x]) in (0, 1, 6)
            tiles = unpack_tiles(bt.vram)
            colours = np.dstack([cram & 7, cram >> 3 & 7, cram >> 6 & 7])[0]
            shown = picture_levels(rgb)
            back = np.full((224, 256), -1)
            part = draw_words(rd.map_tiles(bt), tiles)[bt.screen[1] * 24 + 8 :, bt.screen[0] * 24 + 4 :][:224, :256]
            back[: part.shape[0], : part.shape[1]] = part
            _, owner = paint_sprites(tiles, sprite_list(bt.vram))
            free = (back >= 0) & (owner < 0) & (window_layer(bt.ram, bt.vram, tiles) == 0) & (back & 15 != 0)
            wrong = (shown[free] != colours[back[free]]).any(1).mean()
            n["background_wrong"] += wrong > 0.002
            if (want != got or same != total or wrong > 0.002) and len(bad) < 5:
                bad.append((f, (u.x, u.y), want, got, same, total, round(float(wrong), 3)))
            word = next(s[5] for s in sprite_list(bt.vram) if s[0] in (3, 22))
            img = sprite_pixels(tiles, 3, 3, word & 0x7FF)
            img = img[:, ::-1] if word & 0x800 else img
            ys, xs = np.nonzero(img)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                X, Y = xs + want[0] + dx * 24, ys + want[1] + dy * 24
                ok = (X >= 0) & (X < 256) & (Y >= 0) & (Y < 224)
                if ok.sum() > 100:
                    n["one_square_off_tried"] += 1
                    n["one_square_off_caught"] += (shown[Y[ok], X[ok]] == colours[img[ys, xs][ok] + 32]).all(1).mean() < 0.9
    out = {k: int(v) for k, v in n.items()} | dict(different_squares=len(squares), facings=sorted(facings))
    print(Path(state).name, seed, out, *bad, sep="\n  ")
    return out


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "ride" in sys.argv[4:])
