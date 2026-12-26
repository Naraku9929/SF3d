"""Roofs for the buildings that stand open in the game: a headquarters, a weapon shop, a stall or a palace is always drawn from above without
its roof. From the street one sees a roof here; it is off while Max is inside, just as the game lifts the roofs of the other houses.
A roof is laid with the tiles the game has for the other houses of the same town. Where the walls stand is taken from the drawing; the
shape of the roofs is made up."""
import numpy as np

SHIFT, EAVE = 4 / 3, .16
# per map: its roof tiles (numbers of the game's roof pictures): the front and the back, the sides
TILES = {4: (15, 10), 6: (15, 10), 14: (31, 25), 29: (16, 5), 30: (15, 9), 31: (15, 9), 32: (16, 10), 33: (15, 9)}
# per building: where one is inside it (left, top, right, bottom), and its roofs: left, top, right, bottom of the walls as they are drawn from
# above, how many rows of front there are below them, and how steep the roof is
HOUSES = {
    4: [((8, 31, 10, 35), [(7, 30, 11, 34, 1, .6)])],
    6: [((15, 37, 19, 44), [(14, 36, 20, 43, 1, .55)]), ((7, 39, 10, 45), [(6, 38, 11, 44, 1, .6)])],
    14: [((12, 33, 14, 37), [(11, 32, 18, 36, 1, .6)]), ((15, 33, 17, 37), []), ((25, 34, 27, 38), [(24, 33, 28, 37, 1, .6)])],
    29: [((31, 14, 34, 20), [(30, 13, 35, 18, 2, .6)])],
    30: [((16, 12, 18, 16), [(15, 11, 19, 15, 1, .6)])],
    31: [((16, 25, 18, 30), [(15, 24, 19, 29, 1, .6)])],
    32: [((4, 2, 17, 14), [(5, 1, 16, 7, 2, .6), (3, 7, 18, 12, 1, .5), (7, 7, 14, 13, 1, .5)]), ((20, 8, 21, 12), [(19, 7, 22, 11, 1, .6)]),
         ((40, 14, 44, 19), [(39, 13, 45, 18, 1, .6)]), ((34, 18, 37, 23), [(33, 17, 38, 22, 1, .6)]), ((25, 19, 29, 24), [(24, 18, 30, 23, 1, .6)]),
         ((41, 24, 44, 29), [(40, 23, 45, 28, 1, .6)]), ((33, 32, 36, 37), [(32, 31, 37, 36, 1, .6)])],
    33: [((11, 12, 15, 19), [(10, 11, 16, 16, 3, .6)]), ((8, 22, 10, 27), [(7, 21, 14, 25, 1, .6)]), ((11, 22, 13, 27), []), ((19, 23, 21, 27), [(18, 22, 22, 26, 1, .6)])],
}
SAME = {14: {2: 1}, 33: {3: 2}}                           # two rooms under one roof
PIECES = {(k, 910 + i, 0): 0x1000 | t[i] << 16 for k, t in TILES.items() for i in (0, 1)}               # see LENT in townview.py


def inside(number, x, y):
    """In which of these buildings is this square? 0: in none."""
    for i, ((l, t, r, b), _) in enumerate(HOUSES.get(number, ())):
        if l <= x < r and t <= y < b:
            return SAME.get(number, {}).get(i + 1, i + 1)
    return 0


def _clip(poly, axis, at, keep):
    """Cuts a flat shape along a line; keep: +1 what lies above it, -1 below."""
    out = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        a, b = keep * (p[axis] - at), keep * (q[axis] - at)
        if a >= 0:
            out.append(p)
        if a * b < 0:
            f = a / (a - b)
            out.append((p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])))
    return out


def rect(roof):
    """Where it stands: the walls' tops are drawn higher up the map than their feet are."""
    l, t, r, b, rows, _ = roof
    return l, t + SHIFT - 1 + 1 - .02, r, b + rows


def _roof(place, roof, top, out):
    x0, z0, x1, z1 = rect(roof)
    pitch = roof[5]
    x0, z0, x1, z1 = x0 - EAVE, z0 - EAVE, x1 + EAVE, z1 + EAVE
    W, D, low = x1 - x0, z1 - z0, top - EAVE * pitch + .015
    half = min(W, D) / 2
    slope = float(np.hypot(1, pitch))
    # one side after the other: along the eaves (s), and in from them (t)
    for side, (L, at, flat) in enumerate(((W, lambda s, t: (x0 + s, z1 - t), 0), (W, lambda s, t: (x1 - s, z0 + t), 0), (D, lambda s, t: (x1 - t, z1 - s), 1), (D, lambda s, t: (x0 + t, z0 + s), 1))):
        n = np.array([(0, 1, pitch), (0, 1, -pitch), (pitch, 1, 0), (-pitch, 1, 0)][side], np.float32) / slope
        if L > 2 * half + 1e-6:
            whole = [(0, 0), (L, 0), (L - half, half), (half, half)]
        else:
            whole = [(0, 0), (L, 0), (half, half)]
        X, Y = place.kept_at(place.kept[910 + flat, 0])
        step = 1 / slope                                  # as many rows of tiles as the slope is long
        for j in range(int(np.ceil(half / step))):
            band = _clip(_clip(whole, 1, j * step, 1), 1, (j + 1) * step, -1)
            for i in range(int(np.ceil(L))):
                p = _clip(_clip(band, 0, i, 1), 0, i + 1, -1) if len(band) > 2 else []
                for k in range(1, len(p) - 1):
                    for s, t in (p[0], p[k], p[k + 1]):
                        x, z = at(s, t)
                        u, v = (s - i, 1 - (t / step - j)) if not flat else (1 - (t / step - j) if side == 2 else t / step - j, s - i)
                        out.append((x, low + t * pitch, z, *n, *place.uv(np.float32(X + .02 + .96 * u), np.float32(Y + .02 + .96 * v))))
    # the boards under the eaves close the gap between wall and roof
    return out


def on(place):
    """The roofs that are on now, with the height of the walls they lie on."""
    if place.room or place.uncovered or place.number not in HOUSES:
        return
    for i, (_, roofs) in enumerate(HOUSES[place.number]):
        for r in roofs:
            if place.tented != i + 1:
                yield r, float(place.tall[r[1] + place.PAD, r[0] + place.PAD])


def build(place):
    out = []
    for r, top in on(place):
        _roof(place, r, top, out)
    return [np.array(out, np.float32)] if out else []


def height(place, x, z):
    """How high the roof over this point is, without the ground under it; 0 where there is none."""
    best = 0.0
    for r, top in on(place):
        x0, z0, x1, z1 = rect(r)
        d = min(x - x0, x1 - x, z - z0, z1 - z)
        if d > -EAVE:
            best = max(best, top + d * r[5])
    return best


def blocks(place, x, y, z):
    for r, top in on(place):
        x0, z0, x1, z1 = rect(r)
        d = min(x - x0, x1 - x, z - z0, z1 - z)
        if d > -EAVE and top - .1 <= y <= top + d * r[5]:
            return True
    return False
