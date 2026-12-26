"""Doorways that the game's picture hides: in the side of a wagon, and in the back wall of a house.

The front doorway of a building is seen in the drawing and is cut out in townview.py. These are found in the map itself: a square under
the roof that one can walk on, next to one outside. While the roof is on, the wall is cut open there, and the way in is dark."""
import numpy as np

DEPTH = .5
BACK = {7: [(18, 9)], 8: [(8, 30)], 29: [(40, 21)]}       # back doors: the square in the north wall


def _closed(place, x, y, pad):
    return place.raised[y + pad, x + pad] and place.cover[y + pad, x + pad] and place.own[y + pad, x + pad]


def ways(place):
    """(axis across the wall, where the wall is, from, to along it, sill, top, the way out along that axis: 1 or -1, plain wall or wood)"""
    import camp
    from townview import DOOR, PAD
    out = []
    if place.room:
        return out
    for l, t, r, b in camp.GANGWAY.get(place.number, ()):
        if r - l == 1:                                    # planks from one wagon to the next
            for at, s, c in ((l, 1, l - 1), (r, -1, r)):
                if _closed(place, c, t, PAD):
                    out.append((0, float(at), t + .12, b - .12, camp.FLOOR, camp.FLOOR + min(DOOR, place.high) - .2, s))
    for x, y in BACK.get(place.number, ()):
        if _closed(place, x, y, PAD):
            out.append((2, float(place.Z0[y + PAD, x + PAD]), float(x), x + 1.0, 0.0, float(min(DOOR, place.tall[y + PAD, x + PAD] - .15)), -1))
    return out


def cut(place, walls):
    """Leave the openings out of the upright faces of these walls."""
    found = ways(place)
    if not found:
        return walls
    out = []
    for v in walls:
        q = np.array(v, np.float32).reshape(-1, 8)
        for w in found:
            q = _cut(q, *w)
        out.append(q)
    return out


def _cut(q, axis, at, a0, a1, sill, top, s):
    f, along = q.reshape(-1, 6, 8), 2 - axis
    hit = (np.abs(f[:, :, axis] - at) < .06).all(1) & (np.abs(f[:, 0, 3 + axis]) > .5)
    hit &= (f[:, :, along].max(1) > a0 + .001) & (f[:, :, along].min(1) < a1 - .001) & (f[:, :, 1].min(1) < top - .001)
    if not hit.any():
        return q
    out = [f[~hit].reshape(-1, 8)]
    for g in f[hit]:
        a, b, c, d = g[0], g[1], g[2], g[5]               # top and bottom at one end, bottom and top at the other
        def piece(s0, s1, y1, y0):
            if s1 - s0 < 1e-4 or y1 - y0 < 1e-4:
                return
            def v(k, y):
                up, lo = a + (d - a) * k, b + (c - b) * k
                return lo + (up - lo) * np.clip((y - lo[1]) / max(up[1] - lo[1], 1e-6), 0, 1)
            p = v(s0, y1), v(s0, y0), v(s1, y0), v(s1, y1)
            out.append(np.array([p[k] for k in (0, 1, 2, 0, 2, 3)], np.float32))
        k = [float(np.clip((z - a[along]) / (d[along] - a[along]), 0, 1)) for z in (a0, a1)]
        hi, lo = max(a[1], d[1]), min(b[1], c[1])
        piece(0, min(k), hi, lo), piece(max(k), 1, hi, lo), piece(min(k), max(k), hi, max(top, lo)), piece(min(k), max(k), min(hi, sill), lo)
    return np.concatenate(out)


def build(place):
    """The inside of the openings: a wall on both sides, the floor, and the dark behind."""
    from changer import Kit
    import camp
    found = ways(place)
    if not found:
        return []
    kit = Kit(place)
    w = 2.0 * place.w                                     # the plain pieces beside the drawing: dark, and wall
    dark = (w + .5, 15.5)
    for axis, at, a0, a1, sill, top, s in found:
        end = at - s * DEPTH
        pt = (lambda u, y, v: (u, y, v)) if axis == 0 else (lambda u, y, v: (v, y, u))       # u across the wall, v along it
        def face(*p, art=dark, want):
            n = np.cross(np.subtract(p[1], p[0]), np.subtract(p[2], p[0]))
            kit.face(p if n @ np.array(want, float) > 0 else p[::-1], art)
        out = pt(s, 0, 0)
        face(pt(end, top, a0), pt(end, sill, a0), pt(end, sill, a1), pt(end, top, a1), want=out)
        face(pt(at, top, a0), pt(end, top, a0), pt(end, top, a1), pt(at, top, a1), want=(0, -1, 0))
        face(pt(at, sill + .01, a0), pt(end, sill + .01, a0), pt(end, sill + .01, a1), pt(at, sill + .01, a1), want=(0, 1, 0))
        if place.number in camp.WAGONS:
            l, t, r, b, *_ = camp.WAGONS[place.number][0]
            wood, side = (l + 1.5, b - .5), [(l + 1.02, b - .98), (l + 1.02, b - .02), (l + 1.5, b - .02), (l + 1.5, b - .98)]
        else:
            side = [(w + .02, .02), (w + .02, 1.4), (w + .5, 1.4), (w + .5, .02)]
        for v, way in ((a0, 1), (a1, -1)):
            face(pt(at, top, v), pt(at, sill, v), pt(end, sill, v), pt(end, top, v), art=side, want=pt(0, 0, way))
        if place.number in camp.WAGONS:                   # a frame round it
            for lo, hi, v0, v1 in ((sill, top + .1, a0 - .1, a0), (sill, top + .1, a1, a1 + .1), (top, top + .1, a0, a1)):
                kit.box(*sorted((at - s * .02, at + s * .03)), lo, hi, v0, v1, wood, wood, wood)
    return kit.out
