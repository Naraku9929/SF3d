"""The ship of maps 40 and 41 behind its bow, which ship.py builds: the raised deck at the stern with its two flights of steps, the open
railing on posts round it, the solid side further forward, and the hull down to the water. Where the drawing has steps in its outline,
the ship gets a slanting side. Outlines and pictures are taken from the drawing, the heights are made up. All places are those of map 40."""
import numpy as np

import rounds
from abbey import Faces, art

SQ = 24
HIGH, RAIL, KEEL = 0.9, 0.62, -0.9                        # the deck at the stern, the solid side, and how far the hull goes down
TOP, THICK = 0.80, 0.16                                   # the railing above its deck
AFT = [(16.5, 4), (11, 4), (11, 8), (8, 11), (8, 13)]     # the outline of the left half, from the middle of the stern to the bow
FORE = [(8, 13), (8, 14), (8.6, 15.6), (10, 17.6), (10, 21)]
FENCE = [(16.5, 4.35), (11.35, 4.35), (11.35, 8.15), (8.35, 11.15), (8.35, 12.8)]
MARKED = {3: range(11, 17), 4: range(11, 17), 5: (11,), 6: (11,), 7: (10, 11), 8: (9, 10, 11, 14, 15, 16), 9: (8, 9, 10, 14, 15, 16), 10: (8, 9, 10, 11, 14, 15, 16),
          11: (8, 9), 12: (8,), 14: (8, 9), 15: (8, 9), 16: (8, 9, 10), 17: (9, 10), 18: (9, 10), 19: (9, 10)}
MARKED = {(a, y) for y, row in MARKED.items() for x in row for a in (x, 32 - x)}
STAIRS = (12, 13, 19, 20)                                 # over rows 10 and 11
STEPS = 6
CRATES = {41: [(10, 11), (17, 11), (17, 20)]}             # in the battle on deck the general rules leave them flat
MAST = {40: 17, 41: 16}                                   # the mast at the stern: its column
CUT = [(10, 8), (9, 9), (8, 10)]                          # squares the slanting side runs through
UPPER = {(a, y) for y in range(4, 11) for x in range(11, 17) for a in (x, 32 - x)} | {(a, y) for x, y in ((10, 9), (9, 10), (10, 10), (8, 11), (8, 12), (9, 11)) for a in (x, 32 - x)}
UPPER -= {(x, 10) for x in STAIRS}
YELLOW, ORANGE, GREEN = (11.15, 3.4, 11.85, 6.8), (8.15, 10.5, 8.85, 12.8), (14.1, 10.06, 14.9, 10.95)
DARK = (11.75, 24.55, 12.15, 25.2)


POT = (14, 11)                                            # drawn on a bit of the steps


def squares(number):
    return MARKED | {(MAST[number], 4), (MAST[number], 5)} | set(CRATES.get(number, ()))


def levels(lift, hole, dx, dy, pad):
    for x, y in UPPER:
        lift[y + dy + pad, x + dx + pad] = HIGH
        hole[y + dy + pad, x + dx + pad] = True           # its floor is built here


def seats(dx, dy):
    return {(x + dx, y + dy): HIGH * (STEPS - i) / (STEPS + 1) for x in STAIRS for y, i in ((10, 1), (11, 4))}


def outside(x, y):
    """Which dots of a square lie beyond the ship's side."""
    v, u = np.mgrid[0:SQ, 0:SQ]
    X, Z = x + (u + .5) / SQ, y + (v + .5) / SQ
    line = np.array(AFT[1:] + FORE[1:])
    return (np.minimum(X, 33 - X) < np.interp(Z, line[:, 1], line[:, 0])) | (Z < 4)


def sea(wet, dx, dy, pad):
    for y in range(3, 20):
        for x in range(8, 25):
            at = np.s_[(y + dy + pad) * SQ : (y + dy + pad + 1) * SQ, (x + dx + pad) * SQ : (x + dx + pad + 1) * SQ]
            out = outside(x, y)
            wet[at] = True if (min(x, 32 - x), y) in CUT else out


def beside(line, far):
    """The same line, that much further into the ship."""
    q = np.array(line, float)
    d = np.diff(q, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
    if n[0] @ (16.5 - q[0, 0], 12 - q[0, 1]) < 0:
        n = -n
    a, b = np.concatenate([n[:1], n]), np.concatenate([n, n[-1:]])
    m = (a + b) / (1 + (a * b).sum(1))[:, None]
    return q + m * far


def build(place, dx, dy):
    k, W = Faces(place), place.w
    shift = np.array((dx, 0, dy))

    def face(p, t, way, side=1):
        """side -1: the same on the other half of the ship"""
        p = np.array(p, float)
        if side < 0:
            p[:, 0] = 33 - p[:, 0]
            way = (-way[0], *way[1:])
        k.face(p + shift, [(x + dx, y + dy) for x, y in t], way)

    def wall(p, q, high, low, a, way, side):
        """An upright piece from p to q, one part for every square of its length."""
        p, q = np.array(p, float), np.array(q, float)
        n = max(1, int(np.ceil(np.linalg.norm(q - p) - .01)))
        for i in range(n):
            (x0, z0), (x1, z1) = p + (q - p) * i / n, p + (q - p) * (i + 1) / n
            face([(x0, high, z0), (x0, low, z0), (x1, low, z1), (x1, high, z1)], art(*a), way, side)

    def beam(line, wide, top, low, side, ends):
        """A long piece of wood that follows a line."""
        o, i = beside(line, -wide / 2), beside(line, wide / 2)
        for j in range(len(line) - 1):
            along = np.subtract(line[j + 1], line[j])
            out = np.subtract(o[j], i[j])
            n = max(1, int(np.ceil(np.linalg.norm(along))))
            for m in range(n):
                f, g = m / n, (m + 1) / n
                a, b, c, d = (o[j] + (o[j + 1] - o[j]) * f, i[j] + (i[j + 1] - i[j]) * f, i[j] + (i[j + 1] - i[j]) * g, o[j] + (o[j + 1] - o[j]) * g)
                flat = lambda h: [(q[0], h, q[1]) for q in (a, b, c, d)]
                l, t, r, u = YELLOW
                t += (m % 3)
                face(flat(top), [(l, t), (r, t), (r, t + .8), (l, t + .8)], (0, 1, 0), side)
                if low > .1:
                    face(flat(low), art(*ORANGE), (0, -1, 0), side)
                for (p, q), way in (((a, d), out), ((b, c), -out)):
                    wall(p, q, top, low, (ORANGE[0], ORANGE[1], ORANGE[2], ORANGE[1] + .6), (way[0], 0, way[1]), side)
        for e, j in zip(ends, (0, -1)):
            if e:
                way = np.subtract(line[j], line[1 if j == 0 else -2])
                wall(o[j], i[j], top, low, (ORANGE[0], ORANGE[1], ORANGE[2], ORANGE[1] + .6), (way[0], 0, way[1]), side)

    def post(x, z, up, side):
        rings = [(.10, 0), (.17, .12), (.19, .32), (.17, .52), (.10, TOP - THICK)]
        c = np.linspace(0, 2 * np.pi, 9)
        for (r0, h0), (r1, h1) in zip(rings, rings[1:]):
            for a, b in zip(c, c[1:]):
                m = (a + b) / 2
                u = [13.0 + .24 * np.sin(v) * (1 if np.cos(m) >= 0 else -1) for v in (a, b)]
                v = [4.88 - h / TOP * .85 for h in (h0, h1)]
                P = lambda r, q, h: (x + r * np.sin(q), up + h, z + r * np.cos(q))
                face([P(r1, a, h1), P(r0, a, h0), P(r0, b, h0), P(r1, b, h1)], [(u[0], v[1]), (u[0], v[0]), (u[1], v[0]), (u[1], v[1])], (np.sin(m), 0, np.cos(m)), side)

    def posts(line, up, side, skip=False):
        q = np.array(line, float)
        for a, b in zip(q, q[1:]):
            n = max(1, round(np.linalg.norm(b - a) / .9))
            for i in range(n):
                post(*(a + (b - a) * (i + (.5 if skip else 0)) / n), up, side)
        if not skip:
            post(*q[-1], up, side)

    for side in (-1, 1):
        for line, high in ((AFT, HIGH), (FORE, 0.0)):     # the hull
            for p, q in zip(line, line[1:]):
                way = (q[1] - p[1], q[0] - p[0])          # out to the left, and to the back at the stern
                way = (-abs(way[0]), 0, -way[1] if line is FORE else way[1])
                if high:
                    wall(p, q, high, 0, (ORANGE[0], ORANGE[1], ORANGE[2], ORANGE[1] + 1), way, side)
                wall(p, q, 0, KEEL, DARK, way, side)
        beam(FENCE, .46, HIGH + TOP, HIGH + TOP - THICK, side, (False, True))
        posts(FENCE[:1] + FENCE[1:], HIGH, side)
        line = [(8, 14), *FORE[2:-1], (10, 20)]
        beam(beside(line, .45), .9, RAIL, 0, side, (True, True))
        for x, y in CUT:                                  # the deck in the corner of a slanting side
            f = [(x + 1, y), (x, y + 1), (x + 1, y + 1), (x + 1, y + .5)]
            face([(a, HIGH, b) for a, b in f], [(W + 12.02 + (a - x) * .96, 12.02 + (b - y) * .96) for a, b in f], (0, 1, 0), side)
    for x, y in UPPER:                                    # the raised deck, and its edges
        face([(x, HIGH, y), (x, HIGH, y + 1), (x + 1, HIGH, y + 1), (x + 1, HIGH, y)], art(W + x + .02, y + .02, W + x + .98, y + .98), (0, 1, 0))
        for ax, ay, p, q in ((0, 1, (x, y + 1), (x + 1, y + 1)), (1, 0, (x + 1, y), (x + 1, y + 1)), (-1, 0, (x, y), (x, y + 1))):
            n = (x + ax, y + ay)
            if n not in UPPER and not outside(*n).all() and (min(n[0], 32 - n[0]), n[1]) not in CUT:
                wall(p, q, HIGH, 0, GREEN if y == 10 and ay else (ORANGE[0], ORANGE[1], ORANGE[2], ORANGE[1] + 1), (ax, 0, ay), 1)
    for x in STAIRS:
        for i in range(STEPS):
            h, z = HIGH * (STEPS - i) / (STEPS + 1), 10 + i / 3
            t, r = art(x + .02, z + .10, x + .98, z + .30), art(x + .02, z + .01, x + .98, z + .08)
            face([(x, h, z), (x, h, z + 1 / 3), (x + 1, h, z + 1 / 3), (x + 1, h, z)], t, (0, 1, 0))
            wall((x, z + 1 / 3), (x + 1, z + 1 / 3), h, h - HIGH / (STEPS + 1), (x + .02, z + .01, x + .98, z + .08), (0, 0, 1), 1)
            for e, way in ((x, -1), (x + 1, 1)):
                wall((e, z), (e, z + 1 / 3), h, 0, (ORANGE[0], ORANGE[1], ORANGE[0] + .3, ORANGE[1] + .6), (way, 0, 0), 1)
    line = [(14.15, 10.65), (18.85, 10.65)]
    beam(line, .46, HIGH + TOP, HIGH + TOP - THICK, 1, (True, True))
    posts(line, HIGH, 1, skip=True)
    for x, y in CRATES.get(place.number, ()):
        a = art(x + .12, y + .03, x + .88, y + .97)
        x0, x1, z0, z1, h = x + .08, x + .92, y + .08, y + .92, .8
        face([(x0, h, z0), (x0, h, z1), (x1, h, z1), (x1, h, z0)], a, (0, 1, 0))
        for p, q, way in (((x0, z1), (x1, z1), (0, 0, 1)), ((x1, z0), (x0, z0), (0, 0, -1)), ((x0, z0), (x0, z1), (-1, 0, 0)), ((x1, z1), (x1, z0), (1, 0, 0))):
            face([(p[0], h, p[1]), (p[0], 0, p[1]), (q[0], 0, q[1]), (q[0], h, q[1])], a, way)
    x = MAST[place.number] + dx                           # the mast at the stern looks like the one in the middle
    return k.done() + [rounds.build("mast40", x, 3 + dy, lambda X, Y: place.uv(np.float32(X), np.float32(Y + 6)), HIGH)]
