"""Shade Abbey (map 8) from outside: the porch of the church, and the graves beside it.

The porch is drawn from the front: two pillars, a wall between them with an opening in steps, the floor behind it and three steps up
to that floor. The altar inside stands on a floor that is two steps higher. The graves are stones that stand up, each with a hole in the ground before it. Covered with the game's own picture;
the heights are made up. All places are in squares of the map."""
import numpy as np

SQ = 24
NUMBER = 8
LEFT, RIGHT = 6, 10                                       # the columns of the pillars; between them one walks
BACK, FRONT, FOOT = 24, 27.0, 28.0                        # where the floor begins, where the steps begin, and where they end
FLOOR = .36
PILLAR, ROUND = 27.12, .42                                # how far to the front the pillars stand, and half their width
WALL = 27.0, 27.4                                         # the wall between them
STAIR = ((7.0, .9), (7.65, .65), (8.0, .4), (9.0, .4), (9.35, .65), (10.0, 0))          # the opening: from which column on, how far down the wall comes
RED = (18, 10)                                            # the tiles on the sides of its roof: row, column
BOARDS = 0x2A
STONES = [(x, y) for y in (23, 25, 27) for x in range(1, 5) if (y, x) not in ((25, 4), (27, 4))]
GRASS, DEEP = 3, .42                                      # the colour of the ground under the stones, and how deep the holes are
HOLE = (.5, .5, .40, .30), (.5, .49, .39, .19)             # middle and half the size of a hole, and the same in the drawing
SEATS = {(x, y): FLOOR for x in (7, 8, 9) for y in (24, 25, 26)}
SEATS |= {(x, 27): FLOOR * .6 for x in (7, 8, 9)} | {(x, 23): FLOOR * .5 for x in (7, 8, 9)}
SEATS |= {(x, y + 1): -.3 for x, y in STONES}
RAISED, TILES = .3, 0x188                                 # the floor round the altar: how high it is, and its picture
CORNERS = (4, 12)                                         # there the steps are a square further back
STEPS = [(x, 8 if x in CORNERS else 9) for x in range(4, 13)]
SEATS |= {q: RAISED * .5 for q in STEPS}
SUN, FIGURE = (8, 3), (8, 5)                              # the ornament, two squares high, and the suit of armour that stands below it for a while
KEPT = ((7, 3), (9, 3)), (8, 3)                           # squares of floor under the wall, where their drawings are kept
ARMOUR = 0x2A4


def mark(counter, refloor, hole, lift):
    """No boxes and no fronts on these squares."""
    for x in (LEFT, RIGHT):
        counter[24:28, x] = refloor[24:28, x] = True
    for x, y in STONES:
        counter[y, x] = refloor[y, x] = True
    for x, y in STONES:
        hole[y + 1, x] = True
    lift[4:9, 4:13] = RAISED
    for x in CORNERS:
        lift[8, x] = 0


def clean(place, left, right):
    """The floor without the walls that are drawn over it, and grass under the stones."""
    at = lambda x, y: right[y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
    for x in (7, 8, 9):
        for y in (18, 23, 24, 25, 26):
            at(x, y)[:] = place._block(BOARDS)
    for x, y in STONES:
        at(x, y)[:] = GRASS
    for y in range(4, 9):
        for x in range(4, 13):
            if (x, y) not in STEPS:
                at(x, y)[:] = place._block(TILES)
    if place.cover0[FIGURE[1], FIGURE[0]]:
        return
    wall = lambda x, y: left[y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
    for i, q in enumerate(KEPT[0]):                       # both stand before the wall, which is plain behind them
        at(*q)[:] = wall(SUN[0], SUN[1] + i)
    at(*KEPT[1])[:] = wall(*FIGURE)
    plain = wall(SUN[0], SUN[1] + 1)[20].copy()
    for x, y, v in ((8, 3, 3), (8, 4, 0), (8, 5, 0)):
        wall(x, y)[v:] = plain
    for x in (7, 9):                                      # no floor on the wall
        wall(x, 5)[8:] = wall(x, 5)[7]


class Faces:
    """Collects flat pieces and turns them into triangles all at once, which is much faster than one by one."""

    def __init__(self, place):
        self.place, self.p, self.t, self.way, self.dim = place, [], [], [], []

    def face(self, p, t, way, dim=1.0):
        """One flat piece, seen from the side `way` points to. dim: length of its normal, below 1 for what lies low but not under water"""
        self.p.append(p)
        self.t.append(t if isinstance(t[0], (tuple, list, np.ndarray)) else (t,) * 4)
        self.way.append(way)
        self.dim.append(dim)

    def done(self):
        if not self.p:
            return []
        p, t = np.array(self.p, np.float32), np.array(self.t, np.float32)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) + np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])
        back = (n * np.array(self.way, float)).sum(1) < 0
        p[back], t[back] = p[back][:, ::-1], t[back][:, ::-1]
        q = self.place._facing(p, self.place.uv(t[..., 0], t[..., 1])).reshape(len(p), -1, 8)
        q[:, :, 3:6] *= np.array(self.dim, np.float32)[:, None, None]
        return [q.reshape(-1, 8)]

    def box(self, x0, x1, y0, y1, z0, z1, top, front, side):
        self.face(((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)), top, (0, 1, 0))
        self.face(((x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)), front, (0, 0, 1))
        self.face(((x0, y1, z0), (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)), side, (0, 0, -1))
        self.face(((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), side, (-1, 0, 0))
        self.face(((x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1)), side, (1, 0, 0))


def art(l, t, r, d):
    return (l, t), (l, d), (r, d), (r, t)


def porch(place, pad, k):
    closed = bool(place.cover[23 + pad, 8 + pad])
    top = float(place.tall[23 + pad, 8 + pad]) if closed else float(place.high)
    plaster, dark, grey = (8.5, 24.7), (9.8, 24.7), (6.5, 20.5)
    back = float(place.Z1[23 + pad, LEFT + pad])
    # the floor, a step down into the church, and three steps down to the path
    for x in (7, 8, 9):
        for z in (24, 25, 26):
            k.face(((x, FLOOR, z), (x, FLOOR, z + 1), (x + 1, FLOOR, z + 1), (x + 1, FLOOR, z)), art(x + .02, 26.02, x + .98, 26.98), (0, 1, 0))
        k.face(((x, FLOOR, BACK), (x, 0, BACK), (x + 1, 0, BACK), (x + 1, FLOOR, BACK)), (8.5, 27.3), (0, 0, -1))
        k.box(x, x + 1, 0, FLOOR / 2, BACK - .6, BACK, art(x + .02, 26.1, x + .98, 26.45), (8.5, 27.3), (8.5, 27.3))
        for i in range(3):
            a, h = FRONT + i / 3, FLOOR * (3 - i) / 3
            row = 27 + i / 3
            k.box(x, x + 1, 0, h, a, a + 1 / 3, art(x + .02, row + .01, x + .98, row + .17), art(x + .02, row + .17, x + .98, row + .32), (8.5, 27.3))
    # the walls at the sides, as far as the pillars
    for x in (LEFT, RIGHT):
        inner, outer = (x + 1, x) if x == LEFT else (x, x + 1)
        s = 1 if x == LEFT else -1
        k.face(((outer, top, back - .01), (outer, 0, back - .01), (outer, 0, PILLAR), (outer, top, PILLAR)), plaster, (-s, 0, 0))
        k.face(((inner, top, back - .01), (inner, 0, back - .01), (inner, 0, PILLAR), (inner, top, PILLAR)), plaster if s > 0 else dark, (s, 0, 0))
        k.face(((x, top, PILLAR), (x, 0, PILLAR), (x + 1, 0, PILLAR), (x + 1, top, PILLAR)), plaster, (0, 0, 1))
        if not closed:
            for a in np.arange(back, PILLAR, 1.0):
                b = min(a + 1, PILLAR)
                k.face(((x, top, a), (x, top, b), (x + 1, top, b), (x + 1, top, a)), art(x + .01, 20.01, x + .99, 20.01 + .98 * (b - a)), (0, 1, 0))
        # the pillar
        n = 14
        w = np.linspace(-np.pi, np.pi, n + 1)
        mx = x + .5
        ring = lambda r, h: [(mx + r * np.sin(a), h, PILLAR + r * np.cos(a)) for a in w]
        line = lambda a: 10.27 + .60 * (np.sin(a if abs(a) <= np.pi / 2 else np.sign(a) * np.pi - a) + 1) / 2
        parts = [(ROUND, 0, ROUND, top - .3, 27.35, 24.5), (ROUND, top - .3, ROUND + .1, top - .16, 24.3, 24.24), (ROUND + .1, top - .16, ROUND + .1, top - .01, 24.2, 24.1)]
        for r0, h0, r1, h1, v0, v1 in parts:
            lo, hi = ring(r0, h0), ring(r1, h1)
            for i in range(n):
                m = (w[i] + w[i + 1]) / 2
                t = ((line(w[i]), v1), (line(w[i]), v0), (line(w[i + 1]), v0), (line(w[i + 1]), v1)) if v0 > 24.4 else (6.5, 24.2) if v0 < 24.25 else (6.5, 24.14)
                k.face((hi[i], lo[i], lo[i + 1], hi[i + 1]), t, (np.sin(m), 0, np.cos(m)))
        lid = ring(ROUND + .1, top - .01)
        for i in range(0, n, 2):
            k.face((lid[i], lid[i + 1], lid[i + 2], (mx, top - .01, PILLAR)), grey, (0, 1, 0))
    # the notice on the left one
    z = PILLAR + ROUND + .04
    k.box(6.2, 6.86, .75, 1.38, z - .1, z, (6.6, 26.38), art(6.36, 26.36, 6.97, 26.97), (6.6, 26.38))
    if not closed:
        return
    for (a, h), (b, h2) in zip(STAIR, STAIR[1:]):
        lo = top - h
        pic = art(7.02 + (a - 7) * .87, 24.02, 7.02 + (b - 7) * .87, 24.02 + h * 1.02)
        k.face(((a, top, WALL[1]), (a, lo, WALL[1]), (b, lo, WALL[1]), (b, top, WALL[1])), pic, (0, 0, 1))
        k.face(((a, top, WALL[0]), (a, lo, WALL[0]), (b, lo, WALL[0]), (b, top, WALL[0])), plaster, (0, 0, -1))
        k.face(((a, lo, WALL[0]), (a, lo, WALL[1]), (b, lo, WALL[1]), (b, lo, WALL[0])), dark, (0, -1, 0))
        if h2:
            lo2 = top - h2
            k.face(((b, lo, WALL[0]), (b, lo2, WALL[0]), (b, lo2, WALL[1]), (b, lo, WALL[1])), dark, (np.sign(lo2 - lo), 0, 0))
    k.face(((6, top - .005, back), (6, top - .005, PILLAR + .3), (11, top - .005, PILLAR + .3), (11, top - .005, back)), dark, (0, -1, 0))


def roof(place, pad, k, pitch, eave):
    """The roof of the church goes on over the porch, with the same slopes."""
    if not place.cover[23 + pad, 8 + pad]:
        return
    top, z1, z0 = float(place.tall[23 + pad, 8 + pad]) + .01, PILLAR + ROUND + .12, float(place.Z1[23 + pad, 8 + pad])
    mid, half = 8.5, 2.5
    grow = half + eave
    face_ = place._tiles([m for m in place.closed if m[23 + pad, 8 + pad]][0])
    lift = lambda u: top + u * pitch                      # u: how far in from the edge of the wall

    def piece(side, spot, a0, a1, b0, b1, u0, u1, way):
        """Between u0 and u1, from a0..a1 below to b0..b1 above, cut at whole squares."""
        ty, tx = face_[side]
        X, Y = place.sx[ty, tx], place.sy[ty, tx]
        for i in range(int(np.floor(min(a0, b0))), int(np.ceil(max(a1, b1)))):
            s = [np.clip(i, a0, a1), np.clip(i + 1, a0, a1), np.clip(i + 1, b0, b1), np.clip(i, b0, b1)]
            if s[1] - s[0] < 1e-4 and s[2] - s[3] < 1e-4:
                continue
            f = np.floor(u0 + 1e-6)
            def t(a, u):
                p, q = np.clip(a - i, .02, .98), np.clip(u - f, .02, .98)
                return (X + p, Y + 1 - q) if side == 0 else (X + 1 - q, Y + p)
            k.face([spot(s[0], u0), spot(s[1], u0), spot(s[2], u1), spot(s[3], u1)], [t(s[0], u0), t(s[1], u0), t(s[2], u1), t(s[3], u1)], way)
    cuts = [-eave, 0, .5, 1, 1.5, 2, 2.5]
    for u0, u1 in zip(cuts, cuts[1:]):
        piece(0, lambda a, u: (a, lift(u), z1 - u), mid - half + u0, mid + half - u0, mid - half + u1, mid + half - u1, u0, u1, (0, 1, 1))
        for side, s in ((2, 1), (3, -1)):
            piece(side, lambda a, u: (mid + s * (half - u), lift(u), a), z0 - u0 - .01, z1 - u0, z0 - u1 - .01, z1 - u1, u0, u1, (s, 1, 0))


def grave(place, k, x, y):
    """The stone: every line of dots of the drawing is a thin bar. Then the hole before it."""
    pic = place.art_now[y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
    m = np.isin(pic, (1, 7, 8))
    p = np.pad(m, 1)
    m = m | (pic == 14) & (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])
    m[23:] = False
    d, z, tall = 1 / SQ, y + .8, 1.12
    for v in range(23):
        e = np.flatnonzero(np.diff(np.pad(m[v].astype(int), 1)))
        for a, b in zip(e[::2], e[1::2]):
            x0, x1, h, g = x + a * d, x + b * d, (23 - v) * d * tall, d * tall
            wide = .11 if v < 19 else .15
            t = art(x0 + .2 * d, y + (v + .3) * d, x1 - .2 * d, y + (v + .7) * d)
            k.box(x0, x1, h - g, h, z - wide, z + wide, (x + 8.5 * d, y + 5.5 * d), t, (x + 7.5 * d, y + 16.5 * d))
    y += 1
    (cx, cy, rx, ry), (ax, ay, sx, sy) = HOLE
    w = np.linspace(0, 2 * np.pi, 21)
    rim = [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in w]
    pics = [(ax + sx * np.cos(a), ay + sy * np.sin(a)) for a in w]

    def edge(a):                                          # where a line from the middle meets the edge of the square
        c, s = np.cos(a), np.sin(a)
        r = .5 / max(abs(c), abs(s))
        return .5 + r * c, .5 + r * s
    turn = [5 * np.pi / 4 - 2 * np.pi, np.pi / 4, 3 * np.pi / 4, 5 * np.pi / 4, 7 * np.pi / 4]
    for i in range(20):
        a, b = w[i], w[i + 1]
        cuts = [a] + [q for q in turn if a + 1e-6 < q < b - 1e-6] + [b]
        for p, q in zip(cuts, cuts[1:]):
            r = lambda c, C: ((C[i][0] * (b - c) + C[i + 1][0] * (c - a)) / (b - a), (C[i][1] * (b - c) + C[i + 1][1] * (c - a)) / (b - a))
            A, B, C, D = r(p, rim), r(q, rim), edge(q), edge(p)
            e = lambda s: (float(np.clip(s[0], .01, .99)), float(np.clip(s[1], .01, .99)))
            k.face([(x + s, 0, y + t) for s, t in (A, B, C, D)], [(x + s, y + t) for s, t in (r(p, pics), r(q, pics), e(C), e(D))], (0, 1, 0))
        inn = lambda j, f: (x + cx + (rim[j][0] - cx) * f, y + cy + (rim[j][1] - cy) * f)
        pic_ = lambda j, f: (x + ax + (pics[j][0] - ax) * f, y + ay + (pics[j][1] - ay) * f)
        (x0, z0), (x1, z1), (x2, z2), (x3, z3) = inn(i, 1), inn(i, .8), inn(i + 1, .8), inn(i + 1, 1)
        k.face(((x0, 0, z0), (x1, -DEEP, z1), (x2, -DEEP, z2), (x3, 0, z3)), (pic_(i, .98), pic_(i, .7), pic_(i + 1, .7), pic_(i + 1, .98)),
               (x + cx - (x0 + x3) / 2, .2, y + cy - (z0 + z3) / 2), .5)
        c = (x + cx, -DEEP, y + cy)
        k.face(((x1, -DEEP, z1), (x2, -DEEP, z2), c, c), (pic_(i, .7), pic_(i + 1, .7), (x + ax, y + ay), (x + ax, y + ay)), (0, 1, 0), .5)


def bars(place, k, pic, squares, colours, x0, top, z, deep, size):
    """A drawing that stands up: every line of dots is a thin bar. squares: where it is kept for the graphics card, from the top down."""
    if colours:
        m = np.isin(pic, colours)
        p = np.pad(m, 1)
        m |= np.isin(pic, (0, 14)) & (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])
    else:                                                 # all but the plaster round it
        out, wall = np.zeros(pic.shape, bool), np.isin(pic, (5, 6))
        out[0], out[-1], out[:, 0], out[:, -1] = wall[0], wall[-1], wall[:, 0], wall[:, -1]
        while True:
            p = np.pad(out, 1)
            more = (out | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & wall
            if (more == out).all():
                break
            out = more
        m = ~out
        m[:3] &= pic[:3] != 6
    d, W = 1 / SQ, place.w
    for v in range(len(pic)):
        X, Y = squares[v // SQ]
        e = np.flatnonzero(np.diff(np.pad(m[v].astype(int), 1)))
        for a, b in zip(e[::2], e[1::2]):
            t = art(W + X + (a + .2) * d, Y + (v % SQ + .3) * d, W + X + (b - .2) * d, Y + (v % SQ + .7) * d)
            k.box(x0 + a * d * size, x0 + b * d * size, top - (v + 1) * d * size, top - v * d * size, z, z + deep, t[0], t, t[0])


def altar(place, pad, k, town):
    if place.cover0[FIGURE[1], FIGURE[0]]:
        return
    for x, y in STEPS:
        k.box(x, x + 1, 0, RAISED, y, y + 1 / 3, art(x + .02, y + .01, x + .98, y + .32), art(x + .02, y + .5, x + .98, y + .6), (x + .5, y + .58))
        for i in (1, 2):
            a, h = y + i / 3, RAISED * (3 - i) / 3
            row = y + (.35 if i == 1 else .68)
            k.box(x, x + 1, 0, h, a, a + 1 / 3, art(x + .02, row, x + .98, row + .09), art(x + .02, row + .12, x + .98, row + .2), (x + .5, y + .58))
    wall = float(place.Z1[2 + pad, SUN[0] + pad])
    size, all_ = .76, place.words_picture(town)
    pic = lambda q, n: all_[q[1] * SQ : (q[1] + n) * SQ, q[0] * SQ : (q[0] + 1) * SQ]
    bars(place, k, pic(SUN, 2), KEPT[0], None, SUN[0] + .5 - size / 2, float(place.high) - .06, wall, .05, size)
    if town.a[FIGURE[1], FIGURE[0]] & 0x3FF == ARMOUR:
        bars(place, k, pic(FIGURE, 1), KEPT[1:], (1, 7, 8), FIGURE[0], RAISED + 1, wall + .45, .16, 1)


def build(place, pad, pitch, eave, town):
    k = Faces(place)
    porch(place, pad, k)
    roof(place, pad, k, pitch, eave)
    altar(place, pad, k, town)
    for x, y in STONES:
        grave(place, k, x, y)
    return k.done()
