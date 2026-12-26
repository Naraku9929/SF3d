"""The terraces on the roof of the school in Manarina (map 13): the game draws three of them at once, seen from the front with sky
in between: two small towers at the top with a footbridge, a middle one with a chimney, joined to the lowest by a ladder, and one at the
bottom of a slide. Each is entered from another floor of the school. Here they stand at different heights on its roof.

The drawing shows how high: a front is as many squares tall as the terrace above lies over the one below. All places are in squares of
the map; heights count from the footbridge."""
import numpy as np

import changer
import classroom
import laboratory
import statues

SQ = 24
PLACE = (13, 8)                                           # map and room (storeys.py)
UNIT = 2.6 / 3                                            # height of one square of a drawn front
TOP, MIDDLE, LOW, SLIDE = 0.0, -2.6, -5.2, -5 * UNIT      # the four floors
EDGE, FOOT, NOWHERE = 0.5, -8.4, -30.0                    # the low walls round them; where the towers go into the roof
LADDER, CHUTE = (17, 47, 51), (7, 43, 48)                 # column, first and last edge of the slope
STAIRS = {(17, 40): 1, (14, 46): 1, (20, 49): 1, (9, 48): -1}                          # down into the school, to the right or left
PLAIN, BRICK, STONE = (13.35, 55.3), (17, 41), (6.1, 39.68, 8.9, 39.97)
# terraces: height, floor (left, back, right, front), outer edge of the tower under it
FLOORS = [(TOP, (6, 40, 9, 42.05), (5, 39.35, 9.97, 42.65)), (TOP, (16, 40, 19, 42.05), (15, 39.35, 19.97, 42.65)),
          (MIDDLE, (14, 43.25, 19, 47.05), (13, 42.65, 19.97, 47.6)), (LOW, (17, 47.6, 22, 52.05), (16, 47.6, 22.96, 52.65)),
          (SLIDE, (5, 42.65, 10, 49.05), (4, 42.65, 10.97, 49.64))]
GAPS = [(TOP, (6.97, 42.05, 8.02, 42.65)), (TOP, (15, 41, 16, 42.05)), (TOP, (9, 41, 9.97, 42.05)), (MIDDLE, (16.93, 47.05, 18.03, 47.6)),
        (MIDDLE, (15, 42.65, 19, 43.25)), (LOW, (17, 47.6, 19.97, 48.35))]
# where the drawing shows the front of a tower further down, the tower comes forward that far: left, back, right, front, its floor, the
# floor before it, the drawing of its top, and that of its front, if there is one
BLOCKS = [((18.03, 47.05, 19.97, 51.0), MIDDLE, LOW, (18.03, 47.05, 19.97, 47.64), (18.03, 47.7, 19.97, 50.95)),            # beside the ladder
          ((15, 42.05, 19.97, 46.0), TOP, MIDDLE, (15, 42.03, 19.97, 42.64), (15, 42.75, 19.97, 45.9)),                    # behind the middle terrace
          ((5, 42.05, 6.97, 48.0), TOP, SLIDE, (5, 42.03, 6.97, 42.64), None), ((8.02, 42.05, 9.97, 48.0), TOP, SLIDE, (8.02, 42.03, 9.97, 42.64), None)]  # beside the slide
# low walls: height of the floor, left, back, right, front, the drawing of the top, the sides that face the terrace
WALLS = [(TOP, 5, 39.35, 9.97, 40, (5, 39, 9.97, 39.62), "s"), (TOP, 5, 40, 6, 42.05, (5, 40, 6, 41.7), "e"), (TOP, 9, 40, 9.97, 41, (9, 39.8, 9.97, 40.64), "ws"),
         (TOP, 15, 39.35, 19.97, 40, (15, 39, 19.97, 39.62), "s"), (TOP, 19, 40, 19.97, 42.05, (19, 40, 19.97, 41.7), "w"), (TOP, 15, 40, 16, 41, (15, 39.8, 16, 40.64), "es"),
         (MIDDLE, 13, 42.65, 15, 43.25, (16, 42.03, 18, 42.64), "s"), (MIDDLE, 13, 43.25, 14, 47.05, (13, 44.5, 13.99, 46.9), "e"),
         (MIDDLE, 13, 47.05, 16.93, 47.6, (13, 47.05, 16.93, 47.64), "ne"), (MIDDLE, 19, 42.65, 19.97, 47.05, (19, 45.6, 19.97, 46.9), "w"),
         (LOW, 16, 47.6, 17, 52.05, (16, 50.5, 16.97, 51.9), "e"), (LOW, 19.97, 48.35, 22.96, 49, (20, 48.02, 22.96, 48.6), "s"), (LOW, 22, 49, 22.96, 52.05, (22, 49, 22.96, 51.8), "w"),
         (LOW, 16, 52.05, 22.96, 52.65, (16, 52.03, 22.96, 52.64), "n"),
         (SLIDE, 4, 42.65, 5, 49.05, (4, 45.8, 4.97, 48.8), "e"), (SLIDE, 9.97, 42.65, 10.97, 49.05, (10, 45.8, 10.97, 48.8), "w"),
         (SLIDE, 4, 49.05, 10.97, 49.64, (4, 49.05, 10.97, 49.63), "n")]


def slope(run, high, low, z):
    _, a, b = run
    return high + (low - high) * min(max((z - a) / (b - a), 0.0), 1.0)


def levels(town, shape, pad):
    """How high one stands on every square."""
    out = np.full(shape, NOWHERE, np.float32)
    for y in range(37, min(58, town.a.shape[0])):
        for x in range(0, 25):
            c, d = x + 0.5, y + 0.5
            here = [h for h, _, (l, b, r, f) in FLOORS if l <= c < r and b <= d < f]
            if here:
                out[y + pad, x + pad] = here[0]
            elif 41 <= d < 42 and 9 <= c < 16:
                out[y + pad, x + pad] = TOP
    for (u, a, b), high, low in ((LADDER, MIDDLE, LOW), (CHUTE, TOP, SLIDE)):
        for y in range(a, b):
            out[y + pad, u + pad] = slope((u, a, b) if u == LADDER[0] else (u, a - 0.35, b + 0.25), high, low, y + 0.5)
    for x, y in STAIRS:
        out[y + pad, x + pad] -= 0.35
    return out


def build(place, town):
    out, free = [], (town.a & 0x8000) == 0

    def face(p, t):
        t = np.array([[t] * 4 if len(t) == 2 else t], np.float32)
        out.append(place._facing(np.array([p], np.float32), place.uv(t[..., 0], t[..., 1])))

    def pic(l, t, r, d):
        e = 0.01
        return (l + e, t + e), (l + e, d - e), (r - e, d - e), (r - e, t + e)

    def box(x0, x1, y0, y1, z0, z1, **sides):
        """Sides: n e s w and top, under -> what is drawn there."""
        c = {"s": ((x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)), "n": ((x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (x0, y1, z0)),
             "e": ((x1, y1, z1), (x1, y0, z1), (x1, y0, z0), (x1, y1, z0)), "w": ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)),
             "top": ((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)), "under": ((x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1))}
        for k, t in sides.items():
            face(c[k], t)

    def floor(h, rect):
        l, b, r, f = rect
        xs = sorted({l, r, *range(int(np.ceil(l)), int(np.floor(r)) + 1)})
        zs = sorted({b, f, *range(int(np.ceil(b)), int(np.floor(f)) + 1)})
        for x0, x1 in zip(xs, xs[1:]):
            for z0, z1 in zip(zs, zs[1:]):
                x, y = int((x0 + x1) / 2), int((z0 + z1) / 2)
                if (x, y) in STAIRS:
                    continue
                own = free[y, x] and levels_[y, x] == np.float32(h) and x not in (14, LADDER[0]) or (x, y) in ((17, 41), (18, 41))
                u, v = (x, y) if own else BRICK
                face(((x0, h, z0), (x0, h, z1), (x1, h, z1), (x1, h, z0)), pic(u + x0 - x, v + z0 - y, u + x1 - x, v + z1 - y))

    levels_ = levels(town, (town.a.shape[0], town.a.shape[1]), 0)
    for h, rect, (l, b, r, f) in FLOORS:
        floor(h, rect)
        box(l, r, FOOT, h, b, f, n=PLAIN, e=PLAIN, w=PLAIN)
    for h, rect in GAPS:
        floor(h, rect)
    # the fronts, as drawn where nothing else is drawn before them
    def front(x0, x1, z, hi, lo, y):
        face(((x0, hi, z), (x0, lo, z), (x1, lo, z), (x1, hi, z)), pic(x0, y, x1, y + (hi - lo) / UNIT) if y else PLAIN)
    front(6.97, 8.02, 42.65, TOP, SLIDE, 0)
    front(13, 16, 47.6, MIDDLE, FOOT, 47.7)
    front(16, 18.03, 47.6, MIDDLE, LOW, 0)
    front(16, 22.96, 52.65, LOW, FOOT, 0)
    front(4, 10.97, 49.64, SLIDE, FOOT, 0)
    for h, l, b, r, f, top, inner in WALLS:
        box(l, r, h, h + EDGE, b, f, top=pic(*top), **{k: pic(*STONE) if k in inner else PLAIN for k in "nesw"})
    for (l, b, r, f), high, low, (u0, v0, u1, v1), art in BLOCKS:
        hi, k = high + EDGE, 0.28
        box(l, r, high, hi, b, f, n=pic(*STONE))
        box(l, r, low, hi, b, f, s=pic(*art) if art else PLAIN, e=PLAIN, w=PLAIN)
        for z0, z1, t0, t1 in ((b, b + k, v0, v0 + k), (b + k, f - k, v0 + k, v0 + k + .03), (f - k, f, v1 - k, v1)):    # its top: the ends as drawn, the middle drawn out
            face(((l, hi, z0), (l, hi, z1), (r, hi, z1), (r, hi, z0)), pic(u0, t0, u1, t1))
    # the footbridge
    dark = 12.0, 42.18
    for x in range(10, 15):
        x0 = 9.97 if x == 10 else x
        box(x0, x + 1, -0.28, TOP, 41, 42.05, top=pic(x, 41, x + 1, 42.0), n=dark, s=dark, under=dark)
    # the ladder: two rails and the rungs between them
    u, a, b = LADDER
    n = 14
    for k in range(n):
        z0, z1 = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
        h = slope(LADDER, MIDDLE, LOW, z0)
        t = pic(u, 47 + k % 7 * 4 / 7, u + 1, 47 + (k % 7 + 1) * 4 / 7)
        box(u, u + 1, h - 0.26, h, z0, z1 + 0.03, top=t, s=(u + 0.5, 47.62), e=dark, w=dark, n=dark, under=dark)
    # the slide: a trough with a rim on either side
    u, a, b = CHUTE
    a, z1 = a - 0.35, b + 0.25
    n = 12
    for k in range(n):
        za, zb = a + (z1 - a) * k / n, a + (z1 - a) * (k + 1) / n
        ha, hb = (slope((u, a, z1), TOP + 0.02, SLIDE + 0.03, z) for z in (za, zb))
        ya, yb = 43.2 + 4.6 * k / n, 43.2 + 4.6 * (k + 1) / n
        for x0, x1, da, db in ((u, u + 0.14, 0.2, 0.2), (u + 0.14, u + 0.3, 0.2, 0.0), (u + 0.3, u + 0.7, 0.0, 0.0), (u + 0.7, u + 0.86, 0.0, 0.2), (u + 0.86, u + 1.0, 0.2, 0.2)):
            face(((x0, ha + da, za), (x0, hb + da, zb), (x1, hb + db, zb), (x1, ha + db, za)), pic(x0, ya, x1, yb))
            face(((x1, ha + db - 0.12, za), (x1, hb + db - 0.12, zb), (x0, hb + da - 0.12, zb), (x0, ha + da - 0.12, za)), dark)
        for x, turn in ((u, 1), (u + 1, -1)):
            p = ((x, ha + 0.2, za), (x, ha - 0.1, za), (x, hb - 0.1, zb), (x, hb + 0.2, zb))
            face(p[::turn], dark)
    # staircases down into the school
    for (x, y), way in STAIRS.items():
        h = float(levels_[y, x]) + 0.35
        deep = h - 1.1
        box(x, x + 1, deep, h, y, y + 1)                   # nothing of its own: the sides are the inside of the shaft
        black = x + 0.5, y + 0.08
        face(((x, h, y), (x, deep, y), (x + 1, deep, y), (x + 1, h, y)), black)
        face(((x + 1, h, y + 1), (x + 1, deep, y + 1), (x, deep, y + 1), (x, h, y + 1)), black)
        for q, flip in ((x, 1), (x + 1, -1)):
            face((((q, h, y + 1), (q, deep, y + 1), (q, deep, y), (q, h, y)))[::flip], black)
        for k in range(4):
            l = x + k / 4 if way > 0 else x + 0.75 - k / 4
            u = x + (0.06 + k * 0.24 if way > 0 else 0.78 - k * 0.24)
            top = h - 0.14 - k * 0.24
            lit = (u + 0.08, y + 0.6 + 0.08 * k)
            box(l, l + 0.25, deep, top, y + 0.02, y + 0.98, top=lit, s=lit, **{"e" if way > 0 else "w": black})
    # the chimney
    cx, cz, r = 14.2, 44.4, 0.42
    a = np.linspace(0, 2 * np.pi, 19)
    sn, cs = np.sin(a), np.cos(a)
    def ring(r0, h0, y0, r1, h1, y1):
        P, Q = (np.stack([cx + q * sn, np.full(19, h), cz + q * cs], -1) for q, h in ((r0, h0), (r1, h1)))
        U, V = (np.stack([14.18 + 0.42 * sn, np.full(19, y)], -1) for y in (y0, y1))
        p, t = np.stack([P[:-1], Q[:-1], Q[1:], P[1:]], 1), np.stack([U[:-1], V[:-1], V[1:], U[1:]], 1)
        out.append(place._facing(p, place.uv(t[..., 0], t[..., 1])))
    top = MIDDLE + 3.9
    ring(r, top - 0.3, 42.4, r, MIDDLE, 44.4)
    ring(r + 0.07, top, 40.25, r + 0.07, top - 0.3, 40.55)
    ring(r + 0.07, top - 0.3, 40.55, r, top - 0.3, 40.6)
    lit, black = PLAIN, (16.5, 40.03)
    p = np.stack([cx + np.outer((0, r - .12, r + .07), sn), np.full((3, 19), top), cz + np.outer((0, r - .12, r + .07), cs)], -1)
    for k in range(18):
        face((p[1, k], p[2, k], p[2, k + 1], p[1, k + 1]), lit)
        face((p[0, k], p[1, k], p[1, k + 1], p[0, k + 1]), black)
    # the washing on its line
    for y in (49, 50):
        art = place.art_now[y * SQ : y * SQ + SQ, 21 * SQ : 22 * SQ]
        rows = np.nonzero((art == 1).any(1))[0]
        if len(rows) < 4:
            continue
        z = y + 0.45
        for v, x in np.argwhere(art == 1):
            hi = LOW + 1.05 - (v - rows[0]) / SQ
            p = ((21 + x / SQ, hi, z), (21 + x / SQ, hi - 1 / SQ, z), (21 + (x + 1) / SQ, hi - 1 / SQ, z), (21 + (x + 1) / SQ, hi, z))
            for q in (p, p[::-1]):
                face(q, (21 + (x + 0.5) / SQ, y + (v + 0.5) / SQ))
        box(21, 22, LOW + 1.03, LOW + 1.06, z - 0.015, z + 0.015, n=dark, s=dark, top=dark, under=dark)
        for x in (21.02, 21.97):
            box(x - 0.025, x + 0.025, LOW, LOW + 1.08, z - 0.025, z + 0.025, n=dark, e=dark, s=dark, w=dark, top=dark)
    return out


# The pipe that comes up through three floors of the school, in the same corner of each. The drawing has it across the top of the wall;
# there the squares get plain wall and floor instead, and the pipe stands before them.
PIPE = {0: (22.42, 5.42), 5: (45.42, 42.42), 6: (59.42, 42.42)}                       # room -> where its middle is
PLAIN_BLOCKS = {(21, 4): (0x2A8, 0x012), **laboratory.PLAIN, **statues.PLAIN, **classroom.PLAIN, (44, 41): (0x2A8, 0x012), (45, 41): (0x355, 0x01A),
                (45, 42): (0x35F, 0x02A), changer.WALL[0]: changer.WALL[1:], (58, 41): (0x2A8, 0x012), (59, 41): (0x355, 0x01A), (59, 42): (0x360, 0x02A)}
MOUTH, BODY = (900, 0), (901, 0)                          # names for the two pieces of its drawing, which are kept apart (LENT in townview.py)
PIECES = {(13, *MOUTH): 0x355, (13, *BODY): 0x35F}


def without_pipe(a):
    a = a.copy()
    for (x, y), (old, new) in PLAIN_BLOCKS.items():
        if a[y, x] & 0x3FF == old:
            a[y, x] = a[y, x] & 0xFC00 | new
    return a


def pipe(place, pad):
    x, z = PIPE[place.room]
    j, i = int(z) + pad, int(x) + pad
    if place.cover[j, i] or not place.own[j, i]:
        return []
    out, (mu, mv), (bu, bv) = [], *(place.kept_at(place.kept[k]) for k in (MOUTH, BODY))
    a = np.linspace(0, 2 * np.pi, 21)
    sn, cs = np.sin(a), np.cos(a)

    def ring(r0, h0, t0, r1, h1, t1):
        P, Q = (np.stack([x + r * sn, np.full(21, h), z + r * cs], -1) for r, h in ((r0, h0), (r1, h1)))
        p, t = np.stack([P[:-1], Q[:-1], Q[1:], P[1:]], 1), np.stack([t0[:-1], t1[:-1], t1[1:], t0[1:]], 1)
        out.append(place._facing(p, place.uv(t[..., 0], t[..., 1])))
    at = lambda u, v, y: np.stack([u + .29 + .25 * sn, np.full(21, v + y)], -1)
    spot = lambda u, v: np.tile(np.array([[mu + u, mv + v]]), (21, 1))
    r, top, low = 0.36, float(place.high) + 0.2, 0.0
    collar = top - 0.3
    for k in range(4):
        hi, lo = collar + (low - collar) * k / 4, collar + (low - collar) * (k + 1) / 4
        ring(r, hi, at(bu, bv, .02), r, lo, at(bu, bv, .5))
    ring(r + .07, top, at(mu, mv, .34), r + .07, collar, at(mu, mv, .56))
    ring(r + .07, collar, at(mu, mv, .55), r, collar, at(mu, mv, .56))
    ring(r - .06, top, spot(.06, .69), r + .07, top, spot(.06, .69))
    ring(0.0, top - .02, spot(.2, .2), r - .05, top - .02, spot(.2, .2))
    return out
