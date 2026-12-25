"""The top of the bell tower of Shade Abbey (map 8): the game draws it from outside, with a roof over an arch. Here it is the
floor one stands on with a low wall round it, a post on each corner, and the bell on a beam. Covered with the game's own picture;
the heights are made up. All places are in squares of the map."""
import numpy as np

PLACE = (8, 4)                                            # map and room (storeys.py)
OUT = (28.0, 24.33, 33.0, 28.67)                         # left, back, right, front of the tower below
IN = (28.85, 25.0, 32.15, 28.0)
LOW, POST, HIGH = .7, .5, 2.35


def build(place):
    out = []

    def face(p, t):
        t = np.array([t], np.float32)
        out.append(place._facing(np.array([p], np.float32), place.uv(t[..., 0], t[..., 1])))

    def box(x0, z0, x1, z1, lo, hi, pic, top):
        """pic, top: left, top, right, bottom of its sides and its top in the picture"""
        a, b, c, d = pic
        t = ((a, b), (a, d), (c, d), (c, b))
        face(((x0, hi, z1), (x0, lo, z1), (x1, lo, z1), (x1, hi, z1)), t)
        face(((x1, hi, z0), (x1, lo, z0), (x0, lo, z0), (x0, hi, z0)), t)
        face(((x1, hi, z1), (x1, lo, z1), (x1, lo, z0), (x1, hi, z0)), t)
        face(((x0, hi, z0), (x0, lo, z0), (x0, lo, z1), (x0, hi, z1)), t)
        a, b, c, d = top
        face(((x0, hi, z0), (x0, hi, z1), (x1, hi, z1), (x1, hi, z0)), ((a, b), (a, d), (c, d), (c, b)))
        face(((x0, lo, z1), (x0, lo, z0), (x1, lo, z0), (x1, lo, z1)), ((a, b), (a, d), (c, d), (c, b)))
    plain, wall = (29.2, 29.2, 30.6, 29.9), (28.05, 28.1, 32.95, 28.95)
    x0, z0, x1, z1 = OUT
    u0, v0, u1, v1 = IN
    box(x0, z0, x1, v0, 0, LOW, wall, plain)
    box(x0, v1, x1, z1, 0, LOW, wall, plain)
    box(x0, v0, u0, v1, 0, LOW, plain, plain)
    box(u1, v0, x1, v1, 0, LOW, plain, plain)
    for x in (x0, x1 - POST):
        for z in (z0, z1 - POST):
            box(x, z, x + POST, z + POST, LOW, HIGH, (28.02, 29.1, 28.6, 31.9), plain)
    # the bell, turned from its picture, under a beam
    mx, mz, top = 30.5, z0 + .95, HIGH - .02
    wood = (29.3, 21.3, 31.7, 21.45)
    box(x0, z0, x1, z0 + .2, top - .16, top + .02, wood, wood)
    box(mx - .09, z0 + .2, mx + .09, mz + .1, top - .1, top + .02, wood, wood)
    a = np.linspace(0, 2 * np.pi, 21)
    sn, cs = np.sin(a), np.cos(a)
    rings = [(23.36, .10, 0), (23.42, .26, .06), (23.6, .36, .2), (23.95, .40, .5), (24.1, .47, .62), (24.22, .47, .70), (24.22, .0, .70)]   # its place in the picture, its radius, how far down
    for (ya, ra, ha), (yb, rb, hb) in zip(rings, rings[1:]):
        P, Q = (np.stack([mx + r * sn, np.full(21, top - h), mz + r * cs], -1) for r, h in ((ra, ha), (rb, hb)))
        U, V = (np.stack([30.46 + r * .95 * sn, np.full(21, y)], -1) for r, y in ((ra, ya), (rb, yb)))
        p = np.stack([P[:-1], Q[:-1], Q[1:], P[1:]], 1)
        t = np.stack([U[:-1], V[:-1], V[1:], U[1:]], 1)
        out.append(place._facing(p, place.uv(t[..., 0], t[..., 1])))
    return out
