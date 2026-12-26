"""The hidden cave of map 13 with the blue statue: two steps with eight sides, the statue and its basin, candles, two tables.
Everything stands where the game draws it, and is covered with the game's own picture. (Heights and depths are made up.)"""
import numpy as np

import rounds

PLACE = (13, 3)                                           # map and room (storeys.py)
AREA = (51, 15, 58, 30)                                   # left, top, right, bottom of it on the map
BROWN, WHITE, GREY = (52.5, 18.6), (52.565, 19.625), (52.55, 17.9)
OUTER = ((52.33, 56.63), (18.25, 21.99), (53.65, 55.35), (19.6, 20.55), .16)   # left and right, back and front, the same for its straight sides, height
INNER = ((53.0, 55.99), (18.55, 21.3), (54.0, 55.0), (19.35, 20.3), .32)
SMALL = [(x, z, OUTER[4]) for x, z in ((53.51, 21.45), (55.47, 21.45), (52.57, 20.45), (56.42, 20.45), (52.57, 19.75), (56.42, 19.75), (53.62, 18.62), (55.36, 18.62))]
BIG = [(52.49, 18.5, .62), (56.5, 18.5, .62)]
ROCK = 17.6                                               # where the back wall stands
SEATS = {(54, 21): .16, (54, 20): .53, (54, 19): .87}    # how high one stands on the way up to the basin
HIGH = 1.8
UP = 1.9                                                  # the ground above


def corners(shape):
    (x0, x1), (z0, z1), (a, b), (c, d), _ = shape
    return [(a, z1), (b, z1), (x1, d), (x1, c), (b, z0), (a, z0), (x0, c), (x0, d)]


def inside(shape, x, z):
    m = np.ones(np.shape(x), bool)
    q = corners(shape)
    for (a, b), (c, d) in zip(q, q[1:] + q[:1]):
        m &= (c - a) * (z - b) - (d - b) * (x - a) <= 0
    return m


def clean(left, right):
    """The floor without the things: brown steps, grass under the tables."""
    S = 24
    y, x = np.mgrid[15 * S : 24 * S, 51 * S : 58 * S]
    X, Z = (x + .5) / S, (y + .5) / S
    part, brown = left[y[0, 0] : y[-1, 0] + 1, x[0, 0] : x[0, -1] + 1].copy(), left[int(BROWN[1] * S), int(BROWN[0] * S)]
    on = inside(OUTER, X, Z)
    odd = on & ~np.isin(part, (brown, 0, 14))
    for _ in range(2):
        odd[1:-1, 1:-1] |= odd[:-2, 1:-1] | odd[2:, 1:-1] | odd[1:-1, :-2] | odd[1:-1, 2:]
    part[on & (odd | (Z < 21.05) & (abs(X - 54.5) < 1.05))] = brown
    grass = np.tile(left[22 * S : 23 * S, 52 * S : 53 * S], (9, 7))
    m = ~on & (Z < 23) & (X > 52) & (X < 57)
    part[m] = grass[m]
    part[Z < ROCK] = 0
    right[y[0, 0] : y[-1, 0] + 1, x[0, 0] : x[0, -1] + 1] = part


def statue(left):
    """Which pixels are the statue without its basin: mask, and its first row and column."""
    S, x0, y0 = 24, int(53.4 * 24), int(17.3 * 24)
    p = left[y0 : 20 * S, x0 : int(55.6 * S)]
    y, x = np.mgrid[0 : p.shape[0], 0 : p.shape[1]]
    X, Z = (x + x0 + .5) / S, (y + y0 + .5) / S
    blue = np.isin(p, BLUE) & ~(((X - 54.5) / .74) ** 2 + ((Z - 19.62) / .56) ** 2 < 1) & ~((abs(X - 54.5) < .6) & (Z > 19.4))
    n = blue.astype(int)
    near = sum(np.roll(np.roll(n, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1))
    return blue | np.isin(p, (0, 14)) & (near > 3), x0, y0


BLUE = (1, 11, 12, 2)


def build(place, left):
    out, uv = [], lambda x, y: place.uv(np.float32(x), np.float32(y))

    def faces(p, t):
        out.append(place._facing(np.array(p, np.float32), np.array([[uv(*c) for c in f] for f in t], np.float32)))

    def box(x0, x1, z0, z1, low, high, top, front, side=None):   # top, front: left, top, right, bottom in the picture
        pic = lambda t: [(t[0], t[1]), (t[0], t[3]), (t[2], t[3]), (t[2], t[1])]
        side = side or front
        faces([[(x0, high, z0), (x0, high, z1), (x1, high, z1), (x1, high, z0)], [(x0, high, z1), (x0, low, z1), (x1, low, z1), (x1, high, z1)],
               [(x1, high, z1), (x1, low, z1), (x1, low, z0), (x1, high, z0)], [(x0, high, z0), (x0, low, z0), (x0, low, z1), (x0, high, z1)],
               [(x1, high, z0), (x1, low, z0), (x0, low, z0), (x0, high, z0)]], [pic(top), pic(front), pic(side), pic(side), pic(side)])
    spot = lambda c, r=.02: (c[0] - r, c[1] - r, c[0] + r, c[1] + r)
    # black all round, in place of the ground above
    x0, y0, x1, y1 = AREA
    own = place.own[y0 + 12 : y1 + 12, x0 + 12 : x1 + 12]
    dark = [(x + x0, y + y0) for y, x in np.argwhere(~own)]
    faces([[(x, 0, y), (x, 0, y + 1), (x + 1, 0, y + 1), (x + 1, 0, y)] for x, y in dark], [[(51.5, 15.5)] * 4] * len(dark))
    x0, y0, x1, y1 = x0 + .02, y0 + .02, x1 - .02, y1 - .02
    faces([[(a[0], UP, a[1]), (a[0], 0, a[1]), (b[0], 0, b[1]), (b[0], UP, b[1])] for a, b in (((x0, y1), (x0, y0)), ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)))], [[(51.5, 15.5)] * 4] * 3)
    # rock walls
    P, T = [], []
    for a, b, n in [((52, ROCK), (57, ROCK), 5), ((52, 22.9), (52, ROCK), 5), ((57, ROCK), (57, 22.9), 5)]:
        for i in range(n):
            p, q = (np.array(a) + (np.array(b) - a) * k / n for k in (i, i + 1))
            for k in range(3):
                hi, lo = HIGH * (1 - k / 3), HIGH * (1 - (k + 1) / 3)
                u = 52.02 + (i * 2 + k) % 5 if n == 5 else 0
                P.append([(p[0], hi, p[1]), (p[0], lo, p[1]), (q[0], lo, q[1]), (q[0], hi, q[1])])
                T.append([(u, 16.76), (u, 17.34), (u + .96, 17.34), (u + .96, 16.76)])
    faces(P, T)
    # the two steps
    for s, low in ((OUTER, 0.0), (INNER, OUTER[4])):
        q, h, m = corners(s), s[4], (54.5, 20.0)
        P = [[(m[0], h, m[1]), (a[0], h, a[1]), (b[0], h, b[1]), (m[0], h, m[1])] for a, b in zip(q, q[1:] + q[:1])]
        out.append(place._facing(np.array(P, np.float32), np.array([[uv(c[0] + place.w, c[2]) for c in f] for f in P], np.float32)))
        P = [[(a[0], h, a[1]), (a[0], low, a[1]), (b[0], low, b[1]), (b[0], h, b[1])] for a, b in zip(q, q[1:] + q[:1])]
        faces(P, [[(52.2, 18.45), (52.2, 18.7), (52.8, 18.7), (52.8, 18.45)]] * 8)
    H = INNER[4]
    # tables
    for x in (52, 56):
        box(x + .04, x + .96, 18.15, 18.88, 0, .62, (x + .02, 17.95, x + .98, 18.22), (x + .06, 18.32, x + .94, 18.84))
        P = [[(x + .04, .625, 18.15), (x + .04, .625, 18.88), (x + .96, .625, 18.88), (x + .96, .625, 18.15)]]
        faces(P, [[(x + .02, 17.64), (x + .02, 18.24), (x + .98, 18.24), (x + .98, 17.64)]])
    # basin, and the steps up to it
    out.append(rounds.build("basin13", 54, 19, uv, H))
    for i in range(3):
        y = 20.02 + i * .33
        box(54.02, 54.98, 20.1, 20.42 + i * .27, H, H + .42 - i * .14, (54.04, y, 54.96, y + .15), (54.04, y + .17, 54.96, y + .29))
    # candles
    for x, z, h in SMALL:
        box(x - .06, x + .06, z - .06, z + .06, h, h + .05, spot(BROWN), spot(BROWN))
        box(x - .025, x + .025, z - .025, z + .025, h, h + .24, spot(WHITE, .01), spot(WHITE, .01))
    for x, z, h in BIG:
        box(x - .11, x + .11, z - .11, z + .11, h, h + .1, spot(GREY), spot(GREY))
        box(x - .035, x + .035, z - .035, z + .035, h, h + .34, spot(WHITE, .01), spot(WHITE, .01))
    # the statue: thicker towards the middle of each part
    mask, x0, y0 = statue(left)
    m = np.pad(mask, 1)
    deep, k = np.zeros(m.shape), m.copy()
    while k.any():
        deep += k
        k[1:-1, 1:-1] &= k[:-2, 1:-1] & k[2:, 1:-1] & k[1:-1, :-2] & k[1:-1, 2:]
        k &= np.pad(np.ones((m.shape[0] - 2, m.shape[1] - 2), bool), 1)
        if deep.max() > 12:
            break
    deep = np.where(m, .05 + .24 * np.sqrt(np.minimum(deep, 7) / 7), 0)
    level = lambda y: H + (.5 + (19.05 - y) if y < 19.05 else .5 * (19.95 - min(y, 19.95)) / .9)   # the arms go down beside the basin
    Z, P, T = 18.72, [], []
    for v, u in np.argwhere(m):
        d, X, Y = deep[v, u], (u - 1 + x0) / 24, (v - 1 + y0) / 24
        hi, lo, X1, c = level(Y), level(Y + 1 / 24), X + 1 / 24, (X + 1 / 48, Y + 1 / 48)
        P += [[(X, hi, Z + d), (X, lo, Z + d), (X1, lo, Z + d), (X1, hi, Z + d)], [(X1, hi, Z - d), (X1, lo, Z - d), (X, lo, Z - d), (X, hi, Z - d)]]
        for dv, du, a, b in ((0, -1, (X, hi), (X, lo)), (0, 1, (X1, lo), (X1, hi)), (-1, 0, (X1, hi), (X, hi)), (1, 0, (X, lo), (X1, lo))):
            e = deep[v + dv, u + du]
            if e < d - 1e-6:
                for s in ((1, -1) if e else (0,)):
                    f, g = (d, e) if s > 0 else (-e, -d) if s else (d, -d)
                    P.append([(*a, Z + g), (*b, Z + g), (*b, Z + f), (*a, Z + f)])
        T += [[c] * 4] * (len(P) - len(T))
    out.append(place._facing(np.array(P, np.float32), np.array([[uv(*f[0])] * 4 for f in T], np.float32)))
    return out


def fires():
    """Flames: left, bottom, right, top, how far down the map, how far their light reaches, no wall behind them, seen from all sides."""
    return [(x - .07, h + .23, x + .07, h + .50, z - .05, .42, 9.0, True) for x, z, h in SMALL] + [(x - .1, h + .33, x + .1, h + .7, z - .05, .7, 9.0, True) for x, z, h in BIG]
