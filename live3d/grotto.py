"""The two caves under the school of Manarina (map 13): the one with the pool below the chamber of water (sanctum.py), and the path to the
statue (shrine.py). Rock stands all round, high behind and low in front so that one can look in; the grass goes right up to it.
Its line follows the drawing; the heights are made up."""
import numpy as np

from changer import Kit

NUMBER = 13
ROCK, GRASS, BRICK, PALE = (44.5, 17.88, 45.9, 18.92), (43, 21), (42, 13), (42.5, 4.3)                  # where the drawing shows them
POOL, LEVEL, BED = (41, 22), -0.03, -0.12                 # its square, and the heights of the water and the bed: one can wade in it
SPIKES = [(41.17, 19.33), (41.5, 19.6), (41.58, 19.12), (41.85, 19.3), (41.25, 19.83), (41.92, 19.83)]          # and four squares to the right
# the foot of the rock, with the cave to the left of the line: x, z, height, how far the rock goes on behind it
EDGES = {2: [[(42.99, 15.02, 2.1, 2.2), (42.97, 16.2, 2.0, 2.2), (42.95, 17.6, 1.9, 2.2), (42.9, 18.35, 1.85, 2.2), (42.3, 18.5, 1.8, 3.3), (41.6, 18.72, 1.75, 3.4),
              (40.98, 18.85, 1.7, 1.6), (40.96, 19.8, 1.6, .9), (40.98, 21.0, 1.35, .8), (40.94, 22.2, 1.0, .7), (40.97, 23.0, .75, .7), (41.05, 23.98, .5, .6),
              (41.8, 24.03, .4, .55), (42.5, 24.05, .42, .55), (42.6, 24.6, .4, .7), (42.62, 25.2, .42, .75), (42.62, 26.1, .4, .85), (42.8, 26.4, .4, .9), (43.5, 26.45, .4, .7), (44.2, 26.4, .4, .9), (44.38, 26.1, .4, .85), (44.38, 25.2, .42, .75), (44.4, 24.6, .4, .7), (44.5, 24.05, .42, .55), (45.2, 24.03, .4, .55), (45.95, 23.98, .5, .6),
              (46.03, 23.0, .75, .7), (46.06, 22.2, 1.0, .7), (46.02, 21.0, 1.35, .8), (46.04, 19.8, 1.6, .9), (46.02, 18.95, 1.7, 1.6), (45.3, 18.9, 1.75, 3.4),
              (44.7, 18.85, 1.8, 3.3), (44.2, 18.6, 1.85, 2.4), (44.05, 17.6, 1.9, 2.2), (44.03, 16.2, 2.0, 2.2), (44.01, 15.02, 2.1, 2.2)]],
         3: [[(51.98, 22.5, 1.2, .6), (52.0, 22.95, .6, .6), (52.5, 23.03, .42, .55), (53.02, 23.1, .42, .5), (53.02, 24.5, .4, .5), (53.02, 26.0, .42, .5), (53.02, 28.2, .4, .5)],
             [(53.98, 28.2, .4, .5), (53.98, 26.0, .42, .5), (53.98, 24.5, .4, .5), (53.98, 23.1, .42, .5), (55.5, 23.02, .42, .55), (57.0, 22.95, .6, .6), (57.02, 22.5, 1.2, .6)]]}
FLOOR = {2: [(41, 18, 46, 24), (42, 24, 45, 27)], 3: [(52, 21, 57, 23), (53, 23, 54, 28)]}              # squares of grass
ALL = {2: (39, 15, 48, 28), 3: (51, 22, 58, 30)}


def squares(room):
    return [(x, y) for x0, y0, x1, y1 in FLOOR[room] for y in range(y0, y1) for x in range(x0, x1)]


def mark(m):
    for r in ALL:
        x0, y0, x1, y1 = ALL[r]
        for y in range(y0 + (4 if r == 2 else 0), y1):
            for x in range(x0, x1):
                m[y, x] = True
    m[16:19, 39:43] = m[16:19, 44:48] = True


def levels(place, pad):
    if place.room == 2:
        place.hole[POOL[1] + pad, POOL[0] + pad] = True


def ground(place, pad):
    """Where there is a floor."""
    x0, y0, x1, y1 = ALL[place.room]
    steps = place.own.copy()
    place.own = place.own.copy()
    place.own[y0 + pad : y1 + pad, x0 + pad : x1 + pad] = False
    for x, y in squares(place.room):
        place.own[y + pad, x + pad] = True
    for x, y in [(43, y) for y in range(15, 19)] if place.room == 2 else [(53, 28), (53, 29)]:
        place.own[y + pad, x + pad] = steps[y + pad, x + pad]


def dry(place, pad):
    x0, y0, x1, y1 = ALL[place.room]
    place.wet[(y0 + pad) * 24 : (y1 + pad) * 24, (x0 + pad) * 24 : (x1 + pad) * 24] = False


def water(place, pad):
    x, y = POOL
    place.low[y + pad, x + pad] = LEVEL + 0.25
    place.bank = place.bank.copy()
    place.bank[(y + pad) * 4 : (y + pad + 1) * 4, (x + pad) * 4 : (x + pad + 1) * 4] = 1.0


def clean(right, left):
    """Grass over all of the floor, without the things on it."""
    g, b = (left[v * 24 : v * 24 + 24, u * 24 : u * 24 + 24].copy() for u, v in (GRASS, BRICK))
    for room in FLOOR:
        for x, y in squares(room):
            if room == 2 and (x, y) != (43, 25) or y > 21 and room == 3:
                right[y * 24 : y * 24 + 24, x * 24 : x * 24 + 24] = b if room == 2 and y > 24 else g


def rim(kit, line, seed, rock=ROCK):
    """Rock along a line: a rough face, a jagged top, and its back running down into the dark."""
    P = np.array(line, float)
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
    n = max(2, int(along[-1] / 0.24))
    s = np.linspace(0, along[-1], n + 1)
    x, z, h, wide = (np.interp(s, along, P[:, k]) for k in range(4))
    dx, dz = np.gradient(np.convolve(np.pad(x, 2, "edge"), np.ones(5) / 5, "valid")), np.gradient(np.convolve(np.pad(z, 2, "edge"), np.ones(5) / 5, "valid"))
    long = np.hypot(dx, dz) + 1e-9
    ox, oz = -dz / long, dx / long                        # away from the cave
    r = np.random.default_rng(seed)
    rows = [(0.0, 0.0, .02), (.34, .06, .05), (.68, .10, .06), (1.0, .16, .07), (.96, .42, .05)]                  # part of the height, how far back, roughness
    m = int(np.ceil(wide.max() / .35))                    # and behind the top as far as it goes on
    rows += [(.96 - .16 * j / m, .42 + .58 * j / m, .05) for j in range(1, m + 1)]
    G = []
    for k, (up, back, rough) in enumerate(rows):
        a = back * (np.minimum(wide, .7) + np.maximum(wide - .7, 0) * (back - .42) / .58 if k > 3 else 1) + r.uniform(0, rough * 1.6, n + 1)
        y = h * up * (1 + (r.uniform(-.14, .14, n + 1) if k > 2 else r.uniform(-.04, .04, n + 1) if k else 0))
        G.append(np.stack([x + ox * a, y - (.02 if not k else 0), z + oz * a], 1))
    u0, v0, u1, v1 = rock
    for k in range(len(G) - 1):
        for i in range(n):
            a, b, c, d = G[k + 1][i], G[k][i], G[k][i + 1], G[k + 1][i + 1]
            u, v = u0 + (i * .24) % (u1 - u0 - .24), v0 + ((40 - k) * .22 + (i % 3) * .05) % (v1 - v0 - .24)
            way = np.array([-ox[i], 0, -oz[i]]) if k < 3 else np.array([0, 1.0, 0])
            t = [(u, v), (u, v + .24), (u + .24, v + .24), (u + .24, v)]
            for p, q in (((a, b, c), (0, 1, 2)), ((a, c, d), (0, 2, 3))):              # two flat halves
                if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), way) < 0:
                    p, q = p[::-1], q[::-1]
                kit.face([p[0], p[1], p[2], p[2]], [t[j] for j in (*q, q[2])])
                if k < 3:                                 # low rock is seen from behind as well
                    p, q = p[::-1], q[::-1]
                    kit.face([p[0], p[1], p[2], p[2]], [t[j] for j in (*q, q[2])])


def stone(kit, x, z, r, h, art, seed, y=0.0):
    """One boulder, or a spike when it is thin."""
    R = np.random.default_rng(seed)
    n, u0 = 6, art
    a = np.arange(n) / n * 2 * np.pi + R.uniform(0, 1)
    rings = [(1.0, 0.0), (.8, .6), (.0, 1.0)] if h > 2 * r else [(1.0, 0.0), (.92, .55), (.5, 1.0), (0, 1.02)]
    ring = [np.stack([x + np.cos(a) * r * k * R.uniform(.85, 1.1, n), np.full(n, y + h * t), z + np.sin(a) * r * k * R.uniform(.85, 1.1, n)], 1) for k, t in rings]
    for lo, hi in zip(ring, ring[1:]):
        for i in range(n):
            j = (i + 1) % n
            p = [hi[j], lo[j], lo[i], hi[i]]
            t = [(u0[0], u0[1]), (u0[0], u0[1] + .16), (u0[0] + .16, u0[1] + .16), (u0[0] + .16, u0[1])] if len(u0) == 2 else [u0[:2]] * 4
            kit.face(p, t)


def build(place):
    kit = Kit(place)
    for k, line in enumerate(EDGES[place.room]):
        rim(kit, line, 7 + k + 10 * place.room)
    if place.room == 2:
        x, y = POOL
        e = .04
        for c, t in ((((x, BED, y), (x, BED, y + 1), (x + 1, BED, y + 1), (x + 1, BED, y)), 0), (((x, 0, y), (x, BED, y), (x + 1, BED, y), (x + 1, 0, y)), 1),
                     (((x, 0, y + 1), (x, BED, y + 1), (x, BED, y), (x, 0, y)), 1), (((x + 1, 0, y), (x + 1, BED, y), (x + 1, BED, y + 1), (x + 1, 0, y + 1)), 1),
                     (((x + 1, 0, y + 1), (x + 1, BED, y + 1), (x, BED, y + 1), (x, 0, y + 1)), 1)):
            m = len(kit.out)
            kit.face(c, [(44.6, 17.9), (44.6, 18.5), (45.5, 18.5), (45.5, 17.9)])
        r = np.random.default_rng(3)
        for side in range(4):                             # stones round the water
            for i in range(4):
                a = (i + .5 + r.uniform(-.15, .15)) / 4
                X, Z = ((x + a, y - .03), (x + 1.03, y + a), (x + a, y + 1.03), (x - .0, y + a))[side]
                stone(kit, X, Z, r.uniform(.11, .16), r.uniform(.08, .15), (44.6 + r.uniform(0, 1), 18.0 + r.uniform(0, .6)), 40 + side * 4 + i, -.03)
        for k, (X, Z) in enumerate(SPIKES + [(X + 4, Z) for X, Z in SPIKES]):
            stone(kit, X, Z, .055, .2 + .1 * (k % 3) / 2, (*PALE, 0), 80 + k)
    return kit.out
