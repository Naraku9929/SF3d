"""The machine in the school of Manarina (map 13) that turns Max into a chicken: a platform with a booth on it, steps up to the booth,
bundles of cable on both sides, and pipes that run into the wall on the left and into a computer on the right.
Where everything stands is taken from the drawing; the heights are made up. All places are in squares of the map."""
import numpy as np

SQ = 24
PLACE = (13, 5)                                           # map and room (storeys.py)
AREA = [(48, 50, 51, 53), (51, 51, 53, 53), (52, 53, 53, 54)]                          # where it is drawn on the floor
WALL = (49, 49), 0x38B, 0x01A                             # the booth is drawn across this square of wall: plain stone goes there
SHELL = (902, 0)                                          # the name under which that drawing is kept (LENT in townview.py)
DECK, BOOTH, TOP = 0.18, 0.55, 2.05                       # heights: the platform, the floor of the booth, and its top
MIDDLE, WIDE, DEEP = (49.5, 50.58), 0.62, 0.5
SEATS = {(49, 50): BOOTH, (49, 51): 0.37, (48, 52): DECK, (49, 52): DECK, (50, 52): DECK}                 # how high one stands


def mark(m):
    for x0, y0, x1, y1 in AREA:
        m[y0:y1, x0:x1] = True


def clean(left):
    """No edges of the booth on the wall beside it."""
    at = lambda x: left[49 * SQ : 50 * SQ, x * SQ : x * SQ + SQ]
    at(48)[:, 18:], at(50)[:, :6] = at(49)[:, 18:].copy(), at(49)[:, :6].copy()


def pic(l, t, r, d):
    e = 0.01
    return (l + e, t + e), (l + e, d - e), (r - e, d - e), (r - e, t + e)


class Kit:
    """Boxes and pipes, each side with its own piece of the drawing. `at` turns a place on the map into the place of its drawing."""

    def __init__(self, place, at=lambda x, y: (x, y)):
        self.place, self.at, self.out = place, at, []

    def face(self, p, t):
        t = np.array([[t] * 4 if len(t) == 2 else t], np.float32)
        self.out.append(self.place._facing(np.array([p], np.float32), self.place.uv(t[..., 0], t[..., 1])))

    def both(self, p, t, inner):
        self.face(p, t)
        self.face(p[::-1], inner)

    def panel(self, p, art):
        """A flat piece with the drawing of art = left, top, right, bottom; one part for each square, as each is kept in its own spot."""
        l, t, r, d = art
        a, b, c, e = np.array(p, float)                   # top left, bottom left, bottom right, top right
        cut = lambda u, v: [u, *range(int(np.floor(u)) + 1, int(np.ceil(v))), v]
        for x0, x1 in zip(cut(l, r), cut(l, r)[1:]):
            for y0, y1 in zip(cut(t, d), cut(t, d)[1:]):
                spot = lambda x, y: (lambda m, n: (a * (1 - m) + e * m) * (1 - n) + (b * (1 - m) + c * m) * n)((x - l) / (r - l), (y - t) / (d - t))
                X, Y = int(np.floor((x0 + x1) / 2)), int(np.floor((y0 + y1) / 2))
                dx, dy = np.subtract(self.at(X, Y), (X, Y))
                self.face([spot(x0, y0), spot(x0, y1), spot(x1, y1), spot(x1, y0)], pic(x0 + dx, y0 + dy, x1 + dx, y1 + dy))

    def box(self, x0, x1, y0, y1, z0, z1, top, front, side):
        """top and front: one spot of the drawing, or left, top, right, bottom."""
        for p, art in ((((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)), top), (((x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)), front)):
            self.panel(p, art) if len(art) == 4 else self.face(p, art)
        self.face(((x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (x0, y1, z0)), side)
        self.face(((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), side)
        self.face(((x1, y1, z1), (x1, y0, z1), (x1, y0, z0), (x1, y1, z0)), side)

    def tube(self, points, r, n=8, art=None):
        """A bent pipe; art says which spot to use for a side that looks up (1), sideways (0) or down (-1)."""
        q = np.array(points, float)
        d = np.gradient(q, axis=0) if len(q) > 2 else np.repeat(q[1:] - q[:1], 2, 0)
        for i in range(1, len(q) - 1):                    # at a bend: half way between the two directions
            a, b = q[i] - q[i - 1], q[i + 1] - q[i]
            d[i] = a / np.linalg.norm(a) + b / np.linalg.norm(b)
        rings = []
        u = None
        for c, w in zip(q, d):
            w = w / np.linalg.norm(w)
            u = np.cross(w, (0, 1, 0) if abs(w[1]) < 0.9 else (1, 0, 0)) if u is None else u - w * (u @ w)
            u = u / np.linalg.norm(u)
            v = np.cross(u, w)
            rings.append([(c + r * (np.cos(k) * u + np.sin(k) * v), np.cos(k) * u + np.sin(k) * v) for k in np.arange(n) * 2 * np.pi / n])
        for i, (a, b) in enumerate(zip(rings, rings[1:])):
            for j in range(n):
                k = (j + 1) % n
                up = (a[j][1] + a[k][1])[1] / 2
                y = 51.42 + 0.115 * (1 - up) / 2          # a slice of the straight pipe in the drawing
                x = 51.15 + (i % 3) * .25
                p = [a[j][0], b[j][0], b[k][0], a[k][0]]
                if np.dot(np.cross(p[1] - p[0], p[3] - p[0]), a[j][1] + a[k][1]) < 0:
                    p = p[::-1]
                self.face(p, art(up) if art else ((x, y), (x, y + .01), (x + .2, y + .01), (x + .2, y)))


def build(place):
    kit = Kit(place)
    face, both, box, tube = kit.face, kit.both, kit.box, kit.tube
    pic = lambda *v: v
    GREY, SLATE, BLACK = (50.6, 50.7), (52.8, 52.3), (49.5, 51.94)
    # the platform
    box(48.04, 50.97, 0, DECK, 50.02, 52.92, pic(48.04, 50.02, 50.97, 52.87), SLATE, SLATE)
    # the booth: its floor, and a niche of blue tiles round the back of it
    cx, cz = MIDDLE
    a = np.linspace(0, 2 * np.pi, 33)
    at = lambda k, r, h: (cx + WIDE * r * np.sin(a[k]), h, cz + DEEP * r * np.cos(a[k]))
    red = lambda k, r: (49.5 + .5 * r * np.sin(a[k]), 50.5 + .45 * r * np.cos(a[k]))
    brown = 51.3, 51.53
    for k in range(32):
        face((at(k, 0, BOOTH), at(k, .86, BOOTH), at(k + 1, .86, BOOTH), at(k + 1, 0, BOOTH)), (red(k, 0), red(k, 1), red(k + 1, 1), red(k + 1, 0)))
        face((at(k, .86, BOOTH), at(k, 1, BOOTH), at(k + 1, 1, BOOTH), at(k + 1, .86, BOOTH)), brown)
        face((at(k, 1, BOOTH), at(k, 1, DECK), at(k + 1, 1, DECK), at(k + 1, 1, BOOTH)), brown)
    sx, sy = place.kept_at(place.kept[SHELL])
    rings = [(1, BOOTH), (1, .95), (1, 1.35)] + [(np.cos(t), 1.35 + (TOP - 1.35) * np.sin(t)) for t in np.linspace(0, np.pi / 2, 7)[1:]]
    n = 20
    edge = [[], []]
    spots = []
    for r, h in rings:
        w = np.linspace(np.radians(78), np.radians(282), n + 1)
        spots.append([(cx + WIDE * r * np.sin(t), h, cz + DEEP * r * np.cos(t)) for t in w])
        edge[0].append(spots[-1][0]); edge[1].append(spots[-1][-1])
    white = sx + .06, sy + .31
    tile = lambda k, m: (sx + (.38, .62)[k % 2], sy + (.36, .54)[m % 2])                 # the blue tiles between the lines of the drawing
    for m, (A, B) in enumerate(zip(spots, spots[1:])):
        for k in range(n):
            stripe = k in (3, 4, n - 4, n - 5) and m < 7
            t = (tile(k, m + 1), tile(k, m), tile(k + 1, m), tile(k + 1, m + 1))
            both((B[k], A[k], A[k + 1], B[k + 1]), white if stripe else t, white if stripe else t[::-1])
    tube(edge[0] + edge[1][-2::-1], .05)
    a2 = np.linspace(0, 2 * np.pi, 13)                    # the lamp on top
    for (r0, h0), (r1, h1) in zip(((0, .16), (.12, .13), (.2, .05)), ((.12, .13), (.2, .05), (.22, -.06))):
        for k in range(12):
            q = [(cx + r * np.sin(t), TOP + h, cz - .12 + r * .8 * np.cos(t)) for r, h, t in ((r0, h0, a2[k]), (r1, h1, a2[k]), (r1, h1, a2[k + 1]), (r0, h0, a2[k + 1]))]
            face(q, (sx + .5, sy + (.08 if h0 > .14 else .13 if h0 > .1 else .2)))
    # the steps
    for k in range(3):
        z0, z1 = 51.0 + k * .31, 51.0 + (k + 1) * .31
        h = DECK + (BOOTH - DECK) * (3 - k) / 4
        box(49.02, 49.98, DECK, h, z0, z1, pic(49.02, 51.02 + k * .33, 49.98, 51.2 + k * .33), BLACK, BLACK)
    # cables from the booth down to the platform, and the pipes
    low, on = .07, DECK + .07
    for s in (-1, 1):
        X = lambda d: cx + s * d
        for dx, h, z, r in ((.0, .95, 50.62, .06), (.07, .82, 50.74, .07), (.02, .7, 50.86, .06), (.1, .62, 50.7, .055), (.05, .56, 50.96, .065)):
            bow = [(X(.56), h, z), (X(.72 + dx), h - .05, z + .08), (X(.86 + dx), h - .22, z + .28), (X(.82 + dx), max(h - .45, on), z + .55), (X(.70 + dx / 2), on, z + .82)]
            t, k = np.linspace(0, 4, 13), np.arange(5)
            tube([tuple(np.interp(v, k, np.array(bow)[:, c]) for c in range(3)) for v in t], r, 7)
            tube([(X(.70 + dx / 2), on + .005, z + .80), (X(.60), on, z + .92)], r, 7)
        one = [(X(.86), .5, 51.0), (X(1.0), .36, 51.25), (X(1.1), on, 51.45)]
        two = [(X(.78), .45, 51.3), (X(.82), .3, 51.6), (X(.9), on, 51.82), (X(1.36), on, 51.82), (X(1.36), on, 52.46)]
        if s < 0:                                         # into the wall
            tube(one + [(47.98, on, 51.45)], .07)
            tube(two + [(47.98, on, 52.46)], .07)
        else:                                             # down to the floor and into the computer
            tube(one + [(51.05, on, 51.45), (51.05, low, 51.45), (52.1, low, 51.45)], .07)
            tube(two + [(51.05, on, 52.46), (51.05, low, 52.46), (52.1, low, 52.46)], .07)
    # the computer, and its own two pipes into the other wall
    box(52.36, 52.99, 0, 1.05, 50.72, 52.6, pic(52.38, 50.72, 53, 51.99), pic(52.38, 52.05, 53, 52.65), SLATE)
    box(52.04, 52.36, 0, .8, 51.06, 52.6, pic(52.05, 51.06, 52.34, 52.33), SLATE, SLATE)
    for x, z in ((52.18, 53.78), (52.55, 53.47)):
        box(x - .12, x + .12, .12, .4, 52.6, 52.63, GREY, GREY, GREY)
        tube([(x, .26, 52.58), (x, .26, 52.74), (x, low, 52.84), (x, low, z), (53.02, low, z)], .07)
    return kit.out
