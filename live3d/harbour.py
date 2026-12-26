"""The ship at the quay of map 29. The game draws only its side, along the top edge of the map. Here that side is bent round a whole
ship that floats beside the quay, and the gangway climbs from the quay to its deck. The outline of the bow and all the pictures are the
game's own, the heights and the far side are made up. All places are in squares of the map."""
import numpy as np

from abbey import Faces, art

NUMBER = 29
LEFT, ROWS = 40, 5                                        # the water beside the quay, where the ship's side is drawn
PLANK, FOOT = 52, 6.0                                     # the gangway: its column, and where it lies on the quay
DECK, SIDE, KEEL = 4.3, 4.85, -.9
STERN, MIDDLE, CURVE = 71.0, -3.6, 6.0                    # the end of the ship, the line from bow to stern, how long the bow is
BOW = ((0, 40.55), (.73, 41.75), (3.93, 45.6))            # row of the picture, and how far left the ship reaches there
WOOD = 49.0                                               # a column of the picture with nothing but planks
MASTS = ((49.0, 5.6), (61.0, 6.4))


def height(z):
    """How high the gangway is there."""
    return DECK * float(np.clip((FOOT - z) / FOOT, 0, 1)) + .06


def seats():
    return {(PLANK, y): height(y + .5) for y in range(int(FOOT))}


def mark(kind, grey):
    kind[:ROWS, LEFT:61] = 1
    grey[:ROWS, LEFT:61] = False


def sea(wet, pad, sq=24):
    wet[: (pad + ROWS) * sq, (pad + LEFT) * sq :] = True


def clean(left, right, sq=24):
    """The quay goes on under the foot of the gangway."""
    y = int(FOOT) - 1
    right[y * sq : (y + 1) * sq, PLANK * sq : (PLANK + 1) * sq] = left[y * sq : (y + 1) * sq, (PLANK - 1) * sq : PLANK * sq]


def build(place):
    k = Faces(place)
    row = lambda h: .04 + 3.86 * (SIDE - h) / (SIDE - KEEL)
    tip = lambda h: float(np.interp(row(h), *zip(*BOW)))
    turn = np.sin(np.linspace(0, np.pi / 2, 9))

    def line(h, inner=0.0):
        """The near side of the ship at one height, from bow to stern, and the place of each point in the picture."""
        x0 = tip(h) + inner * 1.6
        x = x0 + CURVE * (1 - np.cos(np.linspace(0, np.pi / 2, 9)))
        z = MIDDLE * (1 - turn) - inner * turn
        rest = [v for v in (PLANK, PLANK + 1, *np.arange(PLANK + 2, STERN - inner, 1), STERN - inner)]
        return np.append(x, rest), np.append(z, [-inner] * len(rest))

    def piece(h1, h0, way, inner=0.0, gate=False):
        """A band of the ship's side, on both sides of the ship. way: 1 outside, -1 inside"""
        (xa, za), (xb, zb) = line(h1, inner), line(h0, inner)
        for i in range(len(xa) - 1):
            if gate and i == 9:                           # the way in from the gangway
                continue
            u = [xa[i], xb[i], xb[i + 1], xa[i + 1]] if i < 8 else [WOOD + .05, WOOD + .05, WOOD + .95, WOOD + .95]
            t = [(a, row(h)) for a, h in zip(u, (h1, h0, h0, h1))]
            p = [(xa[i], h1, za[i]), (xb[i], h0, zb[i]), (xb[i + 1], h0, zb[i + 1]), (xa[i + 1], h1, za[i + 1])]
            out = (za[i] - za[i + 1], 0, xa[i + 1] - xa[i] + 1e-6)
            k.face(p, t, tuple(v * way for v in out))
            k.face([(x, h, 2 * MIDDLE - z) for x, h, z in p], t, (out[0] * way, 0, -out[2] * way))

    levels = [DECK, 3.4, 2.5, 1.6, .7, -.1, KEEL]
    piece(SIDE, DECK, 1, gate=True)
    for a, b in zip(levels, levels[1:]):
        piece(a, b, 1)
    piece(SIDE, DECK, -1, .2, gate=True)
    plank = lambda f: art(WOOD + .02, 1.02 + f, WOOD + .98, 1.32 + f)
    (xo, zo), (xi, zi) = line(SIDE), line(SIDE, .2)
    for i in range(len(xo) - 1):                          # the top of the side
        if i == 9:
            continue
        p = [(xo[i], SIDE, zo[i]), (xo[i + 1], SIDE, zo[i + 1]), (xi[i + 1], SIDE, zi[i + 1]), (xi[i], SIDE, zi[i])]
        t = art(WOOD + .1, .06, WOOD + .9, .12)
        k.face(p, t, (0, 1, 0))
        k.face([(x, h, 2 * MIDDLE - z) for x, h, z in p], t, (0, 1, 0))
    x, z = line(DECK)
    for i in range(len(x) - 1):                           # the deck, plank by plank
        n = 10
        for j in range(n):
            f, g = j / n, (j + 1) / n
            at = lambda q, f: (x[q], DECK, z[q] + (2 * MIDDLE - 2 * z[q]) * f)
            k.face([at(i, f), at(i, g), at(i + 1, g), at(i + 1, f)], plank(0), (0, 1, 0))
    for h1, h0 in zip([SIDE, *levels], levels):           # the stern
        for j in range(8):
            a, b = 2 * MIDDLE * j / 8, 2 * MIDDLE * (j + 1) / 8
            t = art(WOOD, row(h1), WOOD + .9, row(h0))
            k.face([(STERN, h1, a), (STERN, h0, a), (STERN, h0, b), (STERN, h1, b)], t, (1, 0, 0))
            if h0 == DECK:
                k.face([(STERN - .2, h1, a), (STERN - .2, h0, a), (STERN - .2, h0, b), (STERN - .2, h1, b)], t, (-1, 0, 0))
                k.face([(STERN - .2, h1, a), (STERN, h1, a), (STERN, h1, b), (STERN - .2, h1, b)], art(WOOD + .1, .06, WOOD + .9, .12), (0, 1, 0))
    for x, up in MASTS:
        c = np.linspace(0, 2 * np.pi, 9)
        for a, b in zip(c, c[1:]):
            for h in np.arange(0, up, 1.0):
                e, r0, r1 = min(h + 1, up), .24 - .1 * h / up, .24 - .1 * min(h + 1, up) / up
                P = lambda q, v, r: (x + r * np.sin(q), DECK + v, MIDDLE + r * np.cos(q))
                k.face([P(a, e, r1), P(a, h, r0), P(b, h, r0), P(b, e, r1)], plank(0), (np.sin((a + b) / 2), 0, np.cos((a + b) / 2)))
        k.box(x - .07, x + .07, DECK + up * .78, DECK + up * .78 + .14, MIDDLE - 2.6, MIDDLE + 2.6, plank(0), plank(0), plank(0))
    for y in range(int(FOOT)):                            # the gangway
        a, b = height(y), height(y + 1)
        e = .02
        p = [(PLANK, a, y), (PLANK, b, y + 1), (PLANK + 1, b, y + 1), (PLANK + 1, a, y)]
        k.face(p, art(PLANK + e, y + e, PLANK + 1 - e, y + 1 - e), (0, 1, 0))
        k.face([(u, h - .12, v) for u, h, v in p], plank(0), (0, -1, 0))
        for u, way in ((PLANK, -1), (PLANK + 1, 1)):
            k.face([(u, a, y), (u, a - .12, y), (u, b - .12, y + 1), (u, b, y + 1)], plank(0), (way, 0, 0))
    return k.done()
