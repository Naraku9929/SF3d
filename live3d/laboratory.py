"""The room with the big pipe in the school of Manarina (map 13): the machine that holds the Domingo egg, and the machines round it and round the pipe.
The game draws them as one picture on the wall. Here the wall is plain and stands behind them, and each machine is built from its own piece
of the drawing. Places are in squares of the map; heights and depths are made up."""
import numpy as np

from changer import Kit

ROOM = [(22, 3, 0x012), (22, 4, 0x01A), (23, 4, 0x01A), (24, 4, 0x01A), (25, 4, 0x01A), (26, 3, 0x00E), (26, 4, 0x01A),                 # square, and what it is without
        *((x, y, 0x02A) for x in range(22, 27) for y in (5, 6, 7) if (x, y) not in ((24, 6), (25, 6), (24, 7), (25, 7), (26, 6), (26, 7)))]
AWAY = 2000                                               # a drawing that was taken away is kept under its place with this added to x
OLD = {(22, 4): 0x2A9, (23, 4): 0x2AA, (24, 4): 0x2AB, (26, 3): 0x2A2, (26, 4): 0x2AC, (22, 5): 0x2B5, (23, 5): 0x2B6, (24, 5): 0x2B7,
       (25, 5): 0x2B8, (26, 5): 0x2B9, (22, 6): 0x2C1, (23, 6): 0x2C2, (22, 7): 0x2C7, (23, 7): 0x2C8}
PIECES = {(13, x + AWAY, y): n for (x, y), n in OLD.items()}
PLAIN = {(x, y): (OLD[x, y], n) for x, y, n in ROOM if (x, y) in OLD}


def clean(right):
    """Floor under the front wall of the room, not the grass outside it."""
    right[9 * 24 : 9 * 24 + 22, 23 * 24 : 24 * 24] = right[9 * 24 : 9 * 24 + 22, 22 * 24 : 23 * 24]


def build(place, pad):
    if place.cover[6 + pad, 24 + pad] or not place.own[6 + pad, 24 + pad]:
        return []
    kit = Kit(place, lambda x, y: place.kept_at(place.kept[x + AWAY, y]))

    def spot(x, y):
        X, Y = int(x), int(y)
        return tuple(np.add(kit.at(X, Y), (x - X, y - Y)))
    px = lambda x, y: spot(24 + (x + .5) / 24, 4 + (y + .5) / 24)                           # a pixel of the egg machine
    grey, dark, olive, shade, brown = spot(22.8, 4.6), spot(26.5, 3.85), spot(22.4, 6.45), px(10, 10), spot(23.5, 6.3)
    dim = spot(23.3, 5.255)
    # round the pipe, and the desks before it
    kit.box(22.0, 22.97, 0, 1.12, 5.0, 6.0, grey, grey, grey)
    kit.box(22.0, 22.97, 0, 1.12, 6.0, 7.0, (22.0, 5.67, 22.96, 6.33), olive, grey)
    kit.panel(((22.0, 1.12, 7.005), (22.0, .48, 7.005), (22.97, .48, 7.005), (22.97, 1.12, 7.005)), (22.0, 6.36, 22.96, 6.99))
    kit.box(22.02, 23.97, 0, .56, 7.03, 7.96, (22.02, 7.03, 23.97, 7.96), brown, brown)
    kit.box(23.03, 23.97, 0, .56, 6.03, 7.03, (23.03, 6.03, 23.97, 6.96), brown, brown)
    # the drawers and screens on both sides of the egg machine, in steps
    strip = lambda x0, x1, y: (x0, y, x1, y + .235)
    for x0, x1, y0, y1, z, art in ((23.0, 23.63, .74, 1.08, 5.34, strip(23.0, 23.63, 5.04)), (23.0, 23.63, .37, .74, 5.6, strip(23.0, 23.63, 5.375)),
                                   (23.0, 23.96, 0, .37, 5.86, strip(23.0, 23.96, 5.71)), (25.04, 25.96, .74, 1.08, 5.34, strip(25.04, 25.96, 5.04)),
                                   (25.35, 25.96, .37, .74, 5.6, strip(25.375, 25.96, 5.375)), (25.04, 25.35, .37, .74, 5.6, (25.04, 5.335, 25.33, 5.66)),
                                   (25.36, 25.96, 0, .37, 5.86, (25.375, 5.67, 25.96, 5.995)), (25.04, 25.36, 0, .37, 5.6, dim)):
        kit.box(x0, x1, y0, y1, 5.0, z, olive, art, dim)
    # the tall one in the corner
    kit.box(26.02, 26.97, 0, 1.5, 5.0, 5.66, (26.04, 3.7, 26.96, 4.28), (26.02, 4.335, 26.97, 5.66), dark)
    # two glass tubes on the wall
    for x1, h in ((24.62, 1.72), (23.96, 1.38)):
        shine = lambda up, y=4.04 if x1 > 24 else 4.375: spot(23.5, y + .115 - .095 * up)
        cap = lambda up: px(12, 9)
        kit.tube([(23.12, h, 5.09), (x1 - .1, h, 5.09)], .1, 10, shine)
        for a, b in ((23.04, 23.12), (x1 - .1, x1 - .02)):
            kit.tube([(a, h, 5.09), (b, h, 5.09)], .125, 10, cap)
    # the egg machine: head, body and two arms, each round, with the drawing on the front
    tall = 1.12 / 24
    high = lambda row: max(0, (44 - row) * tall)

    def part(rows, left, right, deep, z):
        """rows: the pixel rows; left and right: the first and last column of each; deep: how far it stands out."""
        a = np.linspace(-np.pi / 2, np.pi / 2, 13)
        rings = []
        for k, row in enumerate(rows):
            l, r = left[k], right[k]
            c, w = (l + r) / 2, (r - l) / 2
            rings.append(([(24 + (c + w * np.sin(t)) / 24, high(row), z + deep[k] * np.cos(t)) for t in a], [24 + (c + w * np.sin(t) * .97) / 24 for t in a],
                          [(24 + (c + w * np.sin(t)) / 24, high(row), z - deep[k] * np.cos(t)) for t in a], 4 + row / 24))
        for (A, u, B, y0), (C, v, D, y1) in zip(rings, rings[1:]):
            sq = 5 if y0 >= 5 - 1e-6 else 4
            dx, dy = np.subtract(kit.at(24, sq), (24, sq))
            e = .004
            for k in range(12):
                kit.face((A[k], C[k], C[k + 1], A[k + 1]), ((u[k] + dx, y0 + dy + e), (v[k] + dx, y1 + dy - e), (v[k + 1] + dx, y1 + dy - e), (u[k + 1] + dx, y0 + dy + e)))
                kit.face((B[k + 1], D[k + 1], D[k], B[k]), shade)
        for m in (0, -1):
            f, _, b, _ = rings[m]
            for k in range(12):
                kit.face((f[k], f[k + 1], b[k + 1], b[k]) if m == 0 else (b[k], b[k + 1], f[k + 1], f[k]), shade)
    head = [10, 11, 12, 13, 14, 16, 18, 20, 22, 24, 25]
    l = np.array([9, 7, 5, 4, 3.2, 3, 2.6, 2.4, 3, 4.5, 6], float)
    part(head, l, 24 - l, [.12, .22, .28, .32, .34, .36, .37, .36, .33, .26, .2], 5.42)
    body = [24, 26, 28, 30, 33, 36, 39, 42, 44]
    l = np.array([6, 5, 5, 5, 5.5, 6.5, 7, 7, 6.5])
    part(body, l, 24 - l, [.2, .24, .26, .26, .25, .23, .22, .23, .25], 5.42)
    arm = [17, 19, 21, 24, 27, 30, 33, 36, 39, 42, 44]
    l, r = np.array([2, 1.2, 1, 1, 1, 1, 1, 1, 1, 1.5, 2]), np.array([4, 5, 5.5, 5, 4.5, 4.5, 5, 5, 6, 6.5, 6])
    deep = [.05, .1, .13, .14, .13, .12, .12, .12, .13, .12, .08]
    part(arm, l, r, deep, 5.52)
    part(arm, 24 - r, 24 - l, deep, 5.52)
    # the bowl before it, and the red cables to both sides
    steel, white, blue, red = px(8, 42), px(10, 42), px(12, 46), px(2, 45)
    a = np.linspace(0, 2 * np.pi, 17)
    for r0, h0, r1, h1, s in ((0, .1, .1, .12, blue), (.1, .12, .15, .19, steel), (.17, .19, .12, .05, white), (.12, .05, .09, 0, steel)):
        for k in range(16):
            q = [(24.5 + r * np.sin(t), h, 5.84 + r * np.cos(t)) for r, h, t in ((r0, h0, a[k]), (r1, h1, a[k]), (r1, h1, a[k + 1]), (r0, h0, a[k + 1]))]
            kit.face(q, s)
    for s in (-1, 1):
        kit.tube([(24.5 + s * .15, .14, 5.84), (24.5 + s * .24, .16, 5.86), (24.5 + s * .34, .04, 5.92), (24.5 + s * .56, .04, 5.94), (24.5 + s * .9, .04, 5.94)][: 5 if s > 0 else 4],
                 .03, 6, lambda up: red)
    return kit.out
