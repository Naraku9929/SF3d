"""The six small rooms on the lowest ice platform (map 42): walls all round, a doorway in front, and the machine on the floor inside.

The game draws each from above and from the front: the blue top of its wall, inside it the black of the wall behind and the floor, and below
it the black front with the doorway. So the top is drawn as far up as the wall is high, and stands that much further south."""
import numpy as np
from changer import Kit

NUMBER, VOID = 42, 0x294
ROOMS = ((5, 43), (15, 43), (19, 44), (27, 44), (31, 43), (41, 43))        # the square at the left end of the top's back edge
FALL, HIGH, DOOR, DEEP = 19 / 12, 2.25, 1.8, -1.3         # how far the top is drawn from its place; its height, that of the doorway; how far the walls go down
N = 24                                                    # how fine it is cut out
WIDE, FAR = 119, 127                                      # the top, in dots
ROUND = (9, 9, 5, 5, 4, 4, 3, 3, 1, 1)                    # its corners: dots left out in each row
INSIDE = ((23, 32, 96), (31, 24, 104), (39, 16, 112), (47, 8, 120))         # the opening gets narrower in steps: from this dot, back edge, front edge
BLUE = 3 / N                                              # a line in the drawing that is blue and ends in black, below the corner
PLAIN = (18, 53)                                          # a square of floor
FLOORS = (0x31E, 0x352)                                   # the blocks these rooms are drawn with


def spots(town):
    """Which squares hold nothing but a drawing of the walls."""
    m = np.zeros(town.a.shape, bool)
    n = town.a & 0x3FF
    m[43:52] = ((n >= FLOORS[0]) & (n < FLOORS[1]) & ((town.a & 0x8000) != 0))[43:52]
    return m


def mark(number, town, *masks):
    if number == NUMBER:
        for m in masks:
            m |= spots(town)


def grass(number, town, pick):
    if number == NUMBER:
        pick[spots(town)] = VOID


def _shape():
    """One room's top, and its opening, in dots."""
    top = np.ones((FAR, WIDE), bool)
    for j, k in enumerate(ROUND):
        for row in (j, FAR - 1 - j):
            top[row, :k] = top[row, WIDE - k :] = False
    hole = np.zeros_like(top)
    for a, b, c in INSIDE:
        hole[b:c, a : WIDE - a] = True
    return top & ~hole, hole


def _runs(line):
    d = np.diff(np.pad(line.astype(int), 1))
    return zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist())


def _squares(a, b):
    """The stretch from a to b, cut at the edges of squares."""
    c = [a, *(v for v in range(int(np.floor(a)) + 1, int(np.ceil(b))) if a + 1e-6 < v < b - 1e-6), b]
    return list(zip(c, c[1:]))


def build(place, pad, town):
    if place.number != NUMBER or place.room:
        return []
    here = [q for q in ROOMS if FLOORS[0] <= int(town.a[q[1] + 1, q[0] + 1] & 0x3FF) < FLOORS[1] and place.own[q[1] + 2 + pad, q[0] + 2 + pad]]
    if not here:
        return []
    kit = Kit(place)
    x, y = here[0]
    base = place.hills.stand(x + 2, y + 7) if place.hills else 0.0            # the platform lies far below the others
    X0, Y0 = min(x for x, y in here) - 1, min(y for x, y in here) - 1
    shape = ((max(y for x, y in here) - Y0 + 7) * N, (max(x for x, y in here) - X0 + 6) * N)
    wall, door = np.zeros(shape, bool), np.zeros(shape, bool)
    top, hole = _shape()
    for x, y in here:
        j, i = (y - Y0) * N + 1, (x - X0) * N
        wall[j : j + FAR, i : i + WIDE] |= top
    for x, y in here:
        j, i = (y - Y0) * N + 1, (x - X0) * N
        wall[j : j + FAR, i : i + WIDE] &= ~hole
        a = INSIDE[-1]
        door[j + a[2] : j + FAR, i + a[0] : i + WIDE - a[0]] = True
    at = lambda i, j: (X0 + i / N, Y0 + j / N + FALL)
    # the top, in the largest pieces that go together
    left = wall.copy()
    for j, i in np.argwhere(wall):
        if not left[j, i]:
            continue
        e = i
        while e < shape[1] and left[j, e]:
            e += 1
        d = j + 1
        while d < shape[0] and left[d, i:e].all():
            d += 1
        left[j:d, i:e] = False
        (l, t), (r, b) = at(i, j), at(e, d)
        kit.face([(l, base + HIGH, t), (l, base + HIGH, b), (r, base + HIGH, b), (r, base + HIGH, t)], [(l, t - FALL), (l, b - FALL), (r, b - FALL), (r, t - FALL)])
    # the sides: below the doorway's top there is a gap
    x, y = here[0]
    u, v0, v1 = x + BLUE + .5 / N, y + 5.45, y + 8 - .06
    for solid, low, high in ((wall & ~door, base + DEEP, base + HIGH), (door, base + DOOR, base + HIGH)):
        M = np.pad(solid, 1)
        pic = [(u, v0), (u, v1), (u, v1), (u, v0)] if solid is not door else (u, v0)
        for way in (0, 1):
            g = M if way == 0 else M.T
            for side in (-1, 1):
                edge = g & ~np.roll(g, -side, 0)
                for j in np.nonzero(edge.any(1))[0]:
                    line = j - 1 + (side > 0)
                    for a, b in _runs(edge[j]):
                        a, b = a - 1, b - 1
                        p, q = (at(a, line), at(b, line)) if way == 0 else (at(line, a), at(line, b))
                        if (side < 0) == (way == 0):      # so that it faces outwards
                            p, q = q, p
                        kit.face([(p[0], high, p[1]), (p[0], low, p[1]), (q[0], low, q[1]), (q[0], high, q[1])], pic)
    for x, y in here:
        l, r = x + INSIDE[-1][0] / N, x + (WIDE - INSIDE[-1][0]) / N
        t, b = y + (1 + INSIDE[-1][2]) / N + FALL, y + (1 + FAR) / N + FALL
        kit.face([(l, base + DOOR, b), (l, base + DOOR, t), (r, base + DOOR, t), (r, base + DOOR, b)], (u, v0))
        base_ = base + .03                                # over the black below
        # the floor: as drawn, and plain where the front wall hides it
        cuts = [q[0] for q in INSIDE] + [WIDE - q[0] for q in INSIDE[::-1]]
        for k, (a, c) in enumerate(zip(cuts, cuts[1:])):
            _, back, front = INSIDE[min(k, len(cuts) - 2 - k)]
            z0, z1, z2 = y + (1 + back) / N + FALL, y + (front - 6) / N, y + (1 + front) / N + FALL
            if k == 3:
                z2 = y + 7
            l, r = x + a / N, x + c / N
            kit.face([(l, base_, z0), (l, base_, z1), (r, base_, z1), (r, base_, z0)], [(l, z0), (l, z1), (r, z1), (r, z0)])
            for u0, u1 in _squares(l, r):
                for v0_, v1_ in _squares(z1, z2):
                    X, Z = np.floor(u0 + 1e-6), np.floor(v0_ + 1e-6)
                    s = lambda a, b: (PLAIN[0] + min(max(a - X, .01), .99), PLAIN[1] + min(max(b - Z, .01), .99))
                    kit.face([(u0, base_, v0_), (u0, base_, v1_), (u1, base_, v1_), (u1, base_, v0_)], [s(u0, v0_), s(u0, v1_), s(u1, v1_), s(u1, v0_)])
    return [np.asarray(v, np.float32) * np.float32([1, 1, 1, .8, .8, .8, 1, 1]) for v in kit.out]         # shorter normals: not under water
