"""The stone desk with books in the untidy room of the school of Manarina (map 13). The game draws its back half and a pile of books
across the wall; here the wall is plain, and the desk stands before it. And the two flowers with faces, in pots, in the corner of the
same floor. Heights and depths are made up."""
import numpy as np

from changer import Kit

ROOM, SPOT, AWAY = 4, (36, 42), 2000                      # which room (storeys.py), the square of the desk; see laboratory.py
PLANTS = (36, 52)                                         # the square of the two flowers
OLD = {(36, 41): 0x354, (36, 42): 0x35E, PLANTS: 0x39F}
PIECES = {(13, x + AWAY, y): n for (x, y), n in OLD.items()}
PLAIN = {(36, 41): (0x354, 0x01A), (36, 42): (0x35E, 0x02A), PLANTS: (0x39F, 0x02A)}
HIGH, FRONT = 0.55, 42.8


def mark(m):
    for x, y in (SPOT, PLANTS):
        m[y, x] = True


def build(place, pad):
    if place.room != ROOM:
        return []
    kit = Kit(place, lambda x, y: place.kept_at(place.kept[x + AWAY, y]))

    def spot(x, y):
        X, Y = int(x), int(y)
        a, b = kit.at(X, Y)
        return a + x - X, b + y - Y
    x, back = SPOT[0], float(place.Z1[41 + pad, SPOT[0] + pad]) or 41.92
    l, r, grey, side = x + .02, x + .98, spot(x + .6, 41.8), spot(x + .5, 42.5)
    front = (x + .03, 42.35, x + .97, 42.67)
    # the desk, a slab on a block
    kit.box(l + .03, r - .03, 0, HIGH - .06, back, FRONT - .03, side, front, side)
    kit.box(l, r, HIGH - .06, HIGH, back, FRONT, grey, grey, grey)
    # a book and a sheet of paper lying on it
    white, blue, dark = spot(x + .9, 42.05), spot(x + .4, 42.08), spot(x + .62, 42.2)
    z = FRONT - .42
    kit.box(x + .35, x + .60, HIGH, HIGH + .05, z, z + .29, (x + .36, 42.02, x + .60, 42.30), blue, dark)
    kit.panel(((x + .69, HIGH + .006, z), (x + .69, HIGH + .006, z + .27), (x + .95, HIGH + .006, z + .27), (x + .95, HIGH + .006, z)), (x + .70, 42.02, x + .95, 42.30))
    # the pile of books at the back: green, red, and a blue one on top
    red, green, cover = spot(x + .1, 41.72), spot(x + .11, 41.9), (x + .04, 41.37, x + .29, 41.63)
    z = back + .06
    kit.box(x + .06, x + .33, HIGH, HIGH + .08, z, z + .31, green, green, green)
    kit.box(x + .04, x + .30, HIGH + .08, HIGH + .16, z, z + .29, red, red, red)
    kit.box(x + .05, x + .31, HIGH + .16, HIGH + .24, z, z + .29, cover, spot(x + .07, 41.42), spot(x + .28, 41.5))
    for middle in (4, 12):
        flower(kit, spot, middle)
    return kit.out


def flower(kit, spot, middle):
    """One flower: a pot in a dish, a bent stem with two leaves, and the head. Places are in pixels of its drawing, which is 8 wide."""
    X, Y = PLANTS
    one = 1.15 / 24
    px = lambda row, col: spot(X + (col + .5) / 24, Y + (row + .5) / 24)
    red, face, black, bright, green, clay, grey, light = px(1, 2), px(3, 3), px(0, 0), px(9, 1), px(8, 5), px(18, 4), px(21, 2), px(21, 4)
    at = lambda col, row, deep=0.0: (X + middle / 24 + (col - 4) * one, (23 - row) * one, Y + .55 + deep * one)
    a = np.linspace(0, 2 * np.pi, 13)

    def turned(rings, colours):
        """Rings of row and radius, from the bottom up."""
        for (r0, w0), (r1, w1), t in zip(rings, rings[1:], colours):
            for p, q in zip(a, a[1:]):
                kit.face((at(4 + w1 * np.sin(p), r1, w1 * np.cos(p)), at(4 + w0 * np.sin(p), r0, w0 * np.cos(p)),
                          at(4 + w0 * np.sin(q), r0, w0 * np.cos(q)), at(4 + w1 * np.sin(q), r1, w1 * np.cos(q))), t)
    turned([(23, 2.2), (22, 3.4), (22, 2.2), (17, 3.1), (16, 3.1), (16, 2.6), (16.6, 2.5), (16.6, 0)], (grey, light, clay, clay, clay, clay, black))
    kit.tube([at(4, 17), at(4.3, 15), at(5.4, 13), at(6.0, 11), at(5.6, 9), at(4.6, 7.4), at(4, 5, -.8)], .55 * one, 6, lambda up: bright if up > .3 else green)
    for tip, wide, root in (((.6, 8.6, 1.2), (3, 10.8, 1.9), (5.9, 11.4, 0)), ((8.4, 10.2, -.8), (7.4, 12.2, .6), (5.5, 12.8, 0))):
        up = (wide[0], wide[1] - 1.5, wide[2] - 1.6)
        for p, t in (((tip, wide, root, root), bright), ((tip, root, up, up), green)):
            kit.both([at(*q) for q in p], t, green)
    ring = lambda r, k, deep: at(4 + r * np.sin(k), 4 - r * np.cos(k), deep)
    for k in np.arange(8) * np.pi / 4:                    # the petals, then the round face with its two eyes
        kit.both((ring(1.8, k - .3, .1), ring(1.8, k + .3, .1), ring(3.9, k + .22, .6), ring(3.9, k - .22, .6)), red, red)
    for p, q in zip(a, a[1:]):
        kit.face((at(4, 4, 1.1), ring(2.3, q, .7), ring(2.3, p, .7), ring(2.3, p, .7)), face)
        kit.face((ring(2.3, p, .7), ring(2.3, q, .7), ring(2.0, q, -.5), ring(2.0, p, -.5)), face)
        kit.face((at(4, 4, -.6), ring(2.0, p, -.5), ring(2.0, q, -.5), ring(2.0, q, -.5)), green)
    for col in (3.1, 4.9):
        kit.both((at(col - .35, 3.2, 1.12), at(col - .35, 4.3, 1.12), at(col + .35, 4.3, 1.12), at(col + .35, 3.2, 1.12)), black, black)
