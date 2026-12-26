"""Inside the circus tent of Rindo (map 15): the raised stage with its skirt and steps, and the rope fence round it.
What stands where, and every picture, is from the drawing; the stage's height is made up. Places are in squares of the map."""
import numpy as np

from changer import Kit

HALL, HIGH = 15, 0.7
ROWS = {7: (12, 20), 8: (9, 23), 9: (9, 23), 10: (9, 23), 11: (8, 24), 12: (8, 24), 13: (8, 24), 14: (11, 21), 15: (11, 21), 16: (11, 21), 17: (11, 21)}
STAGE = {(x, y) for y, (a, b) in ROWS.items() for x in range(a, b)}
STAIRS = [(9, 10, 14), (22, 23, 14), (12, 14, 18), (18, 20, 18)]                        # left, right, top; two squares long, six steps
SKIRT = [(8, 14), (10, 14), (21, 14), (23, 14), (11, 18), *((x, 18) for x in range(14, 18)), (20, 18)]
FLIGHTS = [(x, y + k) for a, b, y in STAIRS for x in range(a, b) for k in (0, 1)]
FLOOR = {(9, 9): (9, 8), (9, 10): (9, 8), (8, 11): (11, 15), (23, 11): (20, 15), (23, 12): (20, 15), **{(x, 7): (12, 8) for x in (15, 16, 18, 19)}}      # under things: like which square
SAND = (6, 9)
RUG = (20, 24, 3 + 16 / 24, 6 + 10 / 24)                  # left, right, top, bottom: the wall hides its lower part in the drawing
POLES = [(x, y + k) for x, y in ((7, 6), (24, 6), (7, 12), (24, 12)) for k in range(3)]
# the walls behind the stage, from above: left, top, right, bottom of each part. In the drawing they are TALL squares high over the stage
WALLS, TALL = [[(11.03, 6.44, 14.97, 7.0), (8.03, 7.44, 11.97, 8.0), (11.03, 7.0, 11.97, 7.44)], [(17.03, 6.44, 20.97, 7.0), (20.03, 7.44, 23.97, 8.0), (20.03, 7.0, 20.97, 7.44)]], 1.4
# the posts, by the middle of their foot in the drawing
FENCE = [[(2.17, 12.97), (3.83, 12.97), (3.17, 13.97), (3.83, 14.97), (3.17, 15.97), (4.17, 16.97), (4.83, 17.97), (4.17, 18.97), (4.83, 19.97), (5.83, 20.97), (7.17, 21.97),
          (7.83, 22.97), (9.83, 22.97), (11.83, 22.97), (13.83, 22.97), (14.83, 23.97), (14.17, 24.97)],
         [(29.83, 12.97), (28.17, 12.97), (28.83, 13.97), (28.17, 14.97), (28.83, 15.97), (27.83, 16.97), (27.17, 17.97), (27.83, 18.97), (27.17, 19.97), (26.17, 20.97),
          (24.83, 21.97), (24.17, 22.97), (22.17, 22.97), (20.17, 22.97), (18.17, 22.97)]]


def roped():
    """The squares the fence is drawn on."""
    out = set()
    for row in FENCE:
        out |= {(int(x), int(y)) for x, y in row}
        for (a, b), (c, d) in zip(row, row[1:]):
            out |= {(int(a + (c - a) * t), int(b - .4 + (d - b) * t)) for t in np.linspace(0, 1, 9)}
    return out


BARE = [*SKIRT, *FLIGHTS, *((x, y) for x in (10, 21) for y in (15, 16, 17, 18)), *POLES, *((x, 7) for x in (8, 9, 10, 11, 20, 21, 22, 23)), (8, 8), (23, 8), *sorted(roped())]


def step(y):
    """How high one stands y squares down a flight of steps."""
    return HIGH * (6 - int(y * 3)) / 7


def slope(x, z):
    """The line over the edges of the steps, 0 away from them: the squares one can move to are lit along it."""
    return max((HIGH * (7 - 3 * (z - y)) / 7 for a, b, y in STAIRS if a <= x < b and y <= z < y + 2), default=0.0)


SEATS = {(x, y + k): step(k + .5) for a, b, y in STAIRS for x in range(a, b) for k in (0, 1)}


def mark(refloor, blocks):
    refloor |= solid(blocks)
    for x, y in [*BARE, *FLOOR]:
        refloor[y, x] = True
    refloor[3:7, RUG[0] : RUG[1]] = True


def levels(lift, pad):
    for x, y in STAGE:
        lift[y + pad, x + pad] = HIGH


def clean(left, right, blocks):
    at = lambda a, x, y: a[y * 24 : y * 24 + 24, x * 24 : x * 24 + 24]
    for y, x in np.argwhere(solid(blocks)):
        at(right, x, y)[:] = at(left, *((12, 8) if (x, y) in STAGE else (22, 4) if (x, y) == (22, 5) else SAND))
    for x, y in BARE:
        at(right, x, y)[:] = at(left, *SAND)
    for spot, like in FLOOR.items():
        at(right, *spot)[:] = at(left, *like)
    a, b, c, d = RUG
    for x in range(a, b):                                 # every row of the rug like the whole one
        for y in range(3, 7):
            at(right, x, y)[:] = at(left, *SAND)
            i, j = max(round((c - y) * 24), 0), min(round((d - y) * 24), 24)
            at(right, x, y)[i:j] = at(left, x, 4)[i:j]


CRATES, CHESTS, BENCH, TABLE, LOCKER = (0x2AC, 0x2C3, 0x2CE), (0, 1), (0x344, 0x345), 0x2AB, 0x2AF


def solid(a):
    return np.isin(a & 0x3FF, CRATES + CHESTS + BENCH + (TABLE, LOCKER))


def build(place, blocks):
    kit = Kit(place)
    # crates, chests and benches: the upper part of each drawing is its top
    for y, x in np.argwhere(solid(blocks)):
        k = blocks[y, x] & 0x3FF
        up = HIGH if (x, y) in STAGE else 0
        if k == LOCKER:                                   # against the canvas; whoever stands on this square stands before it
            kit.box(x + .01, x + .99, 0, 1.25, 2.8, 3.3, (x, 2.545, x + 1, 2.77), (x, 2.80, x + 1, 3.655), (x + .3, 3.1))
            continue
        if k == TABLE:
            kit.box(x + .01, x + .99, .38, .5, y + .12, y + .8, (x, y, x + 1, y + .6), (x, y + .56, x + 1, y + .66), (x + .5, y + 15.5 / 24))
            for c in (x + .17, x + .81):
                for z in (y + .22, y + .7):
                    kit.box(c - .1, c + .1, 0, .38, z - .06, z + .06, (c, y + .9), (c - .1, y + .70, c + .1, y + .97), (c, y + .9))
            continue
        if k in BENCH:
            a, b = (x + .03, x + 1) if k == BENCH[0] else (x, x + .97)
            kit.box(a, b, up + .26, up + .36, y + .1, y + .72, (a, y, b, y + .62), (a, y + .55, b, y + .64), (x + .5, y + .3))
            c = x + .16 if k == BENCH[0] else x + .84
            for z in (y + .2, y + .6):
                kit.box(c - .1, c + .1, up, up + .26, z - .06, z + .06, (c, y + .3), (c - .1, y + .68, c + .1, y + .97), (x + .5, y + .3))
            continue
        cut, tall, back, wood = (.5, .66, .14, (x + .5, y + 19.5 / 24)) if k in CRATES else (.55, .52, .2, (x + .5, y + 11.5 / 24))
        kit.box(x + .02, x + .98, up, up + tall, y + back, y + .94, (x, y, x + 1, y + cut), (x, y + cut, x + 1, y + 1), wood)
        if k in CRATES:                                   # slats on its other sides too
            for p in (((x + .98, up + tall, y + .94), (x + .98, up, y + .94), (x + .98, up, y + back), (x + .98, up + tall, y + back)),
                      ((x + .02, up + tall, y + back), (x + .02, up, y + back), (x + .02, up, y + .94), (x + .02, up + tall, y + .94)),
                      ((x + .98, up + tall, y + back), (x + .98, up, y + back), (x + .02, up, y + back), (x + .02, up + tall, y + back))):
                q = np.array(p)
                n = np.cross(q[1] - q[0], q[3] - q[0])
                kit.panel(q + n / np.linalg.norm(n) * .004, (x, y + cut, x + 1, y + 1))
    # the skirt: all round the stage
    n = 0
    for x, y in sorted(STAGE):
        u = 14 + n % 4
        n += 1
        art = (u, 18.0, u + 1, 18.99)
        for (dx, dy), (a, b) in {(0, 1): ((x, y + 1), (x + 1, y + 1)), (0, -1): ((x + 1, y), (x, y)), (1, 0): ((x + 1, y + 1), (x + 1, y)), (-1, 0): ((x, y), (x, y + 1))}.items():
            if (x + dx, y + dy) not in STAGE:
                kit.panel(((a[0], HIGH, a[1]), (a[0], 0, a[1]), (b[0], 0, b[1]), (b[0], HIGH, b[1])), art)
    # the walls behind it
    top, low = HIGH + TALL, (8.2, 8.05, 8.9, 8.75)
    for parts in WALLS:
        for x0, z0, x1, z1 in parts:
            kit.panel(((x0, top, z0), (x0, top, z1), (x1, top, z1), (x1, top, z0)), (x0, z0 - 1.4, x1, z1 - 1.4))
            for (a, b, c, d), (nx, nz) in {(x0, z1, x1, z1): (0, 1), (x1, z0, x0, z0): (0, -1), (x1, z1, x1, z0): (1, 0), (x0, z0, x0, z1): (-1, 0)}.items():
                cut = np.linspace(0, 1, max(1, round(abs(c - a) + abs(d - b))) + 1)
                for s, t in zip(cut, cut[1:]):
                    (e, f), (g, h) = ((a + (c - a) * v, b + (d - b) * v) for v in (s, t))
                    mx, mz = (e + g) / 2 + nx * .1, (f + h) / 2 + nz * .1
                    if any(l < mx < r and u < mz < w for l, u, r, w in parts):
                        continue                          # the next part begins here
                    art = (e, z1 - 1.4, g, z1) if nz > 0 and z1 in (7.0, 8.0) else (12.1, 5.6, 12.1 + min(abs(g - e) + abs(h - f), .85), 7.0)
                    kit.panel(((e, top, f), (e, HIGH, f), (g, HIGH, h), (g, top, h)), art)
                    kit.panel(((e, HIGH, f), (e, 0, f), (g, 0, h), (g, HIGH, h)), low)
    # the steps
    dark = (12.5, 18.02)
    for a, b, y in STAIRS:
        for k in range(6):
            z = y + k / 3
            kit.box(a, b, 0, step(k / 3 + .01), z, z + 1 / 3, (a, z + .03, b, z + .215), (a, z + .225, b, z + .325), dark)
    # the fence
    ROPE = [(8.5, 22 + 13.5 / 24), (8.5, 22 + 14.5 / 24), (9.68, 22 + 21.5 / 24)]             # its light and dark side, and the shade under a post
    rope = lambda up: ROPE[0 if up > .3 else 1 if up > -.4 else 2]
    a = np.linspace(0, 2 * np.pi, 11)
    for row in FENCE:
        for x, f in row:
            z, t = f - .12, f - .97                       # t: where its drawing begins
            rings = [(0, .84, .04), (.07, .82, .07), (.09, .74, .2), (.075, .70, .24), (.075, 0, .86)]
            for (r0, h0, y0), (r1, h1, y1) in zip(rings, rings[1:]):
                for i, j in zip(a, a[1:]):
                    spot = lambda r, w, v: (x + .07 * np.sin(w), t + v)
                    kit.face([(x + r * np.sin(w), h, z + r * np.cos(w)) for r, h, w in ((r0, h0, i), (r1, h1, i), (r1, h1, j), (r0, h0, j))],
                             (spot(r0, i, y0), spot(r1, i, y1), spot(r1, j, y1), spot(r0, j, y0)))
        for (x0, f0), (x1, f1) in zip(row, row[1:]):
            far = np.hypot(x1 - x0, f1 - f0)
            s = np.linspace(0, 1, 9)
            kit.tube([(x0 + (x1 - x0) * v, .66 - .14 * far * 4 * v * (1 - v), f0 - .12 + (f1 - f0) * v) for v in s], .032, 6, rope)
    return kit.out
