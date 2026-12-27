"""The caravan camps (maps 9 and 10): tents of canvas on poles, and wagons on wheels.

The game draws both without a top half: a tent is always open, and a wagon's roof is a plain sheet. Here a tent has a canvas roof, which
is off while Max is in it, just as the game lifts the roofs of houses; a wagon stands on axles, with its floor as high as the steps to its
door lead, and has a curved roof. Where they stand and what covers them is taken from the drawing; the heights are made up.
All places are in squares of the map."""
import numpy as np

import lids
from changer import Kit, pic

FLOOR = .8                                                # how high the floor of a wagon lies
WALL, PEAK, EAVE = 1.62, 2.75, .22                        # of a tent: its walls, its ridge, and how far the roof reaches out
# map: each tent: left, top, right, bottom of its drawing; its doorways; a column of plain canvas in its back
TENTS = {9: [(37, 6, 41, 11, (38,), 38), (16, 26, 28, 34, (19, 24), 20), (31, 26, 38, 33, (34,), 33)],
         10: [(8, 8, 12, 13, (9,), 9), (26, 4, 35, 13, (30,), 28), (36, 5, 43, 12, (39,), 38), (20, 26, 28, 33, (23,), 22)]}
TENTS[-9] = TENTS[9][:1]                                  # the one on the bank stays when the caravans leave
# each wagon: left, top, right, first row of its wheels; the column of its steps, their last row
WAGONS = {9: [(9, 15, 18, 23, 13, 24), (19, 15, 28, 23, 23, 24), (30, 15, 39, 23, 34, 24)],
          10: [(14, 9, 23, 17, 18, 19), (8, 20, 17, 28, 12, 30), (26, 15, 35, 23, 30, 24)]}
GANGWAY = {9: [(18, 18, 19, 21), (39, 18, 40, 21), (40, 17, 45, 21)], 10: [(35, 18, 36, 21), (36, 17, 41, 21)]}       # from wagon to wagon, and the cab of the engine
GRASS = 0xD3                                              # a square of plain grass
WHEELS = 2.0, 7.0                                         # how far from its left side the middles of its wheels are


def lifts(number):
    """For the table LIFTS in townview.py."""
    w = WAGONS[number]
    return (FLOOR, [(l, t + 1, r, b) for l, t, r, b, *_ in w] + GANGWAY[number], [(l, t - 1, r, b) for l, t, r, b, *_ in w], [(x, b, last) for _, _, _, b, x, last in w])


def inside(number, x, y):
    """In which tent is this square? 0: in none. The number goes with that of the roof the game lifts, which is in higher bits."""
    for i, (l, t, r, b, *_) in enumerate(TENTS.get(number, ())):
        if l <= x < r and t <= y < b:
            return i + 1
    return lids.inside(number, x, y)


def mark(number, *masks):
    """What builds itself here, and leaves plain ground."""
    for m in masks:
        for l, t, r, b, *_ in TENTS.get(number, ()):
            m[t:t + 2, l:r] = m[t:b, l] = m[t:b, r - 1] = True
            m[b - 2 : b, l:r] = True
        for l, t, r, b, x, last in WAGONS.get(number, ()):
            m[b : b + 2, l:x] = m[b : b + 2, x + 1 : r] = True


def trim(place, walls):
    """The wagons end above the ground."""
    if place.site not in WAGONS:
        return walls
    out = []
    for v in walls:
        q = np.array(v, np.float32).reshape(-1, 8)
        out.append(q)
        for l, t, r, b, *_ in WAGONS.get(place.site, ()):
            m = (q[:, 0] > l - .3) & (q[:, 0] < r + .3) & (q[:, 2] > t - .3) & (q[:, 2] < b + .3) & (q[:, 1] < FLOOR - .28) & (np.repeat(np.abs(q[::3, 4]), 3) < .5)
            q[m, 1] = FLOOR - .28
    return out


def grass(number, pick):
    """What lies under them."""
    for l, t, r, b, *_ in TENTS.get(number, ()):
        GRASS = 0x3C if (abs(number), l) == (9, 37) else 0xD3  # that one stands on the bank
        pick[t:t + 2, l:r] = pick[t:b, l] = pick[t:b, r - 1] = pick[b - 2 : b, l:r] = GRASS
    for l, t, r, b, x, last in WAGONS.get(number, ()):
        pick[b : last + 1, l:r] = GRASS


def _tent(kit, tent, roof):
    l, t, r, b, doors, plain = tent
    canvas = (plain + .02, t + .3, plain + .98, t + 1.96)
    x0, x1, z0, z1 = l + .97, r - .97, t + 1.88, b - .1
    d, H = .07, WALL
    beam = (l + 1.2, t + .1)
    # the back, inside and outside
    cut = lambda a, e: [a, *range(int(a) + 1, int(np.ceil(e))), e]
    for a, e in zip(cut(x0, x1), cut(x0, x1)[1:]):
        kit.panel([(a, H, z0 + d), (a, 0, z0 + d), (e, 0, z0 + d), (e, H, z0 + d)], (a + .01, t + .3, e - .01, t + 1.96))
        kit.panel([(e, H, z0 - d), (e, 0, z0 - d), (a, 0, z0 - d), (a, H, z0 - d)], canvas)
    # the sides: the canvas of the front on the outside, that of the back on the inside
    rows = np.linspace(z0, z1, max(2, round(z1 - z0)) + 1)
    for a, e in zip(rows, rows[1:]):
        for x, s in ((x0, 1), (x1, -1)):
            for side, art in ((s, canvas), (-s, canvas)):
                p = [(x + side * d, H, e), (x + side * d, 0, e), (x + side * d, 0, a), (x + side * d, H, a)]
                kit.panel(p if side > 0 else [p[3], p[2], p[1], p[0]], art)
    # the front, with its doorways
    floor = (l + 1, b - 3)
    for a, e in zip(cut(x0, x1), cut(x0, x1)[1:]):
        c = int(a)
        if c in doors:
            continue
        art = (a + .01, b - 1.6, e - .01, b - .04)
        kit.panel([(a, H, z1 + d), (a, 0, z1 + d), (e, 0, z1 + d), (e, H, z1 + d)], art)
        kit.panel([(e, H, z1 - d), (e, 0, z1 - d), (a, 0, z1 - d), (a, H, z1 - d)], art)
    for c in doors:
        for x, s in ((c, 1), (c + 1, -1)):
            kit.box(x - .05, x + .05, 0, H, z1 - d - .02, z1 + d + .02, beam, beam, beam)
    # poles along the edges, and at the corners
    bar = lambda a, e, f, g, y=H: kit.box(a, e, y - .06, y + .06, f, g, beam, beam, beam)
    w = d + .035
    bar(x0 - w, x1 + w, z0 - w, z0 + w), bar(x0 - w, x1 + w, z1 - w, z1 + w), bar(x0 - w, x0 + w, z0, z1), bar(x1 - w, x1 + w, z0, z1)
    for x in (x0, x1):
        for z in (z0, z1):
            kit.box(x - w, x + w, 0, H + .06, z - w, z + w, beam, beam, beam)
    # the floor goes on to the front
    for row in (b - 2, b - 1):
        for a, e in zip(cut(x0, x1), cut(x0, x1)[1:]):
            c = doors[0]
            kit.face([(a, .012, row), (a, .012, min(row + 1, z1)), (e, .012, min(row + 1, z1)), (e, .012, row)], [(c + .02, row + .3), (c + .02, row + .96), (c + .98, row + .96), (c + .98, row + .3)])
    if not roof:
        return
    # the canvas: from a ridge pole down to the four sides, sagging between the poles
    zm, half = (z0 + z1) / 2, (z1 - z0) / 2 + EAVE
    tip = min(half * .75, (x1 - x0) / 2 - .3)             # how far the ridge stops short of the sides
    X0, X1, Z0, Z1 = x0 - EAVE, x1 + EAVE, z0 - EAVE, z1 + EAVE
    low = H - .06
    peak = min(PEAK, H + .28 * (Z1 - Z0))
    sag = lambda s: low + (peak - low) * (s - .32 * s * (1 - s))       # s: 0 at the eaves, 1 at the ridge
    n, k = max(4, round(X1 - X0)), 4
    ridge = lambda x: np.clip(x, X0 + tip, X1 - tip)
    cloth = lambda i, u, v: (plain + .02 + .96 * u, t + 1.94 - 1.3 * v)
    for i in range(n):
        a, e = X0 + (X1 - X0) * i / n, X0 + (X1 - X0) * (i + 1) / n
        for j in range(k):
            s0, s1 = j / k, (j + 1) / k
            at = lambda x, s, z: (x + (ridge(x) - x) * s, sag(s), z + (zm - z) * s)
            for z, way in ((Z1, 1), (Z0, -1)):
                p = [at(a, s1, z), at(a, s0, z), at(e, s0, z), at(e, s1, z)]
                q = [cloth(0, 0, s1), cloth(0, 0, s0), cloth(0, 1, s0), cloth(0, 1, s1)]
                kit.both(p if way > 0 else [p[3], p[2], p[1], p[0]], q, q)
    m = max(3, round(Z1 - Z0))
    for i in range(m):
        a, e = Z0 + (Z1 - Z0) * i / m, Z0 + (Z1 - Z0) * (i + 1) / m
        for j in range(k):
            s0, s1 = j / k, (j + 1) / k
            at = lambda x, s, z: (x + ((X0 + tip if x < zm * 0 + (X0 + X1) / 2 else X1 - tip) - x) * s, sag(s), z + (zm - z) * s)
            for x, way in ((X0, 1), (X1, -1)):
                p = [at(x, s1, a), at(x, s0, a), at(x, s0, e), at(x, s1, e)]
                q = [cloth(0, 0, s1), cloth(0, 0, s0), cloth(0, 1, s0), cloth(0, 1, s1)]
                kit.both(p if way > 0 else [p[3], p[2], p[1], p[0]], q, q)
    kit.box(X0 + tip - .1, X1 - tip + .1, peak - .05, peak + .06, zm - .06, zm + .06, beam, beam, beam)
    for x in (X0 + tip, X1 - tip):
        kit.box(x - .05, x + .05, peak, peak + .3, zm - .05, zm + .05, beam, beam, beam)


def _wagon(kit, wagon, closed, high):
    l, t, r, b, door, _ = wagon
    front, back = float(b) + .02, t + 1.3
    grey, black, wood = (l + 3.0, b + .3), (l + 2.0, b + 1.6), (l + 1.5, b - .5)
    W = kit.place.w                                       # the grass under it, and the wall tops of its open drawing
    for x in range(l, r):
        for y in range(t + 1, b):
            kit.face([(x, 0, y), (x, 0, y + 1), (x + 1, 0, y + 1), (x + 1, 0, y)], pic(W + l, b, W + l + 1, b + 1))
    # the frame under it, narrower towards the ground as it is drawn
    for (x0, x1, lo, hi, z0, z1) in ((l + .06, r - .06, .5, FLOOR - .1, back, front - .04), (l + .6, r - .6, .34, .5, back + .3, front - .3)):
        kit.box(x0, x1, lo, hi, z0, z1, grey, grey, grey)
    for x in (l + WHEELS[0], l + WHEELS[1]):
        kit.box(x - .06, x + .06, .48, .6, back - .12, front + .14, black, black, black)
        for z, way in ((front + .1, 1), (back - .22, -1)):
            _wheel(kit, x, .58, z, (x, b + 1.13), way)
    if closed:                                            # a curved roof of sheet metal
        x0, x1, z0, z1, n = l - .1, r + .1, back - .25, front + .22, 10
        zm, half, low, up = (z0 + z1) / 2, (z1 - z0) / 2, high - .02, 1.05
        arc = [(zm - half * np.cos(a), low + up * np.sin(a) ** .8) for a in np.linspace(0, np.pi, n + 1)]
        ribs = np.linspace(x0, x1, 5)
        sheet = (l + 3.5, t + .26)
        for (za, ya), (zb, yb) in zip(arc, arc[1:]):
            for a, e in zip(ribs, ribs[1:]):
                kit.face([(a, ya, za), (a, yb, zb), (e, yb, zb), (e, ya, za)], sheet)
            for x in ribs:                                # hoops over it
                o = .05
                kit.face([(x - .06, ya + o, za), (x - .06, yb + o, zb), (x + .06, yb + o, zb), (x + .06, ya + o, za)], wood)
        c = l + 1
        for x, way in ((x0 + .12, -1), (x1 - .12, 1)):    # its ends are boarded
            for (za, ya), (zb, yb) in zip(arc, arc[1:]):
                u = lambda z: c + .02 + 2.9 * (z - z0) / (z1 - z0)
                ua, ub = u(za), min(int(u(za)) + .98, u(zb))
                v = lambda y: b - .04 - .9 * (y - low) / up
                p, q = [(x, ya, za), (x, low - .02, za), (x, low - .02, zb), (x, yb, zb)], [(ua, v(ya)), (ua, v(low)), (ub, v(low)), (ub, v(yb))]
                kit.face(p, q) if way < 0 else kit.face(p[::-1], q[::-1])


def _wheel(kit, x, y, z, middle, way):
    """A wheel as drawn, round and thick; the drawing shows it a little narrower than it is high."""
    R, n, d = .56, 16, .12
    u, v = middle
    a = np.arange(n + 1) * 2 * np.pi / n
    edge = u + .0, v - .76
    for p, q in zip(a, a[1:]):
        at = lambda k, s, zz: (x + R * s * np.sin(k), y - R * s * np.cos(k) + .0, zz)
        spot_ = lambda k, s: (u + .6 * s * np.sin(k), v + .8 * s * np.cos(k))
        for zz, w in ((z + d, 1), (z, -1)):
            for s0, s1 in ((0, .5), (.5, .97)):
                spot = [spot_(p, s1), spot_(q, s1), spot_(q, s0), spot_(p, s0)]
                shape = [at(p, s1, zz), at(q, s1, zz), at(q, s0, zz), at(p, s0, zz)]
                kit.face(shape if w > 0 else shape[::-1], spot if w > 0 else spot[::-1])
        rim = [at(p, 1, z), at(q, 1, z), at(q, 1, z + d), at(p, 1, z + d)]
        kit.face(rim[::-1], edge)


def build(place, pad, high):
    if place.site not in TENTS or place.room:
        return []
    kit = Kit(place)
    for i, tent in enumerate(TENTS.get(place.site, ())):
        if place.own[tent[1] + pad, tent[0] + pad]:
            _tent(kit, tent, place.tented != i + 1)
    for l, t, r, b in GANGWAY.get(place.site, ()):
        if place.own[t + pad, l + pad]:
            w = WAGONS[place.site][0]
            for x in range(l, r):
                for y in range(t, b):
                    kit.face([(x, 0, y), (x, 0, y + 1), (x + 1, 0, y + 1), (x + 1, 0, y)], pic(place.w + w[0], w[3], place.w + w[0] + 1, w[3] + 1))
            if r - l == 1:                                # planks from one wagon to the next
                kit.box(l, r, FLOOR - .16, FLOOR + .01, t, b, (l, t, r, b), (l + .5, t + .5), (l + .5, t + .5))
    for w in WAGONS.get(place.site, ()):
        if place.own[w[1] + pad, w[0] + pad]:
            _wagon(kit, w, bool(place.cover[w[1] + 2 + pad, w[0] + 2 + pad]), high + FLOOR)
    return kit.out
