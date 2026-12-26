"""The engine that pulls the caravans (maps 9 and 10).

Its walls stand on the same lines as those of the wagons, and are as high; so are its floor and its wheels. Behind the control desk pipes
run to the boiler, a black iron block across the end, with copper pipes on its outside. The game draws it without a roof."""
import numpy as np

import camp
from changer import Kit

LEFT = {9: 40, 10: 36}                                    # the first column of it; everything below is given for map 9
BACK, FRONT, THICK = 16.35, 23.0, .6                      # its long walls
BRICK = 41.02, 18.02, 41.98, 18.98


def mark(number, *masks):
    if number in LEFT:
        d = LEFT[number]
        for m in masks:
            m[15:17, d : d + 5] = m[17:20, d + 3 : d + 5] = m[21:25, d : d + 7] = m[17:21, d + 5 : d + 7] = True
            m[[17, 21], d - 1] = True                     # chains


def grass(number, pick):
    if number in LEFT:
        d = LEFT[number]
        pick[15:17, d : d + 5] = pick[21:25, d : d + 7] = pick[17:21, d + 5 : d + 7] = pick[[17, 21], d - 1] = camp.GRASS


def top_of(place):
    return place.high + camp.FLOOR


def blocks(place, x, y, z):
    """Is this point inside one of its walls?"""
    if place.number not in LEFT or place.room:
        return False
    x -= LEFT[place.number] - 40
    if not 40 <= x <= 46 or not BACK <= z <= FRONT or not .3 < y < top_of(place):
        return False
    return z > FRONT - THICK or z < BACK + THICK or x > 45 or 43 < x and z < 20 and y < camp.FLOOR + 1.25


def build(place, pad):
    if place.number not in LEFT or place.room or not place.own[18 + pad, LEFT[place.number] + pad]:
        return []
    d = LEFT[place.number] - 40
    kit = Kit(place)
    X = lambda x: x + d                                   # both camps have the same drawing
    A = lambda l, t, r, b: (l + d, t, r + d, b)
    S = lambda x, y: (x + d, y)
    F, T = camp.FLOOR, top_of(place)
    slate, grey, black, wood = S(40.8, 23.5), S(40.8, 22.5), S(45.5, 19.0), S(41.5, 16.2)
    box = lambda x0, x1, y0, y1, z0, z1, *art: kit.box(X(x0), X(x1), y0, y1, z0, z1, *art)

    def panel(p, art):
        kit.panel([(X(x), y, z) for x, y, z in p], A(*art))

    # the frame, on its wheels
    box(40.03, 44.97, .28, F - .03, BACK + .06, FRONT - .04, slate, slate, slate)
    panel([(40.03, F - .03, FRONT - .03), (40.03, .28, FRONT - .03), (41.2, .28, FRONT - .03), (41.2, F - .03, FRONT - .03)], (40.02, 23.02, 41.2, 23.95))
    for x in (42.0, 44.0):
        box(x - .06, x + .06, .5, .62, BACK - .12, FRONT + .16, black, black, black)
        for z, way in ((FRONT + .1, 1), (BACK - .22, -1)):
            camp._wheel(kit, X(x), .58, z, S(x, 24.15), way)
    # the long walls: iron plates outside, wood inside
    for z0, z1, out, tops in ((FRONT - THICK, FRONT, 1, (40.02, 21.03, 44.98, 21.6)), (BACK, BACK + THICK, -1, (40.02, 15.03, 44.98, 15.6))):
        panel([(40, T, z0), (40, T, z1), (45, T, z1), (45, T, z0)], tops)
        far, near = (z1, z0) if out > 0 else (z0, z1)
        p = [(40, T, far), (40, F, far), (45, F, far), (45, T, far)]
        panel(p if out > 0 else [p[3], p[2], p[1], p[0]], (40.02, 21.68, 44.98, 22.95))
        for k in range(5):
            p = [(40 + k, T, near), (40 + k, F, near), (41 + k, F, near), (41 + k, T, near)]
            panel(p if out < 0 else [p[3], p[2], p[1], p[0]], (41.02, 15.68, 41.98, 16.98))
        panel([(40, T, z0), (40, F, z0), (40, F, z1), (40, T, z1)], (40.02, 21.68, 40.6, 22.95))
        panel([(45, T, z1), (45, F, z1), (45, F, z0), (45, T, z0)], (40.02, 21.68, 40.6, 22.95))
    # the floor
    y = F + .008
    for x in range(40, 45):
        for z0, z1 in ((BACK + THICK, 17), (17, 18), (18, 19), (19, 20), (20, 21), (21, 22), (22, FRONT - THICK)):
            panel([(x, y, z0), (x, y, z1), (x + 1, y, z1), (x + 1, y, z0)], (BRICK[0], BRICK[1], BRICK[2], BRICK[1] + .96 * (z1 - z0)))
    # the control desk: a slanting front with its lamps and levers
    z0, z1, lo, hi, x0, x1, x2 = 17.02, 19.98, F + .6, F + 1.25, 43.04, 43.66, 43.98
    n = 6
    for k in range(n):
        a, b = k / n, (k + 1) / n
        za, zb = z0 + (z1 - z0) * a, z0 + (z1 - z0) * b
        left, right = lambda s: S(43.05, 17.1 + 2.45 * s), lambda s: S(43.66, 16.12 + 2.8 * s)
        kit.face([(X(x0), lo, za), (X(x0), lo, zb), (X(x1), hi, zb), (X(x1), hi, za)], (left(a), left(b), right(b), right(a)))
    panel([(x1, hi, z0), (x1, hi, z1), (x2, hi, z1), (x2, hi, z0)], (43.69, 16.08, 43.96, 18.92))
    kit.face([(X(x0), lo, z0), (X(x0), F, z0), (X(x0), F, z1), (X(x0), lo, z1)], slate)
    kit.face([(X(x2), hi, z1), (X(x2), F, z1), (X(x2), F, z0), (X(x2), hi, z0)], slate)
    for z, way in ((z1, 1), (z0, -1)):
        for p in ([(x0, lo, z), (x0, F, z), (x2, F, z), (x2, lo, z)], [(x1, hi, z), (x0, lo, z), (x2, lo, z), (x2, hi, z)]):
            p = [(X(a), b, c) for a, b, c in p]
            kit.face(p if way > 0 else p[::-1], slate)
    # pipes from the desk to the boiler
    iron = lambda up: S(44.2, 17.06) if up > .3 else S(40.8, 22.5) if up > -.4 else slate
    box(44.7, 45.0, F, F + .75, 17.05, 19.98, grey, slate, slate)
    for k in range(9):
        z, end = 17.2 + .32 * k, 44.84 if k % 3 == 1 else 44.5
        kit.tube([(X(x2 - .02), F + 1.0, z), (X(end - .1), F + 1.0, z), (X(end - .02), F + .97, z), (X(end), F + .88, z), (X(end), F + (.7 if k % 3 == 1 else 0), z)], .06, 6, iron)
    # the boiler
    up = T - .2
    box(45.0, 45.7, .45, up, 17.36, 22.62, (45.02 + d, 17.4, 45.66 + d, 22.28), black, black)
    box(45.68, 45.98, .35, up + .04, 17.36, 22.62, (45.7 + d, 17.4, 45.94 + d, 22.28), grey, grey)
    kit.face([(X(45.985), up - .3, 22.3), (X(45.985), .7, 22.3), (X(45.985), .7, 17.7), (X(45.985), up - .3, 17.7)], black)
    for z in (17.53, 19.99, 22.46):                       # rivets
        for h in (.52, up - .13):
            box(45.97, 46.02, h - .05, h + .05, z - .05, z + .05, slate, slate, slate)
    for za, zb in ((17.0, 17.36), (22.62, 22.98)):        # what holds it to the walls
        box(45.0, 45.64, .9, up - .15, za, zb, (45.02 + d, 17.02, 45.62 + d, 17.32), grey, grey)
        for h in (1.05, up - .35):
            for x in (45.18, 45.46):
                box(x - .05, x + .05, h - .05, h + .05, za - .03, zb + .03, slate, slate, slate)
    # copper pipes on its outside
    copper = lambda up: S(46.77, 19.5) if up > .8 else S(46.86, 19.5) if up > -.6 else S(46.92, 19.5)
    for x, za, zb, h in ((46.8, 18.17, 20.8, up - .55), (46.48, 18.85, 21.5, 1.15)):
        c = .14
        kit.tube([(X(45.95), h, za), (X(x - c), h, za), (X(x - c * .3), h, za + c * .3), (X(x), h, za + c), (X(x), h, zb - c), (X(x - c * .3), h, zb - c * .3), (X(x - c), h, zb), (X(45.95), h, zb)], .12, 8, copper)
    # chains to the last wagon
    for z in (17.2, 22.2):
        for k in range(8):
            a = 39 + k / 8
            sag = lambda s: .62 - .12 * np.sin(np.pi * s)
            w = (.05, .02) if k % 2 else (.02, .05)
            box(a - .01, a + .135, sag(k / 8 + .06) - w[0], sag(k / 8 + .06) + w[0], z - w[1], z + w[1], black, black, black)
    return kit.out
