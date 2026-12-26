"""The ship of Uranbatol, in harbour (map 40) and at sea after the battle on its deck (map 41): the rowing boat, and the curved rail of
the bow. Both are drawn seen from above; the outlines are taken from the drawing, the heights are made up. On map 41 the same things
lie two squares further left and three further down, and the rail on the left is broken off."""
import numpy as np

import stern
from changer import Kit

SQ = 24
SHIFT = {40: (0, 0), 41: (-2, 3)}
MIDDLE = 16.52                                            # the bow is the same on both sides of this line
BOAT = [(x, y) for x in (11, 12) for y in (17, 18, 19)]
LEFT = [(10, 21), (11, 21), (10, 22), (11, 22), (10, 23), (11, 23), (12, 23), (13, 23), (10, 24), (11, 24), (12, 24), (13, 24), (14, 24), (10, 25), (11, 25), (12, 25),
        (13, 25), (14, 25), (11, 26), (12, 26), (13, 26), (14, 26), (12, 27), (13, 27), (14, 27), (13, 28), (14, 28)]
HEAD = [(x, y) for x in (15, 16, 17) for y in (24, 25, 26, 27, 28)] + [(16, 29)]            # the figurehead, and the post below it
RIGHT = [(32 - x, y) for x, y in LEFT]
dots = lambda *p: [(8 + x / 96, 15 + y / 96) for x, y in p]
INNER = dots((292, 578), (303, 625), (322, 668), (352, 730), (400, 785), (480, 860), (530, 905), (600, 940), (672, 965), (818, 1000))
OUTER = dots((198, 585), (201, 635), (212, 680), (262, 738), (330, 805), (400, 872), (500, 985), (580, 1022), (672, 1055), (818, 1099))
BROKEN = dots((338, 710))[0], dots((290, 770))[0]         # where the rail ends on map 41
RAIL, KEEL = 0.62, -0.9
PLANKS = 0x09, 0x0B, 0x10, 0x11                           # the rows of planks of the deck, from row 20 on
FIGURE = (369, 602, 428, 663)                             # the figurehead in the drawing of map 40, in dots
RIM, FLOOR = 0.46, 0.14                                   # the boat: its edge, and the boards one stands on


def bow(number, side):
    """The squares of map 40 that the rail of one side lies over; on map 41 the deck is open where it broke off."""
    s = LEFT + HEAD if side < 0 else RIGHT + HEAD
    return [(x, y) for x, y in s if (x < 17) == (side < 0) and (number == 40 or side > 0 or x > 10 and y > 21)]


def mark(number, m):
    dx, dy = SHIFT[number]
    for x, y in [*BOAT, *bow(number, -1), *bow(number, 1), *stern.squares(number)]:
        m[y + dy, x + dx] = True


def rail(number, side):
    """The two edges of the rail, from its end to the bow, in squares of map 40."""
    a, b = INNER, OUTER
    if number == 41 and side < 0:
        a, b = [BROKEN[0], *INNER[4:]], [BROKEN[1], *OUTER[4:]]
    return (a, b) if side < 0 else tuple([(2 * MIDDLE - x, y) for x, y in e] for e in (a, b))


def lines(number, side, x, y):
    """For every dot of a square: how far down it is, how far down the two edges of the rail are, and is it beyond the end of the rail."""
    a, b = (np.array(sorted(e)) for e in rail(number, side))
    v, u = np.mgrid[0:SQ, 0:SQ]
    X, Z = x + (u + .5) / SQ, y + (v + .5) / SQ
    out = X < b[0, 0] if side < 0 else X > b[-1, 0]
    return Z, np.interp(X, a[:, 0], a[:, 1]), np.interp(X, b[:, 0], b[:, 1]), out & (number == 40 or side > 0)


def sea(number, wet, pad):
    """Water right up to the ship's side, and none on deck."""
    dx, dy = SHIFT[number]
    stern.sea(wet, dx, dy, pad)
    for side in (-1, 1):
        for x, y in bow(number, side):
            z, _, edge, beyond = lines(number, side, x, y)
            at = np.s_[(y + dy + pad) * SQ : (y + dy + pad + 1) * SQ, (x + dx + pad) * SQ : (x + dx + pad + 1) * SQ]
            wet[at] = (z > edge - .12) | beyond & (z > rail(number, side)[1][0][1])
    wet[(29 + dy + pad) * SQ :, (16 + dx + pad) * SQ : (17 + dx + pad) * SQ] = True                 # past the post at the bow


def clean(place, left, right):
    """The deck goes on under the boat and the rail."""
    dx, dy = SHIFT[place.number]
    at = lambda a, x, y: a[(y + dy) * SQ : (y + dy + 1) * SQ, (x + dx) * SQ : (x + dx + 1) * SQ]
    plank = lambda y: place._block(PLANKS[y % 4])
    for x, y in [*BOAT, stern.POT, *stern.squares(place.number)]:
        at(right, x, y)[:] = plank(y)
    for side in (-1, 1):
        for x, y in bow(place.number, side):
            z, edge, _, beyond = lines(place.number, side, x, y)
            at(right, x, y)[:] = np.where((z < edge - .06) & ~beyond, at(left, x, y), plank(y))


def figure(place, kit):
    """The figurehead: every line of dots of the drawing is a thin bar."""
    dx, dy = SHIFT[place.number]
    l, t, r, d = FIGURE
    pic = place.art_now[t + dy * SQ : d + dy * SQ, l + dx * SQ : r + dx * SQ]
    m = np.isin(pic, (1, 2, 3, 9, 11, 12))
    near = np.pad(m, 1)
    near = near[1:-1, 1:-1] | near[:-2, 1:-1] | near[2:, 1:-1] | near[1:-1, :-2] | near[1:-1, 2:]
    m |= near & np.isin(pic, (0, 14))
    seen = np.zeros_like(m)
    seen[30, m.shape[1] // 2] = True
    while True:                                           # one piece, from the middle of the face
        p = np.pad(seen, 1)
        more = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]) & m
        if (more == seen).all():
            break
        seen = more
    k, z = 1 / SQ, OUTER[-1][1] + .55 + dy
    top = RAIL + 1.3
    for y in range(seen.shape[0]):
        e = np.flatnonzero(np.diff(np.pad(seen[y].astype(int), 1)))
        for a, b in zip(e[::2], e[1::2]):
            x0, x1, h = (l + a) * k + dx, (l + b) * k + dx, top - y * k
            v = (t + y + .5) * k + dy
            deep = .12 + .3 * min(1, (b - a) / 20)        # the face is thicker than the horns
            art = ((x0 + .3 * k, v - .2 * k), (x0 + .3 * k, v + .2 * k), (x1 - .3 * k, v + .2 * k), (x1 - .3 * k, v - .2 * k))
            c = [(x, h - q, w) for w in (z + deep / 2, z - deep / 2) for x, q in ((x0, 0), (x0, k), (x1, k), (x1, 0))]
            kit.face(c[:4], art)
            kit.face((c[7], c[6], c[5], c[4]), (art[3], art[2], art[1], art[0]))
            kit.face((c[4], c[5], c[1], c[0]), art[0])
            kit.face((c[3], c[2], c[6], c[7]), art[2])
            kit.face((c[4], c[0], c[3], c[7]), art)
            kit.face((c[1], c[5], c[6], c[2]), art)


def build(place):
    number, (dx, dy) = place.number, SHIFT[place.number]
    kit = Kit(place)
    P = lambda q, h: (q[0] + dx, h, q[1] + dy)
    art = lambda q, down=0.0: (q[0] + dx, q[1] + dy + down)

    def facing(p, t, out):
        """Turns the piece so that it looks along `out`."""
        n = np.cross(np.subtract(p[1], p[0]), np.subtract(p[3], p[0]))
        kit.face(p if np.dot(n, out) >= 0 else p[::-1], t if np.dot(n, out) >= 0 or len(t) == 2 else t[::-1])
    for side in (-1, 1):
        a, b = rail(number, side)
        for k in range(len(a) - 1):
            i, j, m, n = a[k], b[k], b[k + 1], a[k + 1]
            c = (i, j, m, n) if k < len(a) - 2 else (a[-4], b[-4], b[-3], a[-3])                    # in the middle the head is drawn over the rail
            facing((P(i, RAIL), P(j, RAIL), P(m, RAIL), P(n, RAIL)), [art(q) for q in c], (0, 1, 0))
            mid = np.subtract(np.add(j, m), np.add(i, n)) / 2
            away = np.array((mid[0], 0, mid[1]))
            hull = [8 + (3.75, 4.15)[q] if side < 0 else 2 * MIDDLE - 8 - (3.75, 4.15)[q] for q in (0, 1)]
            wood = lambda h: [art((q, 15 + h)) for q in hull]
            (o0, o1), (u0, u1) = wood(8.62), wood(8.98)   # the orange band above the hull, and the hull itself
            facing((P(j, RAIL), P(j, 0), P(m, 0), P(m, RAIL)), (art(c[1], .06), art(c[1], .4), art(c[2], .4), art(c[2], .06)), away)
            facing((P(i, RAIL), P(i, 0), P(n, 0), P(n, RAIL)), (art(b[-3], .06), art(b[-3], .4), art(b[-2], .4), art(b[-2], .06)), -away)
            d0, d1 = wood(9.55), wood(10.2)
            facing((P(j, 0), P(j, KEEL), P(m, KEEL), P(m, 0)), (d0[0], d1[0], d1[1], d0[1]), away)
        i, j = a[0], b[0]                                 # the end of it
        away = (a[0][0] - a[1][0], 0, a[0][1] - a[1][1])
        facing((P(i, RAIL), P(i, 0), P(j, 0), P(j, RAIL)), (art(b[-3], .06), art(b[-3], .4), art(b[-2], .4), art(b[-2], .06)), away)
        facing((P(i, 0), P(i, KEEL), P(j, KEEL), P(j, 0)), (d0[0], d1[0], d1[1], d0[1]), away)
    # the post at the very front, and the figurehead on it
    x, z = MIDDLE + dx, OUTER[-1][1] + dy
    wood = (385 / SQ + dx, 665 / SQ + dy, 407 / SQ + dx, 690 / SQ + dy)
    kit.box(x - .44, x + .44, KEEL, RAIL - .1, z - .2, z + .42, (x, wood[1] + .3), wood, (x, wood[1] + .3))
    figure(place, kit)
    # the boat: rings from the keel up over the edge and down inside, each point drawn as the picture shows it from above
    c = (8 + 383.5 / 96, 15 + 310 / 96)
    half = [(0, 194), (40, 195), (54, 201), (61, 214), (61, 260), (61, 310), (61, 350), (60, 385), (42, 412), (20, 432), (9, 446), (0, 446)]
    ring = [(383.5 + x, y) for x, y in half] + [(383.5 - x, y) for x, y in half[-2:0:-1]]
    ring = dots(*ring)
    n = len(ring)
    size = lambda s, t: [(c[0] + (x - c[0]) * s, c[1] + (z - c[1]) * t) for x, z in ring]
    levels = [(size(.62, .80), .02), (size(.88, .93), .22), (size(1, 1), RIM), (size(.80, .89), RIM), (size(.66, .82), FLOOR)]
    drawn = [None, None, size(.99, .99), size(.80, .89), size(.62, .82)]
    plank = lambda u, v: art((10.1 + u * .8, 17.45 + v * .9))                              # the reddish wood of the rail beside it
    for r, ((p, h0), (q, h1)) in enumerate(zip(levels, levels[1:])):
        for k in range(n):
            m = (k + 1) % n
            mid = np.subtract(np.add(p[k], p[m]), np.multiply(c, 2))
            out = np.array((mid[0], -.4 if r < 2 else 0, mid[1])) if r < 2 else np.array((0, 1, 0)) if r == 2 else np.array((-mid[0], .3, -mid[1]))
            if r < 2:
                u, v = (k % 6) / 6, .1 + .45 * r
                t = (plank(u, v + .4), plank(u, v), plank(u + 1 / 6, v), plank(u + 1 / 6, v + .4))
            else:
                t = (art(drawn[r + 1][k]), art(drawn[r][k]), art(drawn[r][m]), art(drawn[r + 1][m]))
            facing((P(q[k], h1), P(p[k], h0), P(p[m], h0), P(q[m], h1)), t, out)
    p, h = levels[-1]
    for k in range(n):                                    # its floor
        m = (k + 1) % n
        facing((P(c, h), P(p[k], h), P(p[m], h), P((c[0] + 1e-3, c[1]), h)), (art(c, .1), art(drawn[-1][k]), art(drawn[-1][m]), art(c, .1)), (0, 1, 0))
    dark = art((c[0], 15 + 312 / 96))
    for z, w in ((262, 47), (352, 47)):                   # two benches across, both like the one that is drawn
        l, r = c[0] - w / 96, c[0] + w / 96
        z = 15 + z / 96
        kit.box(l + dx, r + dx, .30, .35, z - .1 + dy, z + .1 + dy, (*art((c[0] - 30 / 96, 15 + 293 / 96)), *art((c[0] + 30 / 96, 15 + 304 / 96))), dark, dark)
    return kit.out + stern.build(place, dx, dy)
