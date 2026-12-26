"""Alterone's castle from outside. The game draws its front as a picture at the edge of the town (map 4), and its rooms from above on a map of
their own (map 5). Here the town and the castle are one place, so the rooms need the walls, the towers and the gate of that picture round
them. They are off as soon as Max is at the gate. The outline is that of the rooms; the heights are made up from the picture."""
import numpy as np
from changer import Kit
from joined import GROUPS

NUMBER, CASTLE, OFF = 4, 5, 9                             # OFF: takes the place of the number of a house in lids.py
_group = next(g for g in GROUPS if NUMBER in g)
AT = tuple(np.subtract(_group[CASTLE], _group[NUMBER]))   # squares of the castle's map are that much further on the town's
BODIES = [(4.0, 10.3, 33.06, 30.06), (7.95, 4.35, 29.05, 10.4)]              # its walls from outside: left, back, right, front
TOWERS = [(10.0, 29.0), (27.0, 29.0)]
GATE, POSTS = (17.0, 20.0), (15.55, 21.45)
WALL, DECK = 5.0, 4.72                                    # heights: the top of the walls under the battlements, and the roof behind them
SHAFT, DRUM, TOP = 5.7, 6.2, 8.2                          # and of a round tower: where it widens, and its top
NAMES = "brick window ledge battlement shaft0 shaft1 drum0 drum1 rim0 rim1 post cone flag teeth0 teeth1".split()
BLOCKS = (0x2AF, 0x2BB, 0x2A2, 0x299, 0x2B4, 0x2B5, 0x296, 0x297, 0x2AB, 0x2AC, 0x2B6, 0x2AE, 0x2A1, 0x2B7, 0x2B8)
PIECES = {(NUMBER, 950 + i, 0): k for i, k in enumerate(BLOCKS)}


def lifted(number, current, people):
    """Its outside is off while Max is in it, or close to the gate."""
    return OFF if number == NUMBER and current == CASTLE and people and (people[0].y <= 30 or people[0].x >= 36) else 0


def on(place):
    return place.number == NUMBER and place.joined and not place.room and not place.uncovered and place.tented != OFF


def height(place, x, z):
    if not on(place):
        return 0.0
    x, z = x - AT[0], z - AT[1]
    if any((x - a) ** 2 + (z - b) ** 2 < 6.8 for a, b in TOWERS):
        return TOP + .3
    return WALL + .3 if any(l <= x <= r and t <= z <= b for l, t, r, b in BODIES) else 0.0


def build(place):
    if not on(place):
        return []
    kit = Kit(place)
    spot = {n: place.kept_at(place.kept[950 + i, 0]) for i, n in enumerate(NAMES)}
    pic = lambda n, l=.01, t=.01, r=.99, b=.99: [(spot[n][0] + u, spot[n][1] + v) for u, v in ((l, t), (l, b), (r, b), (r, t))]
    dot = lambda n, u, v: (spot[n][0] + u, spot[n][1] + v)
    P = lambda x, y, z: (x + AT[0], y, z + AT[1])
    face = lambda p, t: kit.face([P(*q) for q in p], t)
    dark, pale, black = dot("battlement", .5, .3), dot("battlement", .52, .9), dot("shaft0", .98, .12)
    grey = dot("ledge", .5, .52)

    def box(x0, x1, y0, y1, z0, z1, top, side):
        kit.box(x0 + AT[0], x1 + AT[0], y0, y1, z0 + AT[1], z1 + AT[1], top, side, side)

    def wall(a, b, gap=None, windows=True):
        """From a to b, seen from the side where a is on the left."""
        a, b = np.array(a, float), np.array(b, float)
        n = max(1, round(float(np.abs(b - a).sum())))
        d = (b - a) / n
        for i in range(n):
            p, q = a + d * i, a + d * (i + 1)
            if gap and gap[0] - .01 <= p[0] and q[0] <= gap[1] + .01:
                continue
            for j, name in enumerate(("brick", "window" if windows and i % 3 == 1 else "brick", "brick", "brick", "ledge")):
                face([(p[0], j + 1, p[1]), (p[0], j, p[1]), (q[0], j, q[1]), (q[0], j + 1, q[1])], pic(name))
        # battlements, and the inner side of the parapet
        face([(b[0], WALL, b[1]), (b[0], DECK, b[1]), (a[0], DECK, a[1]), (a[0], WALL, a[1])], grey)
        u = d / np.linalg.norm(d)
        back = np.array((u[1], -u[0])) * .28              # into the building
        m = max(1, round(n / .7))
        for i in range(m):
            c = a + (b - a) * (i + .5) / m
            q = np.array([c - u * .17, c + u * .17, c - u * .17 + back, c + u * .17 + back])
            box(q[:, 0].min(), q[:, 0].max(), WALL - .3, WALL + .32, q[:, 1].min(), q[:, 1].max(), pale, grey)

    (l, t, r, b), (l1, t1, r1, b1) = BODIES
    cut = [l, *[x for x in np.arange(np.ceil(l), r) if not GATE[0] < x < GATE[1]], r]
    # the front, with the gate in it
    wall((l, b), (GATE[0], b)), wall((GATE[1], b), (r, b))
    wall((r, b), (r, t)), wall((l, t), (l, b))
    wall((r, t), (r1, t)), wall((r1, t), (r1, t1)), wall((r1, t1), (l1, t1)), wall((l1, t1), (l1, t)), wall((l1, t), (l, t))
    for x0, z0, x1, z1 in BODIES:
        for x in np.arange(x0, x1, 4):
            for z in np.arange(z0, z1, 4):
                X, Z = min(x + 4, x1), min(z + 4, z1)
                face([(x, DECK, z), (x, DECK, Z), (X, DECK, Z), (X, DECK, z)], dark)
    g0, g1 = GATE
    mid, wide = (g0 + g1) / 2, (g1 - g0) / 2
    arch = lambda x: 1.9 + 1.05 * np.sqrt(max(0, 1 - ((x - mid) / wide) ** 2))
    xs = np.linspace(g0, g1, 13)
    deep = b - 1.3
    for i, (x, X) in enumerate(zip(xs, xs[1:])):
        k = i // 4                                        # which of three squares of wall it is in
        u, U = (x - g0) - k + .01, (X - g0) - k - .01
        for lo, hi, name in ((1, 2, "brick"), (2, 3, "brick"), (3, 4, "teeth%d" % (k % 2)), (4, 5, "ledge")):
            y, Y = max(lo, arch(x)), max(lo, arch(X))
            if min(y, Y) < hi:
                y, Y = min(y, hi), min(Y, hi)
                q = pic(name)
                at = lambda a, h: (spot[name][0] + a, spot[name][1] + .01 + .98 * (hi - h))
                face([(x, hi, b), (x, y, b), (X, Y, b), (X, hi, b)], [at(u, hi), at(u, y), at(U, Y), at(U, hi)])
        face([(x, arch(x), b), (x, arch(x), deep), (X, arch(X), deep), (X, arch(X), b)], black)
        face([(x, arch(x), deep), (x, 0, deep), (X, 0, deep), (X, arch(X), deep)], black)
        face([(x, arch(x) + .07, b + .03), (x, arch(x), b + .03), (X, arch(X), b + .03), (X, arch(X) + .07, b + .03)], pale)
    for x, z0, z1 in ((g0, b, deep), (g1, deep, b)):
        for j in range(2):
            face([(x, min(j + 1, 1.9), z0), (x, j, z0), (x, j, z1), (x, min(j + 1, 1.9), z1)], pic("brick", b=.99 if not j else .9))
    for i in range(4):
        x = g0 + (i + .5) * (g1 - g0) / 4
        box(x - .17, x + .17, WALL - .3, WALL + .32, b - .28, b, pale, grey)

    def ring(cx, cz, rows, n=16):
        """Round walls: for every row its radius and height below and above, and what is drawn on it."""
        a = np.arange(n + 1) * 2 * np.pi / n
        for r0, y0, r1, y1, art in rows:
            for i in range(n):
                p, q = a[i], a[i + 1]
                s = [np.sin(p), np.sin(q)]
                c = np.cos((p + q) / 2)
                if c < 0:                                 # the back is drawn like the front
                    s = [-s[0], -s[1]]
                if isinstance(art, tuple):
                    t = art
                else:
                    side = 0 if sum(s) < 0 else 1
                    name = art[0] if len(art) == 1 else art[side]
                    f = (lambda v: 1 + v) if len(art) > 1 and side == 0 else (lambda v: v)
                    if len(art) == 1:
                        f = lambda v: .66 + .29 * v
                    e = [np.clip(f(v), .01, .99) for v in s]
                    t = [dot(name, e[0], .01), dot(name, e[0], .99), dot(name, e[1], .99), dot(name, e[1], .01)]
                face([(cx + r1 * np.sin(p), y1, cz + r1 * np.cos(p)), (cx + r0 * np.sin(p), y0, cz + r0 * np.cos(p)),
                      (cx + r0 * np.sin(q), y0, cz + r0 * np.cos(q)), (cx + r1 * np.sin(q), y1, cz + r1 * np.cos(q))], t)
        return a

    for cx, cz in TOWERS:
        shaft, drum = ["shaft0", "shaft1"], ["drum0", "drum1"]
        a = ring(cx, cz, [(2, j, 2, min(j + 1, SHAFT), shaft) for j in range(6)] + [(2, SHAFT, 2.5, DRUM, black), (2.55, DRUM - .08, 2.55, DRUM + .06, pale)] +
                 [(2.5, DRUM + j, 2.5, min(DRUM + j + 1, TOP), drum) for j in range(2)] + [(2.2, TOP, 2.2, TOP - .3, grey)][:0])
        for i in range(16):
            p, q = a[i], a[i + 1]
            on_ = lambda k, r_, y: (cx + r_ * np.sin(k), y, cz + r_ * np.cos(k))
            face([on_(p, 2.2, TOP), on_(p, 2.5, TOP), on_(q, 2.5, TOP), on_(q, 2.2, TOP)], pale)
            face([on_(q, 2.2, TOP), on_(q, 2.2, TOP - .35), on_(p, 2.2, TOP - .35), on_(p, 2.2, TOP)], grey)
            face([(cx, TOP - .35, cz), on_(p, 2.2, TOP - .35), on_(q, 2.2, TOP - .35), (cx, TOP - .35, cz)], dark)
            if i % 1 == 0:                                # a stone on the middle of every side
                w = (p + q) / 2
                s = .11
                e = [on_(w - s, 2.5, 0), on_(w + s, 2.5, 0), on_(w + s, 2.2, 0), on_(w - s, 2.2, 0)]
                hi = [(x, TOP + .36, z) for x, _, z in e]
                face([hi[3], hi[0], hi[1], hi[2]], pale)
                for j in range(4):
                    k = (j + 1) % 4
                    face([hi[j], (e[j][0], TOP, e[j][2]), (e[k][0], TOP, e[k][2]), hi[k]], grey)
    for cx in POSTS:
        cz = b + .12
        ring(cx, cz, [(.45, j, .45, j + 1, ["post"]) for j in range(4)] + [(.58, 3.95, .45, 4.05, black), (.58, 4.0, .02, 5.0, ["cone"])], 8)
        box(cx - .02, cx + .02, 5.0, 5.55, cz - .02, cz + .02, pale, grey)
        q = [P(cx + .02, 5.52, cz), P(cx + .02, 5.3, cz), P(cx + .42, 5.38, cz), P(cx + .42, 5.45, cz)]
        kit.both(q, dot("flag", .72, .76), dot("flag", .72, .76))
    return kit.out
