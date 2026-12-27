"""The wooden palisade of Uranbatol (map 29): stakes side by side with a beam on top, round the houses, along the quay and on both sides of
the gate. The game draws its front where it runs from left to right, and only the top of it where it runs away from us, so high that
both meet at the corners. Beside it lie stacks of boards, and logs lean against it. All places are in squares of the map."""
import numpy as np

from changer import Kit

NUMBER = 29
HIGH, THICK, STEP = 1.6, .165, 1 / 3
NORTH, GATE, YARD = 5.84, 18.84, 24.84                    # the rows its feet are drawn on
WEST, QUAY, EAST = 28.5, 42.5, 55.5                       # and its columns
LINES = [((WEST, NORTH), (QUAY, NORTH)), ((WEST, NORTH), (WEST, YARD)), ((WEST, YARD), (32, YARD)), ((QUAY, NORTH), (QUAY, GATE)),
         ((QUAY, GATE), (46, GATE)), ((48, GATE), (EAST, GATE)), ((EAST, GATE), (EAST, 28.4)), ((.17, 4.84), (1.83, 4.84))]
DOOR, SHUT = (46, 17), 0x31E                              # the left top square of the gate, and what lies there until the story opens it
# stacks of boards: left, right, front, how high; then the part of the drawing that is the top, and the part that is the front
BOARDS = [(36.02, 37.94, 6.94, .8, (5.72, 5.98), (6.02, 6.94)), (53.02, 53.94, 19.94, .9, (18.38, 18.75), (18.95, 19.94)), (51.02, 52.94, 20.94, .6, (20.03, 20.3), (20.36, 20.94)),
          (44.02, 45.94, 11.94, .8, (10.1, 10.9), (11.08, 11.94)), (43.02, 43.94, 13.94, .5, (13.05, 13.4), (13.5, 13.94)), (43.02, 43.94, 14.94, .5, (14.05, 14.4), (14.5, 14.94))]
# logs that lean on something: the column, the row of the foot, the row and height of the upper end
LOGS = [(x, 6.58, 6.1, 1.55) for x in (41.16, 41.5, 41.84)] + [(40.84, 6.2, 6.05, .7)] + [(x, 19.92, 19.12, 1.5) for x in (54.17, 54.5, 54.83)] + [(x, 21.9, 21.02, 1.0) for x in (52.17, 52.5, 52.83)]
AREA = [(0, 3, 2, 5), (28, 4, 43, 6), (28, 23, 32, 25), (42, 17, 56, 19), (36, 6, 38, 7), (41, 6, 42, 7), (53, 19, 55, 20), (51, 20, 53, 21), (52, 21, 53, 22), (44, 10, 46, 12), (43, 13, 44, 15)]
SAND, PAVING, GRASS = 0x003, 0x2DB, 0x005
UNDER = [((0, 3, 2, 5), GRASS), ((28, 4, 43, 7), SAND), ((28, 23, 32, 25), GRASS), ((42, 17, 56, 19), PAVING), ((55, 17, 56, 19), SAND), ((51, 19, 55, 22), SAND), ((43, 10, 46, 15), PAVING)]


def mark(number, *masks):
    if number == NUMBER:
        for x0, y0, x1, y1 in AREA:
            for m in masks:
                m[y0:y1, x0:x1] = True


def grass(number, pick, marked):
    """What the ground is like where all this stood in the picture."""
    if number == NUMBER:
        for (x0, y0, x1, y1), block in UNDER:
            part = np.s_[y0:y1, x0:x1]
            pick[part] = np.where(marked[part], block, pick[part])


def build(place, pad, town):
    if place.number != NUMBER or place.room or not place.own[4 + pad, 30 + pad]:
        return []
    kit = Kit(place)
    low = lambda x, z: float(place.hills._at(np.array(int(x)), np.array(int(z)), np.float64(x), np.float64(z)))

    def stake(x, z, k):
        """Eight sided, dressed with one of the three stakes of a square."""
        r, y = THICK, low(x, z)
        a = (np.arange(9) - .5) * np.pi / 4
        p = lambda j, h: (x + r * np.sin(a[j]), y + h, z + r * np.cos(a[j]))
        left = 30 + (8 * (k % 3) + 1) / 24
        for h1, h0, v0, v1 in ((HIGH, .92, 4.32, 4.98), (.92, 0, 5.02, 5.92)):
            for j in range(8):
                u0, u1 = (left + (j % 4 + e) * 1.5 / 24 for e in (0, 1))
                kit.face((p(j, h1), p(j, h0), p(j + 1, h0), p(j + 1, h1)), ((u0, v0), (u0, v1), (u1, v1), (u1, v0)))

    def beam(x0, z0, x1, z1):
        """The beam on top, a square at a time."""
        w, side = .15, (30.5, 4.2)
        away = z1 > z0
        n = max(1, round(max(x1 - x0, z1 - z0)))
        for i in range(n):
            a, b = i / n, (i + 1) / n
            if away:
                l, r, t, d = x0 - w, x0 + w, z0 + (z1 - z0) * a, z0 + (z1 - z0) * b
                art = (28.36, 10.02, 28.64, 10.98)
            else:
                l, r, t, d = x0 + (x1 - x0) * a, x0 + (x1 - x0) * b, z0 - w, z0 + w
                art = (30.02, 4.05, 30.98, 4.28)
            y = [low(u, v) + HIGH for u, v in ((l, t), (l, d), (r, d), (r, t))]
            c = [(l, y[0], t), (l, y[1], d), (r, y[2], d), (r, y[3], t)]
            top = [(q[0], q[1] + .11, q[2]) for q in c]
            kit.panel(top, art)
            for e in range(4):
                f = (e + 1) % 4
                kit.face((top[e], c[e], c[f], top[f]), side)

    seen = set()
    for (x0, z0), (x1, z1) in LINES:
        n = round(max(x1 - x0, z1 - z0) / STEP)
        for i in range(n + 1):
            x, z = x0 + (x1 - x0) * i / n, z0 + (z1 - z0) * i / n
            if (round(x, 1), round(z, 1)) not in seen:
                seen.add((round(x, 1), round(z, 1)))
                stake(x, z, i)
        beam(x0, z0, x1, z1)
    x, y = DOOR
    if int(town.a[y, x]) & 0x3FF == SHUT:
        z, wood = GATE, (x + .5, y + .14)
        h = HIGH + .11
        g = low(x + 1, z)
        kit.box(x, x + 2, g, g + h, z - .1, z + .1, (x + .04, y + .06, x + 1.96, y + .28), (x + .03, y + .42, x + 1.97, y + 1.97), wood)
        kit.panel([(x + 2, g + h, z - .11), (x + 2, g, z - .11), (x, g, z - .11), (x, g + h, z - .11)], (x + .03, y + .42, x + 1.97, y + 1.97))
    for l, r, z, h, (t0, t1), (f0, f1) in BOARDS:
        side = (l + .3, (f0 + f1) / 2)
        g = low((l + r) / 2, z - .4)
        kit.box(l, r, g, g + h, z - .86, z, (l, t0, r, t1), (l, f0, r, f1), side)
    for x, z, z1, h in LOGS:
        r, g = .15, low(x, z)
        a = np.arange(9) * np.pi / 4
        for j in range(8):
            p = lambda q, c, y: (x + r * np.sin(a[q]), g + y + r * .4 * np.cos(a[q]), c + r * np.cos(a[q]))
            u0, u1 = (54.36 + (j % 4 + e) * .065 for e in (0, 1))
            kit.face((p(j, z1, h), p(j, z, 0), p(j + 1, z, 0), p(j + 1, z1, h)), ((u0, 19.05), (u0, 19.92), (u1, 19.92), (u1, 19.05)))
            kit.face(((x, g + h + .02, z1), p(j, z1, h), p(j + 1, z1, h), (x + .001, g + h + .02, z1)), (54.5, 18.08))
    return kit.out
