"""The chamber of water under the school of Manarina (map 13), and the wall with the eye that parts before it. The game swaps the
pictures of the wall three times while it opens; from those in its memory one sees how far it is. Here the wall is two slabs that slide
into the walls beside them, each with half of the eye. Behind them lies one basin of water, with a walkway of bricks between low walls.
Places are in squares of the map and taken from the drawing; the heights are made up."""
import numpy as np

from changer import Kit

PLACE, SQ, AWAY = (13, 2), 24, 2000                       # map and room (storeys.py); see laboratory.py
SEEN = {(42, 0x239): 2, (42, 0x23E): 3, (43, 0x235): 1}   # column and picture in the top row of the wall: how far it is open
SLIDE = (0.0, 0.2, 0.85, 1.5)                             # and how far each half has moved then
SHUT = {(42, 10): 0x181, (43, 10): 0x181, (44, 10): 0x181, (42, 11): 0x236, (43, 11): 0x2E4, (44, 11): 0x236, (42, 12): 0x034, (43, 12): 0x2EF, (44, 12): 0x034}
OPEN = {(41, 10): 0x8181, (41, 11): 0x8236, (41, 12): 0x8034, (45, 10): 0x8181, (45, 11): 0x8237, (45, 12): 0x8157, (42, 10): 0x823E, (43, 10): 0x002A,
        (44, 10): 0x804A, (42, 11): 0x8243, (43, 11): 0x002A, (44, 11): 0x804B, (42, 12): 0x82E6, (43, 12): 0x002A, (44, 12): 0x82E7}                    # all the slabs hide
PIECES = {(13, x + AWAY, y): n for (x, y), n in SHUT.items()}
ROWS = {5: (42, 45), 6: (41, 46), **{y: (40, 47) for y in range(7, 12)}, 12: (42, 45)}                       # the basin: first and last column of each row
PATH, BACK, FACE = 43, 11.333, 12.917                     # the column of the walkway; the back and the front of the wall that parts
LEVEL, BED, SILL, RAIL = -0.35, -0.85, 12.65, 0.3         # heights of water and bed; where the basin ends; height of the low walls


def cells():
    return [(x, y) for y, (a, b) in ROWS.items() for x in range(a, b) if x != PATH or y < 7]


def parted(a):
    """How far the wall is open: 0 to 3."""
    return max([k for (x, n), k in SEEN.items() if a[10, x] & 0x3FF == n], default=0)


def marked(a):
    """The map without that wall: the slabs are built apart."""
    for (x, y), n in OPEN.items():
        a[y, x] = n
    return a


def mark(m):
    for x, y in cells():
        if y < 10 or 41 < x < 45:                         # further on lies the foot of the wall that stands there
            m[y, x] = True


def levels(place, pad):
    for x, y in cells():
        place.hole[y + pad, x + pad] = True


def dry(place, pad):
    """No banks of earth here: the basin has sides of its own."""
    place.wet[(3 + pad) * SQ : (13 + pad) * SQ, (39 + pad) * SQ : (48 + pad) * SQ] = False


def water(place, pad):
    m = np.zeros((place.H, place.W), bool)
    for x, y in cells():
        m[y + pad, x + pad] = True
    place.own, place.keep = place.own | m, place.keep | m
    place.low[m] = LEVEL + 0.25 + place.lift[8 + pad, PATH + pad]
    return np.where(np.repeat(np.repeat(m, 4, 0), 4, 1), 1.0, place.bank)


def build(place, how):
    """how: how far the wall is open, 0 to 3."""
    basin, C, base = Kit(place), set(cells()), float(place.lift[20, PATH + 12])     # the chamber lies higher than the cave before it
    grey, dark, white, stone, shade = (41.5, 10.3), (42.76, 8.0), (42.9, 8.2), (42.5, 4.3), (42.85, 9.2)

    def shown(kit, p, t, n):
        """A face that looks the way of n."""
        p = [np.array(q, float) for q in p]
        kit.face(p if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) > 0 else p[::-1], t)
    # its bed and its sides
    for x, y in C:
        end = SILL if y == 12 else y + 1
        shown(basin, ((x, BED, y), (x, BED, end), (x + 1, BED, end), (x + 1, BED, y)), stone, (0, 1, 0))
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if (x + dx, y + dy) not in C:
                a, b = ((x, y), (x + 1, y)) if dy < 0 else ((x, end), (x + 1, end)) if dy else ((x, y), (x, end)) if dx < 0 else ((x + 1, y), (x + 1, end))
                shown(basin, ((a[0], 0, a[1]), (a[0], BED, a[1]), (b[0], BED, b[1]), (b[0], 0, b[1])), shade if dx and x + dx == PATH else stone, (-dx, 0, -dy))
    # the stone edge before the hall
    gap = SLIDE[how]
    for x, a, b in ((42, 42, max(42, 43.5 - gap)), (42, max(42, 43.5 - gap), 43), (44, 44, min(45, 43.5 + gap)), (44, min(45, 43.5 + gap), 45)):
        a, b = max(a, x), min(b, x + 1)
        if b - a > 0.01:                                  # under the wall its bricks go on
            bare = gap > .5 and (b == 43 if x == 42 else a == 44)
            z = SILL if bare else FACE - .05
            basin.panel(((a, 0, z), (a, 0, 13), (b, 0, 13), (b, 0, z)), (a, SILL + .02, b, 13) if bare else (43.02, 12.87, 43.02 + (b - a) * .96, 13))
    # the low walls round the end of the walkway
    basin.box(42.67, 44.33, BED, RAIL, 7.02, 7.36, grey, stone, shade)
    for x0, x1 in ((42.67, 43.0), (44.0, 44.33)):
        basin.box(x0, x1, BED, RAIL, 7.36, 9.3, grey, stone, shade)
        inner = x1 if x0 < 43 else x0
        a, b = sorted((inner, inner + (-.09 if x0 < 43 else .09)))
        for l, r, t in ((a, b, white), *(((a - .05, a, dark),) if x0 < 43 else ((b, b + .05, dark),))):
            basin.face(((l, RAIL + .004, 7.27), (l, RAIL + .004, 9.3), (r, RAIL + .004, 9.3), (r, RAIL + .004, 7.27)), t)
    basin.face(((42.91, RAIL + .004, 7.27), (42.91, RAIL + .004, 7.36), (44.09, RAIL + .004, 7.36), (44.09, RAIL + .004, 7.27)), white)
    for q in basin.out:                                   # what is above the bed is not lit as if under water
        q[q[:, 4] < 0.9, 3:6] *= 0.5
    # the two halves of the wall
    kit, d, high = Kit(place, lambda x, y: place.kept_at(place.kept[x + AWAY, y]) if (x + AWAY, y) in place.kept else (x, y)), SLIDE[how], float(place.tall[23, 53]) - base
    for side in (-1, 1):
        l, r = (42.0, 43.5 - d) if side < 0 else (43.5 + d, 45.0)
        u, v = (42 + d, 43.5) if side < 0 else (43.5, 45 - d)                          # that part of the drawing
        if r - l > 0.01:
            kit.panel(((l, high, BACK), (l, high, FACE), (r, high, FACE), (r, high, BACK)), (u, 10.0, v, 11.5))
            kit.panel(((l, high, FACE), (l, high - .1, FACE), (r, high - .1, FACE), (r, high, FACE)), (u, 11.5, v, 11.66))           # its edge
            kit.panel(((l, high - .1, FACE), (l, 0, FACE), (r, 0, FACE), (r, high - .1, FACE)), (u, 11.67, v, 13.0))
            shown(kit, ((l, high, BACK), (l, BED, BACK), (r, BED, BACK), (r, high, BACK)), stone, (0, 0, -1))
            e = r if side < 0 else l
            shown(kit, ((e, high, BACK), (e, BED, BACK), (e, BED, FACE), (e, high, FACE)), stone, (-side, 0, 0))
        out = (43 - d, min(43.5 - d, 42.0)) if side < 0 else (max(43.5 + d, 45.0), 44 + d)                 # its eye, where it is beside the opening
        if out[1] - out[0] > 0.01:
            a = 43.0 if side < 0 else 44 - (out[1] - out[0])
            kit.panel(((out[0], high - .1, FACE + .006), (out[0], 0, FACE + .006), (out[1], 0, FACE + .006), (out[1], high - .1, FACE + .006)), (a, 11.67, a + out[1] - out[0], 13.0))
        if d:                                             # the light edge round the top of a wall
            e = 43.5 + side * d
            for a, b, t in ((0, .04, dark), (.04, .12, white), (.12, .2, dark)):
                a, b = sorted((e + side * a, e + side * b))
                kit.face(((a, high + .006, BACK), (a, high + .006, FACE), (b, high + .006, FACE), (b, high + .006, BACK)), t)
    for q in basin.out + kit.out:
        q[:, 1] += base
    return basin.out + kit.out
