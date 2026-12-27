"""What the story changes in a map for good. The game does it by copying squares from a spare corner of the map (sub_13248 in SF1DISASM,
which looks at the event flags each time a map is loaded). Most of these are small, such as a door that stands open, and need nothing
special. Three change the whole place, so much that it is built anew: the meadow of the caravans once they have left (9), the hall whose
altar has become a cave (31), and the lake that has run dry around the shrine (32)."""
import numpy as np

from changer import Kit

# map: a square, and the block that lies there once it has happened
TOLD = {9: (12, 20, 0x101), 31: (2, 21, 0x3A8), 32: (15, 46, 0x003)}
SPARE = {32: (51, 0, 72, 41, (49, 10))}                   # spare drawings that would be seen as islands of their own; open sea to put there

HIDDEN = 9, {(7, 1): 0x294, (8, 1): 0x295, (7, 2): 0x297, (8, 2): 0x296}               # a hanging in the cliff, seen only from the house whose roof is off
# doorways in a cliff of stone (levels.py makes the hollow): map: squares; the block that shows a shut door
DOORS = {36: ((15, 16), (15, 37), (16, 37))}
SHUT, DARK = 0x309, (11.646, 41.063)                        # and a black spot of the drawing


def doors(place, pad, town):
    if place.number not in DOORS or place.room:
        return []
    kit = Kit(place)
    for x, y in DOORS[place.number]:
        if place.own[y + pad, x + pad]:
            low = float(place.hills._at(np.array(x), np.array(y + 1), np.float64(x + .5), np.float64(y + 1.5)))
            shut = int(town.a[y, x]) & 0x3FF == SHUT
            art = [(x + .02, y + .02), (x + .02, y + .98), (x + .98, y + .98), (x + .98, y + .02)]
            kit.face([(x, low + 1.9, y + 1.012), (x, low, y + 1.012), (x + 1, low, y + 1.012), (x + 1, low + 1.9, y + 1.012)], art if shut else DARK)
    return kit.out


# drawings the game copies over a place one after the other: map: where Max stands then, first drawing, how many, to where, size
STEPS = {5: ((13, 16), (37, 30), 7, (10, 15), (1, 4))}


def coming(number, a, b, x, y, a0, b0):
    """a0, b0: the whole map as the game has it, with the drawings. The states of a map that follow this one while something in it moves, when Max is near what sets it off."""
    if number not in STEPS:
        return
    (px, py), (u, v), count, (l, t), (w, h) = STEPS[number]
    if abs(x - px) + abs(y - py) > 6:
        return
    to = slice(t, t + h), slice(l, l + w)
    at = lambda i: (slice(v, v + h), slice(u + i * w, u + i * w + w))
    now = [i for i in range(count) if (a[to] == a0[at(i)]).all()]
    for i in range(now[0] + 1 if now else 0, count):
        a, b = a.copy(), b.copy()
        a[to], b[to] = a0[at(i)], b0[at(i)]
        yield a, b


# map: left, top, width, height of the squares the game copies something to as the story goes on, where something else is built then (from sub_13248)
COPIES = {4: [(63, 5, 1, 1)], 5: [(62, 21, 1, 1), (63, 23, 1, 1)], 6: [(36, 34, 1, 1), (21, 36, 10, 10)],
          9: [(7, 15, 42, 19), (26, 8, 7, 5)], 16: [(27, 24, 3, 2), (10, 15, 3, 2), (7, 36, 2, 2)], 29: [(46, 17, 2, 2), (67, 7, 3, 2), (47, 33, 1, 1), (70, 33, 1, 1)],
          31: [(10, 21, 1, 1), (0, 19, 5, 4), (39, 16, 2, 2)], 32: [(5, 36, 21, 20)], 33: [(40, 14, 10, 9)], 34: [(32, 14, 1, 1), (12, 14, 7, 5)], 36: [(15, 37, 2, 1)],
          37: [(3, 42, 1, 1)]}


def state(number, a):
    """What lies on those squares: a place that was built with something else there must be built anew."""
    return site(number, a), *((a[y:y + h, x:x + w] & 0x3FF).tobytes() for x, y, w, h in COPIES.get(number, ()))


def site(number, a):
    """The number of the map, or minus that once the story has changed it: the key for what is built there by hand."""
    if number in TOLD:
        x, y, block = TOLD[number]
        if int(a[y, x]) & 0x3FF == block:
            return -number
    return number


def tidy(town):
    """The map without its spare drawings."""
    from dataclasses import replace
    if town.number == HIDDEN[0]:                          # its "roof" is a drawing of the cliff it lies in
        a = town.a.copy()
        for (x, y), block in HIDDEN[1].items():
            a[y, x] = 0x8000 | block if town.open or town.roof & 0x7000 != 0x6000 else a[y, x] & 0x8FFF
        return replace(town, a=a)
    if town.number not in SPARE:
        return town
    x0, y0, x1, y1, (u, v) = SPARE[town.number]
    a, b = town.a.copy(), town.b.copy()
    a[y0:y1, x0:x1], b[y0:y1, x0:x1] = a[v, u], b[v, u]
    return replace(town, a=a, b=b)


# the shrine on the bed of the lake: a wall in the shape of a horseshoe, its top drawn blue, its front black and cracked
SHRINE = (17, 43, 22, 50)                                 # left, top, right, bottom of its drawing
FRONT, HIGH, CELL = 32.42 - 27, 1.7, 1 / 12               # where the drawing of its front begins; its height; how fine it is cut out
SEA, BLUE = 32, (1, 11, 12)
PATTERN = (1.5, 2.7, 3.5, 4.2)                           # what is drawn on its floor, seen from its left upper corner


def mark(site_, *masks):
    if site_ == -SEA:
        x0, y0, x1, y1 = SHRINE
        for m in masks:
            m[y0:y1, x0:x1] = True


def grass(site_, pick):
    """What lies under it."""
    if site_ == -SEA:
        x0, y0, x1, y1 = SHRINE
        pick[y0:y1, x0:x1] = 3                            # plain sand


def build(place, pad, art):
    """art: the map as drawn, in colour numbers."""
    x0, y0, x1, y1 = SHRINE
    if place.site != -SEA or place.room or not place.own[y0 + pad, x0 + pad]:
        return []
    kit, n = Kit(place), round(1 / CELL)
    q = 24 // n
    part = art[y0 * 24 : y1 * 24, x0 * 24 : x1 * 24]
    blue = np.isin(part, BLUE).reshape(part.shape[0] // q, q, part.shape[1] // q, q).mean((1, 3)) >= .5
    blue[int(FRONT * n):] = False
    l, t, r, d = (int(v * n) for v in PATTERN)
    blue[t:d, l:r] = False
    near = lambda m, all_: (np.logical_and if all_ else np.logical_or).reduce([np.roll(m, (u, v), (0, 1)) for u in (-1, 0, 1) for v in (-1, 0, 1)])
    blue &= near(near(np.pad(blue, 2, "edge"), True), False)[2:-2, 2:-2]     # not the thin lines on the wall inside
    low = float(place.hills._at(np.array(x0 - 1), np.array(y1 - 1), np.float64(x0 - .5), np.float64(y1 - .5)))
    top, fall = low + HIGH, (y1 - y0) - FRONT             # the front is drawn below the top: so far south stands what is under it
    at = lambda i, j: (x0 + i * CELL, y0 + j * CELL + fall)
    side = (x0 + .5, y0 + 2.5)
    pad_ = np.pad(blue, 1)
    for j, i in np.argwhere(blue):
        if i and blue[j, i - 1]:
            continue
        e = i
        while e < blue.shape[1] and blue[j, e]:
            e += 1
        for a in range(i, e, n):                          # the top, in strips
            c = min(e, a + n)
            (l, t), (r, d) = at(a, j), at(c, j + 1)
            kit.face([(l, top, t), (l, top, d), (r, top, d), (r, top, t)], [(l, t - fall), (l, d - fall), (r, d - fall), (r, t - fall)])
    for j, i in np.argwhere(blue):
        (l, t), (r, d) = at(i, j), at(i + 1, j + 1)
        last = j > int(FRONT * n) - 6
        if not pad_[j + 2, i + 1]:
            pic = [(l, y0 + FRONT + .02), (l, y1 - .03), (r, y1 - .03), (r, y0 + FRONT + .02)] if last else side
            kit.face([(l, top, d), (l, low, d), (r, low, d), (r, top, d)], pic)
        if not pad_[j, i + 1]:
            kit.face([(r, top, t), (r, low, t), (l, low, t), (l, top, t)], side)
        if not pad_[j + 1, i]:
            kit.face([(l, top, t), (l, low, t), (l, low, d), (l, top, d)], side)
        if not pad_[j + 1, i + 2]:
            kit.face([(r, top, d), (r, low, d), (r, low, t), (r, top, t)], side)
    # the pattern on the floor
    l, t, r, d = x0 + 1.55, y0 + 2.75, x0 + 3.45, y0 + 4.1
    kit.face([(l, low + .015, t + .5), (l, low + .015, d + .5), (r, low + .015, d + .5), (r, low + .015, t + .5)], [(l, t), (l, d), (r, d), (r, t)])
    return [np.asarray(v, np.float32) * np.float32([1, 1, 1, .8, .8, .8, 1, 1]) for v in kit.out]         # shorter normals: not under water
