"""The niche behind the priest in the churches of Uranbatol, the waterfall village and Rudo: a wall at its back with the holy sign on it.
The game draws the sign on a square that looks like the top of the wall, or as part of the floor below it."""
import numpy as np

# map -> the square with the top of the niche, the sign in the drawing, the picture of the wall round it (None: the same as in the room)
SIGNS = {29: ((38, 11), (38.17, 11.0, 38.87, 11.72), (38.1, 11.9)), 33: ((26, 22), (26.04, 22.62, 26.96, 23.54), None), 30: ((30, 9), (30.04, 9.62, 30.96, 10.54), None)}
OPEN = {29: (38, 11)}                                     # drawn as the top of the wall, but the wall of the niche is here
LOW, SIZE = .78, .8


BLUE, DESK = {30: (30, 10)}, {33: (26, 24), 30: (30, 11)}   # the blue of the sign is no water; the desk is no part of the wall


def mark(number, grey, kind, wall, low):
    for spots, what in ((OPEN, wall), (BLUE, wall), (DESK, low)):
        if number in spots:
            x, y = spots[number]
            grey[y, x], kind[y, x] = False, what


def build(place, pad):
    if place.number not in SIGNS or place.room:
        return []
    (x, y), (l, t, r, d), plain = SIGNS[place.number]
    y -= place.number in OPEN                             # the wall over the niche
    j, i = y + pad, x + pad
    if not place.own[j, i] or place.cover[j, i] or not place.raised[j, i]:
        return []
    z, top, out = float(place.Z1[j, i]), float(place.tall[j, i]), []

    def sheet(x0, x1, y0, y1, z, art):
        p = np.array([[(x0, y1, z), (x0, y0, z), (x1, y0, z), (x1, y1, z)]], np.float32)
        a, b, c, e = art
        out.append(place._facing(p, np.array([[place.uv(np.float32(u), np.float32(v)) for u, v in ((a, b), (a, e), (c, e), (c, b))]], np.float32)))

    w = 2.0 * place.w
    sheet(x, x + 1, 0, top, z + .01, (w + .02, 8.01, w + .98, 9.89) if plain is None else (*plain, plain[0] + .01, plain[1] + .01))
    s = SIZE / 2
    sheet(x + .5 - s, x + .5 + s, LOW, LOW + SIZE, z + .03, (l, t, r, d))
    return out
