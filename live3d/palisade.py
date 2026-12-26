"""The palisade round the village of Pao on the overworld (map 19): rows of pointed stakes on three sides, braced from the inside, with a
gate in the west. Where the stakes stand and how they are painted is the game's; how high they are is made up. The game takes stakes out
of the picture when it opens the gate, so every square is compared with the picture of the map in play."""
import numpy as np

from changer import Kit
from overland import AT, GRASS, PLAIN

SQ, MAP = 24, 19
# squares, and the part of each that is stakes, in dots: left, top, right, bottom
NORTH = {(27, 25): (8, 0, 24, 24), (28, 25): (0, 0, 24, 24), (29, 25): (0, 0, 8, 24)}
SOUTH = {(x, 30): (0, 0, 24, 24) for x in range(25, 29)}
WEST = {(25, y): (8, 1 if y == 26 else 0, 16, 24) for y in range(26, 30)}
WOOD = (26, 30)                                           # the square whose drawing dresses all the stakes: three of them, eight dots wide
TAKEN = {**NORTH, **SOUTH, **{q: (8, 0, 40, 24) for q in WEST}}                           # what makes way on the ground: the poles and posts too
HIGH, TIP, THICK = 0.86, 0.16, 0.35


def standing(land):
    """The squares where the game shows stakes now."""
    pic, out = land.pics[MAP], []
    for q in (*NORTH, *SOUTH, *WEST):
        l, t, r, d = {**NORTH, **SOUTH, **WEST}[q]
        a = pic[q[1] * SQ + t : q[1] * SQ + d, q[0] * SQ + l : q[0] * SQ + r]
        if (np.isin(a, land.stakes)).mean() > 0.4:
            out.append(q)
    return out


def here(land, tract):
    """The same squares as seen from one tile of the land, with those just beyond its edges."""
    dx, dy = AT[MAP][0] - tract.at[0], AT[MAP][1] - tract.at[1]
    return [((x, y), (x + dx, y + dy)) for x, y in standing(land) if -2 <= x + dx < tract.w + 2 and -2 <= y + dy < tract.h + 2]


def wood(land):
    x, y = WOOD
    return land.first[y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]


def build(tract, spots, ours, at):
    """`at` is where the drawing of the stakes is kept in the picture of the tile, in squares."""
    kit = Kit(tract)
    u, v = at
    dot = 1 / SQ
    bark, light, dark = (u + 3 * dot, v + 8 * dot), (u + 3 * dot, v + 1.5 * dot), (u + 5.5 * dot, v + 18 * dot)

    def stake(x, z, k):
        """One stake, eight sided, its front drawn as the game draws it all the way round."""
        r, n = THICK / 2, 8
        a = (np.arange(n + 1) - .5) * 2 * np.pi / n
        p = lambda j, h, s=1: (x + s * r * np.sin(a[j]), h, z + s * r * np.cos(a[j]))
        art = u + (8 * k + 1.2) * dot
        for j in range(n):
            q = j % 4                                     # half way round the drawing begins again
            l, m = art + q * 1.4 * dot, art + (q + 1) * 1.4 * dot
            kit.face((p(j, HIGH - TIP), p(j, -.1), p(j + 1, -.1), p(j + 1, HIGH - TIP)), ((l, v + 4 * dot), (l, v + 23 * dot), (m, v + 23 * dot), (m, v + 4 * dot)))
            kit.face(((x, HIGH, z), p(j, HIGH - TIP), p(j + 1, HIGH - TIP), (x + .001, HIGH, z)), light)

    for (x0, y0), (x, y) in spots:
        if not ours((x, y)):
            continue
        l, t, r, d = {**NORTH, **SOUTH, **WEST}[x0, y0]
        if (x0, y0) in WEST:
            for k in range(3):
                z = y + (8 * k + 4) * dot
                stake(x + 12 * dot, z, k)
                a, b = (x + 14 * dot, .62, z), (x + 21 * dot, 0, z + 5 * dot)                       # the slanting poles on the inside
                kit.tube([a, b], .035, 5, lambda up: bark)
            # a post on the inside of every square
            kit.box(x + 1 + 6 * dot, x + 1 + 9 * dot, 0, .3, y + 12 * dot, y + 15 * dot, light, bark, dark)
        else:
            for k in range(l // 8, r // 8):
                stake(x + (8 * k + 4) * dot, y + 12 * dot, k)
    return kit.out
