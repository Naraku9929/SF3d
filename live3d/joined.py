"""Which of the game's maps are really one place, and how they fit together.

The console could only hold one map at a time, so a town and its castle are separate maps with a load between them.
Where the teleport table (table_MapTeleports, sf1-03) joins two maps by a row of squares at one fixed offset, they are
laid out here in one shared world: a map's square (x, y) is world square (x + ox, y + oy).
"""
import numpy as np
import quarry
from town import Town

# Guardiana castle, town, ruined town: the road (17..19, 34..36) of one is (25..27, 5..6) of the other, square for square.
# Laid out like that the church would stand in the castle's grounds, so the town is four rows further south and the road that much longer.
# Alterone and its castle: the town only draws a small picture of the castle's front. The real one is twice as wide, so
# it stands behind a wider moat, and the drawbridge (21..22, 5..6) = (17..19, 28..29) is ten squares longer.
# The quarry lies where the road out of Bustoke leads east, on the same mountain (the user's wish; the game has the overworld in between).
GROUPS = [{0: (0, 0), 2: (-8, 33), 3: (-8, 33)}, {4: (0, 0), 5: (3.5, -33)}, {7: (0, 0), 28: quarry.AT}]
SEAM = {0: (16, 33, 21, 38), 2: (24, 4, 29, 8), 3: (24, 4, 29, 8), 4: (20, 4, 24, 8), 5: (16, 27, 21, 31)}  # where one walks over
RUINED = 0x9C5A                                      # bit 7: the game loads map 3 where the table says 2 (sub_12D74)
ISLANDS = {0: [(36, 0, 64, 49), (0, 35, 12, 49)], 2: [(45, 0, 59, 13)], 3: [(45, 0, 59, 13)], 4: [(47, 0, 72, 48)], 5: [(36, 0, 70, 35)]}  # rooms drawn beside the real map
FILL = {0: 0x8004, 2: 0x8004, 3: 0x8004, 4: 0x8036, 5: 0x804A}  # forest or sea, as drawn along the edge of each map


def group(number):
    return next((g for g in GROUPS if number in g), None)


def offset(number):
    g = group(number)
    return g[number] if g else (0, 0)


def island(number, x, y):
    """Is this square in one of the separate rooms rather than on the real map?"""
    return any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in ISLANDS.get(number, ()))


def neighbours(number, ram):
    g = group(number)
    if not g:
        return []
    ruined = bool(ram[RUINED] & 0x80)
    return [k for k in g if k != number and not (k in (2, 3) and (number in (2, 3) or (k == 3) != ruined))]


def crossing(number, at, new):
    """Has the game just moved Max over to the map next door? -> how far that is in the world (x, z), or None."""
    g, inside = group(number), lambda k, p: k in SEAM and SEAM[k][0] <= p[0] < SEAM[k][2] and SEAM[k][1] <= p[1] < SEAM[k][3]
    if not g or not inside(number, at) or np.abs(np.subtract(new, at)).max() <= 1.01:
        return None
    k = next((k for k in g if g[k] != g[number] and inside(k, new)), None)
    return None if k is None else np.add(new, g[k]) - np.add(at, g[number])


def outdoors(t):
    """The map with its separate rooms replaced by the ground that surrounds it."""
    import bigtop
    import figures
    import storeys
    a, b = t.a.copy(), t.b.copy()
    figures.clear(t.number, a, b)
    if t.number not in ISLANDS:
        for x0, y0, x1, y1 in [*storeys.ASIDE.get(t.number, ()), *(q[0] for q in storeys.ROOMS.get(t.number, ())), *(storeys.FIELDS.get(t.number, ()) if t.open else ())]:
            a[y0:y1, x0:x1], b[y0:y1, x0:x1] = storeys.FILL.get(t.number, t.a[max(0, y0 - 1), x0] if t.number in storeys.FIELDS else t.a[y0, x0] | 0x8000), 0
    for x0, y0, x1, y1, block in storeys.PATCH.get(t.number, ()):
        a[y0:y1, x0:x1], b[y0:y1, x0:x1] = block, 0
    for x0, y0, x1, y1 in ISLANDS.get(t.number, ()):
        a[y0:y1, x0:x1], b[y0:y1, x0:x1] = FILL[t.number], 0
    if t.number == bigtop.NUMBER:                         # the tent is kept out at sea until the game puts it up
        x0, y0, x1, y1 = bigtop.STORE
        a[y0:y1, x0:x1], b[y0:y1, x0:x1] = 0x804A, 0
    if t.number == 4:  # the drawn castle front makes way for the real castle: moat and drawbridge
        a[0:8, 14:30], b[0:8, 14:30] = 0x804A, 0
        a[0:8, 21], a[0:8, 22] = 0x2D2, 0x2D3
    return Town(t.number, t.width, t.height, a, b, t.roof, t.people, t.vram, t.ram, open=t.open)


def share(number, current, x, y):
    """Which squares each map draws -> (ground, walls). No spot is drawn by both, so nothing changes as Max walks over."""
    if number in (7, 28):
        own = quarry.inside(x, y) if number == 28 else ~quarry.inside(x - quarry.AT[0], y - quarry.AT[1])
        return own, own
    if number in (4, 5):
        # one row of the castle's own bridge reaches over to where the town's begins
        own = (y >= 0) | (y == -1) & ((x < 20) | (x > 23)) if number == 4 else (y <= 31) | (y == 32) & (x >= 16) & (x <= 20)
        return own, own
    own = y <= 32 if number == 0 else y >= 0              # the castle's grounds end where the town's first row begins
    return own, own
