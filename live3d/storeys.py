"""Rooms the game draws beside a map, put back where they belong: on top of, below or behind the place one enters them from.

The console kept every upper floor, cellar and tower room of a town on empty squares of the same map. The game's table of
teleports (table_MapTeleports, sf1-03) says which staircase or door leads where. A staircase stands on the same spot on both
floors, so each room here is hung on the room below, above or before it by that one square.
"""
import hillside
import levels
import joined
import stairs

UP, DOWN, DOOR = 1, -1, 0
# (left, top, right, bottom of the room on its map), the room one comes from (0: the place itself), the square there, the square here, which way
ROOMS = {
    0: [((2, 37, 9, 45), 0, (29, 6), (6, 43), DOOR), ((53, 15, 59, 23), 1, (6, 40), (57, 18), UP), ((53, 24, 59, 32), 2, (54, 18), (54, 27), UP),
        ((53, 34, 59, 42), 3, (57, 27), (57, 37), UP), ((49, 2, 57, 11), 1, (3, 40), (53, 5), DOWN), ((39, 24, 50, 38), 0, (18, 11), (44, 33), UP),
        ((40, 2, 46, 18), 0, (6, 9), (42, 16), DOOR)],
    2: [((48, 2, 56, 10), 0, (14, 23), (53, 5), DOWN)],
    4: [((50, 42, 72, 48), 0, (9, 32), (52, 46), DOWN), ((61, 2, 66, 41), 1, (70, 46), (63, 38), DOWN), ((50, 2, 59, 11), 0, (19, 35), (56, 5), DOWN),
        ((50, 13, 59, 22), 0, (37, 5), (56, 16), DOWN)],
    5: [((55, 2, 70, 26), 0, (27, 5), (64, 5), DOWN), ((40, 2, 56, 16), 0, (5, 13), (42, 13), DOWN), ((45, 17, 53, 35), 0, (10, 16), (49, 33), DOOR)],
    6: [((46, 2, 54, 12), 0, (18, 38), (51, 5), UP), ((46, 14, 55, 24), 0, (33, 15), (51, 17), UP), ((46, 26, 55, 36), 0, (24, 6), (53, 29), UP)],
    7: [((53, 24, 59, 44), 0, (17, 6), (55, 43), DOOR), ((62, 28, 78, 43), 1, (56, 27), (69, 32), UP), ((46, 27, 51, 36), 0, (18, 19), (48, 34), DOOR),
        ((55, 12, 67, 23), 0, (13, 26), (58, 20), DOOR), ((69, 12, 78, 24), 0, (25, 25), (73, 22), DOOR), ((45, 15, 52, 24), 0, (6, 21), (48, 22), DOOR),
        ((55, 0, 64, 11), 0, (13, 31), (58, 8), DOOR), ((68, 2, 75, 10), 0, (32, 30), (71, 8), DOOR), ((42, 1, 51, 11), 0, (32, 30), (45, 9), DOOR)],
    8: [((27, 36, 34, 47), 0, (2, 32), (30, 39), DOWN), ((27, 2, 34, 10), 0, (4, 32), (31, 5), UP), ((27, 11, 34, 19), 2, (30, 5), (30, 14), UP),
        ((27, 19, 34, 33), 3, (29, 14), (29, 25), UP)],
    13: [((51, 2, 56, 10), 0, (7, 6), (53, 7), DOWN), ((38, 2, 49, 27), 1, (53, 5), (43, 25), DOWN), ((51, 15, 58, 30), 0, (14, 10), (53, 28), DOWN),
         ((26, 37, 41, 58), 0, (17, 5), (38, 42), UP), ((43, 38, 55, 58), 0, (29, 8), (52, 45), UP), ((57, 38, 66, 48), 5, (49, 42), (63, 42), UP),
         ((57, 49, 64, 58), 6, (62, 42), (61, 52), UP), ((0, 37, 25, 58), 7, (60, 52), (17, 40), UP)],
    14: [((54, 1, 62, 10), 0, (27, 6), (58, 7), DOOR), ((54, 14, 62, 22), 1, (56, 4), (56, 17), UP), ((54, 23, 62, 31), 2, (59, 18), (59, 27), UP),
         ((54, 33, 62, 41), 3, (56, 26), (56, 35), UP)],
    28: [((0, 30, 24, 42), 0, (10, 22), (7, 41), DOOR)],
    29: [((64, 2, 76, 22), 0, (31, 9), (68, 5), DOWN), ((78, 2, 89, 22), 0, (31, 9), (82, 5), DOWN), ((62, 27, 80, 35), 0, (36, 28), (67, 30), UP)],
    31: [((0, 2, 8, 14), 0, (25, 18), (1, 11), DOWN), ((0, 18, 6, 34), 0, (40, 14), (3, 31), DOWN), ((46, 44, 59, 54), 0, (16, 26), (48, 52), DOWN)],
    32: [((51, 42, 58, 49), 0, (30, 47), (55, 45), DOWN)],
    33: [((0, 39, 23, 55), 0, (22, 14), (2, 48), DOOR), ((25, 38, 34, 56), 1, (9, 44), (29, 54), DOWN), ((36, 43, 44, 53), 0, (13, 18), (40, 50), DOOR),
         ((41, 31, 49, 40), 3, (38, 46), (43, 34), UP)],
    34: [((0, 0, 26, 45), 0, (42, 3), (12, 40), DOWN), ((28, 39, 48, 64), 0, (42, 21), (42, 53), UP), ((48, 42, 55, 50), 0, (49, 15), (49, 47), UP),
         ((14, 48, 20, 56), 3, (52, 45), (18, 51), UP), ((4, 48, 10, 56), 4, (15, 53), (5, 53), UP)],
    41: [((3, 39, 10, 48), 0, (14, 10), (8, 45), DOWN)],
    36: [((34, 0, 46, 15), 0, (15, 16), (39, 13), DOOR), ((37, 20, 46, 35), 0, (15, 37), (41, 33), DOOR), ((36, 45, 49, 62), 0, (9, 53), (42, 60), DOOR)],
}
ROOMS[3] = ROOMS[2]
# what else is drawn beside the real place (left, top, right, bottom), and the block to lay there instead: forest, where that is what surrounds it
ASIDE = {17: [(14, 0, 16, 3)], 29: [(70, 31, 74, 36), (75, 37, 81, 40), (85, 23, 89, 28)], 31: [(0, 0, 10, 54), (16, 0, 18, 2), (56, 6, 60, 10)],
         7: [(42, 0, 78, 44)], 8: [(24, 0, 37, 51)], 13: [(35, 0, 68, 35), (0, 35, 68, 59)], 14: [(51, 0, 65, 45)], 41: [(0, 37, 29, 49)], 33: [(0, 36, 38, 38), (0, 38, 57, 56)], 36: [(33, 0, 52, 65)], 39: [(0, 32, 15, 40)], 43: [(0, 32, 16, 40)]}
FIELDS = {41: [(0, 37, 29, 49)]}    # the same, but only where the map is a battlefield
FILL = {17: 5, 39: 0x82D2, 43: 0x8364, 28: 0x8034, 29: 0x8004, 31: 0x8004, 8: 0x8036, 13: 0x8036, 14: 0x8036, 41: 0x0006}
WALLS = {(0, 4): 0.75, (14, 4): 0.75}                   # rooms with walls of another height: the open tops of the towers
TOPS = {0: 4, 7: hillside.HOUSE, 14: 4}                                    # a tower's top, which can be seen from outside; the rooms below it are inside the tower
SPIRES = {8: ((2, 3, 4), 0x1000)}                        # towers whose floors are all seen from outside, unless Max is under this roof, which they stand on
# open tower tops: the floor one can walk on (left, top, right, bottom), the outside of the wall round it, and the tower below, all in squares of the map
CROWNS = {(0, 4): ((54, 36, 58, 40), (52.7, 35.5, 59.3, 41.3), (53, 36.33, 59, 41)), (14, 4): ((56, 35, 60, 38), (54.7, 34.0, 61.3, 39.3), (55, 34.33, 61, 39))}
RAISED = {(13, 8): 2.6, (7, 2): hillside.ABOVE}                                 # higher than one plain floor up: the terraces above the roof of the school (terraces.py)
OUTSIDE = ((13, 8), (7, 2))                                    # up there the rooms below are under the roof
BURIED = {4: (1, 2), 41: (1,), 28: (1,), 7: (1, 3, 4, 5, 6, 7, 8, 9), 13: (2, 3), 34: (1,)}                # far below the ground, or wide: there the place above them is not shown at all
# corners of a map left black, and the block to lay there instead
PATCH = {14: [(38, 39, 51, 45, 0x8036)],                    # a lake with straight sides where the map has nothing
         37: [(0, 20, 4, 21, 0x8294)],                      # the fringe of a wall top, on a row of its own
         28: [(0, 5, 3, 6, 0x34)],                       # grass from the road of the village to the first ledge (see quarry.py)
         36: [(22, 47, 33, 49, 0x0315), (19, 49, 33, 55, 0x0315), (19, 55, 33, 65, 0x0002)]}
DARK = (11, 15, 16, 17, 26, 27, 34, 37, 38, 39, 42, 43)     # caves and halls: no sky round them
INSIDE = {0: (1, 2, 3, 4, 5), 7: (1, 2, 3, 4, 5, 6, 7, 8, 9), 14: (1, 2, 3, 4)}         # rooms of the tower: the top is not shown while Max is in one of them


def region(number, x, y):
    """Which room a square belongs to: 0 for the place itself, None for a separate room nobody has placed yet."""
    for i, ((x0, y0, x1, y1), *_) in enumerate(ROOMS.get(number, ()), 1):
        if x0 <= x < x1 and y0 <= y < y1:
            return i
    return None if number in joined.ISLANDS and joined.island(number, x, y) or number not in ROOMS and joined.group(number) is None else 0


def way(number, r):
    """Up, down or through a door."""
    _, _, there, _, d = ROOMS[number][r - 1]
    turned = stairs.TURNED.get(number, {}).get(there)
    return d if turned is None else UP if turned else DOWN


def high(number, r=0):
    from townview import HIGH
    return WALLS.get((number, r), HIGH.get(number, 1.9))


def offset(number, r):
    """Where a room hangs, as (x, height, z) from the place itself."""
    from townview import LIFTS
    if not r:
        return 0.0, 0.0, 0.0
    _, parent, (px, py), (x, y), _ = ROOMS[number][r - 1]
    ox, oy, oz = offset(number, parent)
    lift = 0.0
    if not parent and number == hillside.NUMBER:
        lift = hillside.CAVES[px, py]
    if not parent:
        lift += levels.height(number, px, py)
    if not parent and number in LIFTS:
        lift = LIFTS[number][0] * any(x0 <= px < x1 and y0 <= py < y1 for x0, y0, x1, y1 in LIFTS[number][1])
    d = way(number, r)
    return ox + px - x, oy + lift + (0.02 if d == DOOR else high(number, parent) + 0.02 if d == UP else -high(number, r) - 0.03) + RAISED.get((number, r), 0.0), oz + py - y


def path(number, r):
    """The rooms one goes through to get there, the place itself first."""
    out = [r]
    while out[0]:
        out.insert(0, ROOMS[number][out[0] - 1][1])
    return out


def shown(number, r):
    """What to draw along with a room: the rooms on the way there. In a tower that stands on the map its outside hides those."""
    if (number, r) in OUTSIDE:
        return [0]
    way_ = path(number, r)[:-1]
    if r in BURIED.get(number, ()):
        way_ = [q for q in way_ if q in BURIED[number]]
    return [q for q in way_ if not (q and r in INSIDE.get(number, ()) and way(number, r) == UP)]


def linked(number, x, y):
    """Is this a staircase to a room that has its place here?"""
    return any((q[2] == (x, y) and q[1] == region(number, x, y)) or q[3] == (x, y) for q in ROOMS.get(number, ()))


def dark(number, r):
    return number in DARK or r in BURIED.get(number, ())


def next_to(number, r):
    """The rooms one can get to from here."""
    out = [i for i, q in enumerate(ROOMS.get(number, ()), 1) if q[1] == r]
    return out + ([ROOMS[number][r - 1][1]] if r else [])


def lifted(number, r, a):
    """The roof that stays off the place itself while Max is in room r: of the building he went through, unless he went up."""
    first = path(number, r)[1]
    if way(number, first) == UP:
        return 0
    x, y = ROOMS[number][first - 1][2]
    return next((int(a[v, x] & 0x7000) for v in (y, y + 1) if v < a.shape[0] and a[v, x] & 0x7000), 0)
