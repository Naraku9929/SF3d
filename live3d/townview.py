"""Turns a town or castle map from the console's memory into 3D scenery.

The map, its art, blocked squares, doors and roofs are the game's own data (see town.py). The game
stores no heights, so the lists below say what kind of thing each picture block is. They only decide
how something looks; where people stand comes from memory alone.
"""
import numpy as np
import abbey
import armchair
import belfry
import breach
import burrow
import camp
import openings
import changer
import circus
import classroom
import bigtop
import figures
import furniture
import tavern
import grotto
import fences
import engine
import harbour
import hillside
import stern
import keep
import laboratory
import lids
import levels
import mounds
import shrine
import stakes
import story
import pools
import propellers
import terraces
import rounds
import sanctum
import ship
import icerooms
import niche
import statues
import stairs
import storeys
from round_places import CANDLES, PIPES, PLACES, TORCHES

SQ, PAD = 24, 12
ids = lambda s: [int(k, 16) for k in s.split()]
GROUND, WATERY, TREE, WALL, LOW, ROCK, VOID, FENCE = range(8)
SHARED = {
    TREE: ids("87 88 184 1f5 2 3 4 6 2d 36 78 79 7a 7c 7d 7e 80 82 86 89 9c a0 a9 aa b1 b4 b5 b6 f6"),
    WATERY: ids("4a 4b 4c 8f 74 75 76 77 78f 92 95 8b a1 a2 a6 a7 ab ac af 6d 9a bb d0 d4 d8 da e5 e6 e7 ea ec f0 f4 f9 fd fe ff 100 104 106 108 109 10c"),
    LOW: ids("20 27 39 7f 8e eb 1f 28 23 24"),
    VOID: [5],
}
EXTRA = {  # each map brings its own second set of blocks
    2: {WATERY: ids("309 30a 30b"), LOW: ids("2a6 2bf 2c0 2c1 2c2 2ee"), FENCE: ids("318 319 31a 31b")},
    0: {WATERY: ids("2e3 2e4"), LOW: ids("0 2ba 332 333 334 34e 2b8 2de 2df 2e0 2e5 2e6 2e7"), ROCK: ids("294 295 296 29e 2a1 2b9 2bd 2c6 2c8")},
}
EXTRA[3] = EXTRA[2]
EXTRA[12] = {  # the woodcutter's cabin: sea, brown cliffs, woodpile and stump
    WATERY: ids("146 325 32e 332 334 337 339 33c 342 34c 352"), TREE: ids("329"), LOW: ids("335 336"), GROUND: ids("3f 6f ba 34d 350 351 344"),
    ROCK: ids("294 295 296 297 2a3 2a4 326 333 33a 33d 33e 340 343 345 346 347 348 349 34a 34b 34e 34f"),
}
EXTRA[4] = EXTRA[6] = {  # Alterone, Rindo
    WATERY: ids("29c 29d 2b2 2e8 2e9 2eb 2f7 303 30c 312 313 32a 38a 395 39e 3a7 3b0"),
    LOW: ids("2c1 2cd 2ec 311 32f 333 334 342 343 355 356 382 391 38c"), FENCE: ids("38d 38e 38f 390"),
    GROUND: ids("2a5 2a6 2a7 2a8 2b3 2cc 2d7 2da 2dd 2df 2ed 2ee 2ef 2f0 2f1 2f2 2f4 2f5 2fe 304 305 306 30a 30b 30d 323 324 2db 2dc 2e4 2e5"),
}
EXTRA[5] = {  # Alterone castle
    WATERY: ids("2eb 2ec 2ef 2f0 2f7 30b 30c 30d 310 311 312 315 326 344"),
    LOW: ids("2ab 2bc 2ad 306 307 2f5 2f6 31c 31d 2c1 2c3 2b4"), GROUND: ids("33c 33d 33e"),
}
DRY = ids("2f8 2f9") + list(range(0x398, 0x3C8))        # blue, but not water: church windows, the circus tent
MEADOW = ids("3a 3b 3c 3d 3e 3f 40 43 101 102 103 105 107 61 5b 67")            # grass, sand and flowers that are always fenced off
ROOMS = {4: [(48, 0, 72, 48)], 5: [(36, 0, 70, 35), (4, 3, 33, 29)], 2: [(45, 0, 59, 12)], 3: [(45, 0, 59, 12)], 0: [(36, 0, 64, 49), (0, 35, 12, 49)]}  # indoor areas with no roof of their own
TALL = {0: [(25, 0, 31, 7, 8.2)], 14: [(24, 0, 30, 7, 5.65)]}   # the round towers of the two castles
TOWER_STONE = {14: (26, 0)}                            # its stone, two squares each way in its own picture, where the walls of the map are of another kind
MACHINES = (0, 5)                                       # the machine room under Guardiana's tower
TOWER_DOOR = {0: (29, 6), 14: (27, 6)}
LEDGE = ids("308 309 30a 30b 30c 30d 30e 313 34b 34c 352 353 354 355")  # stone ledge above, brick front below
PAVING = {2: ids("2d9 2da 2db 2df 2e0 2e6 2e7 2e8"), 0: ids("31e 31f 320"), 12: []}        # plain grey, but it lies on the ground
EAVES = {2: ids("12 13 14 1a 1b 1c 20 21 22 23 24 25 26 27 2a 30"), 0: ids("8 9 a d f 21 22 23 24 25 2d 2e")}  # roof edge, wall below
EAVES[3], EAVES[12], PAVING[3] = EAVES[2], [], PAVING[2]
GATE_FLOOR = ids("315 316 317 31e 31f 320")            # castle gate: wall and ground drawn in one square
COLUMN_FOOT = ids("2d9 2e0")                            # the foot of a chapel column, drawn on the paving
LINTEL, PITCH, EAVE = 0.6, 0.62, 0.14                  # over an outer doorway; steepness and overhang of roofs
ALTAR = 0.5                                              # how high a priest stands
DOOR = 2.0                                             # doors and doorways are two squares high, or a little less where the wall is not that high
SLOPE = {2: 0x0F, 3: 0x0F, 0: 0x1E, 12: 0x0F}                    # roof picture for the shaded side of roofs
SHUT = [(33, 11, 11), (33, 13, 11), (33, 14, 11)]
OUTSIDE = {2: 0x34, 3: 0x34, 0: 0x299, 12: 0x34}                 # wall picture for sides the game never shows
HIGH, SEAT = {0: 2.5, 37: 2.4}, 0.42
# The game draws a wall's top where it would be seen from above and in front, with the wall's front on the squares
# below it. Standing the front up puts the top this many squares further down the map, right above its own foot.
SHIFT = 4 / 3
WATER, BED = -0.25, -0.95
AUTO = set(range(6, 44))                               # maps where indoor floors are found by _rooms
BRIGHT = (2,)                                             # the lighter greens
FIELD = {0: (3, 13)}                                   # colours of open ground: grass, sand
for m in (*range(7, 12), *range(13, 18), *range(26, 44)):
    EXTRA.setdefault(m, {})
EXTRA[7] = {**EXTRA[7], LOW: EXTRA[7].get(LOW, []) + ids("1a7"), GROUND: EXTRA[7].get(GROUND, []) + ids("2c9")}  # a desk that stands close under a wall
# trees that are drawn together with the rock, the roof or the wall beside them
BESIDE = {3: "321", 8: "2c4", 9: "29b 298", 10: "29b 298", 13: "234", 14: "263 26c", 29: "2cd 2e0 31a 334 33c 33d 344"}
for m, them in BESIDE.items():
    EXTRA[m] = {**EXTRA.get(m, {}), TREE: EXTRA.get(m, {}).get(TREE, []) + ids(them)}
DISTANT = {7: ids("1d3 30a 30b 30c 30d 30e")}           # hills on the horizon of the sea
EXTRA[7][WATERY] = DISTANT[7]
EXTRA[42] = {GROUND: ids("2d7 2e9 2eb 2f7 2f8 2f9 2fa 2fb 2fc 2fd")}   # the mouths of the tunnels of light
EXTRA[40] = {WATERY: ids("22")}                          # the first row of water below the quay
HANDLED = set(EXTRA)                                   # maps built so far
for table, k in ((PAVING, []), (EAVES, None), (SLOPE, 0x0F), (OUTSIDE, None)):
    for m in range(4, 44):
        table.setdefault(m, k if k is not None else 0x34 if table is OUTSIDE else [])
EAVES[4] = EAVES[5] = EAVES[6] = ids("11 12 13 14 19 21 2f 30 37 38 39 3a")
OUTSIDE[4] = OUTSIDE[6] = 0x302
OUTSIDE[12] = 0x2D2                                      # logs all round the cabin
OUTSIDE[5] = 0x335
OUTSIDE[17] = 0x2B4                                      # nothing but the bricks of the hall
HEADQUARTERS = {11: (0x2A, 5), 38: (0x2B5, 4)}           # its floor, and the black round it
INSIDE = {5: 0x29D, 11: 0x29D}                                    # wall picture indoors, where it is not grey stone
POOL = {5: ids("2eb 2ec 2ef 2f0 2f7 30b 30c 30d 310 311 312 315 326 344 2e6 2e8")}  # indoor water, drawn in several blues

# Shop counters drawn with the pictures of a wall top, a wall front or a doorway. Each stands on the floor by itself:
# (left, right, back, front, height,  its top in the picture: from, to,  its front in the picture: from, to or 0 for stone,
#  squares it stands on: rows from, to,  last row whose floor shows a piece of it)
_STALL = [(32, 34, 20.0, 20.88, 0.62, 20.0, 20.88, 0, 0, 20, 21, 21)] + [(a, a + 0.6, 19.6, 22.4, 1.9, 19.36, 20.98, 0, 0, 19, 21, 20) for a in (31.36, 34.02)] + [
    (29, 31, 28.15, 28.85, 0.62, 28.02, 28.48, 28.5, 28.98, 28, 29, 28)]                    # and the inn's
_BAR = [(35, 40, 8.98, 9.70, 0.62, 8.69, 9.27, 9.29, 9.82, 9, 10, 9)]
COUNTERS = {
    2: _STALL + _BAR, 3: _STALL + _BAR,
    7: [(a, a + 1, 18.9, 22.3, 0.62, 18.7, 20.96, 0, 0, 19, 21, 20) for a in (72, 74)],
    8: [(a, a + 2, 8.0, 8.62, 1.2, 6.72, 7.28, 7.3, 8.64, 6, 9, 8) for a in (6, 9)],          # the choir stalls
    14: [(a, a + 2, 35.0, 35.9, 0.62, 35.0, 35.9, 36.02, 36.25, 35, 36, 36) for a in (12, 15)] + [(38, 41, 28.3, 28.95, 0.62, 27.69, 28.28, 28.3, 28.98, 27, 29, 28)],
    29: [(32, 33, 17.76, 18.06, 0.62, 17.38, 17.64, 17.66, 18.26, 17, 18, 18)],
    30: [(a, a + 1, 4.9, 8.3, 0.62, 5.0, 6.98, 0, 0, 5, 7, 6) for a in (18, 20)],
    33: [(a, a + 2, 24.0, 24.7, 0.62, 24.02, 24.48, 24.5, 24.98, 24, 25, 24) for a in (8, 11)],
}

# Rooms that lie higher than the ground beside them, with steps up to their doors: how much higher, the squares of their floors,
# the squares whose walls go up with them (left, top, right, bottom), and the steps (column, first and last row, top one first).
LIFTS = {0: (0.75, [(10, 5, 31, 10), (23, 8, 27, 15)], [(9, 3, 31, 14), (14, 14, 28, 19)], [(15, 10, 11), (21, 10, 11), (29, 10, 11)]),
         13: (statues.HIGH, [(7, 4, 13, 14), (8, 14, 11, 15), (38, 2, 49, 15), (28, 45, 34, 50), (32, 50, 33, 51)],
             [(6, 3, 11, 8), (6, 7, 14, 15), (38, 2, 49, 15), (27, 44, 35, 50)], [(9, 15, 16), (43, 15, 18), (32, 51, 52)]),
         14: (1.0, [(31, 3, 37, 11)], [(30, 3, 38, 11)], [(34, 11, 12)]), 32: (1.2, [(6, 1, 15, 8)], [(5, 1, 16, 7)], [(6, 7, 8), (10, 7, 8), (14, 7, 8)]),
         34: (1.2, [(41, 19, 44, 24)], [(40, 19, 45, 25)], [(42, 24, 26)]),
         8: (0.45, [(4, 2, 13, 8), (5, 8, 12, 9)], [(2, 1, 15, 9)], [(x, 9, 9) for x in range(5, 12)] + [(4, 8, 8), (12, 8, 8)]),    # the chancel of the old church
         9: camp.lifts(9), 10: camp.lifts(10),
         33: (1.4, [(21, 5, 31, 9), (21, 9, 24, 14), (29, 9, 31, 18), (31, 11, 42, 17), (31, 17, 32, 18), (31, 3, 42, 11)], [(30, 3, 43, 12)], [(38, 16, 18)])}      # the study of Otrant, the small room behind it, the chamber of water, the room with the red carpet upstairs
THRONES = {0: (17, 12, True), 7: (12, 9, True), 14: (33, 4, False)}        # left, top; has it a table on either side
ALTARS = {2: (14, 5, True), 3: (14, 5, True), 14: (31, 33, False), 4: (32, 15, False), 6: (10, 8, False)}       # the desk of a priest: its square; does it stand on steps
ON_CARPET = (4, 6)                                       # there it stands free, on a carpet
BATTLEMENTS = (0, 14)                                    # maps with castle walls that have blocks standing on them
HILL = {0: ((4, 8, 9, 10), 6)}                           # a cliff with a door in it: left, top, right, bottom; the column of the door
SEEN = (0, 2, 3, 4, 5, 6, 8, 9, 10, 13, 14, 29, 30, 31, 33, 36)       # maps with the country round them built by vista.py,
RIM = 2                                                   # which begins so many squares from the edge
ALONE = (12,)                                            # maps with the land round them built by outlands.py
PORTALS = {12: (11, 9)}                            # an open doorway with a frame, and its door folded back: column, the wall above it
# fires: the wall top above the hearth, and the flames as drawn: left, top, right, bottom
FIRES = {12: [(3, 10.58, 4.52, 11.46, 5.0)]}
INROOM = {29: 0x19, 33: 0x19}                             # grey stone, where a stack of firewood or a shaded piece is as common
CAP = {17: 11}                                           # the colour of the wall tops, where it is not the usual grey
CAPS = {37: ids("2b2 2b3 2c1 30c 30d 30e 30f 310 311 312 315 318 319 31a 31b 31c 31d 31e 324 325 326 327 328 32a 32c 32d 32e 32f 330 332 333 334 335 336 337 338 339 33a")}  # wall tops of patterned stone
PART = {37: ids("31b 31c 31d 339 33a 32f 32a")}               # only their upper part is the top
OVER = {37: [(4, 2, 13, 3), (13, 1, 14, 2), (14, 0, 19, 1), (19, 1, 20, 2), (20, 2, 23, 3)]}   # walls drawn from the front alone: their tops lie here
POSTS = {27: (ids("298 299 29a 29b 29c 29d 29e 29f 2a0 2a1 2cb 2cc 2cd 2fb 2fc 2fd 2fe 303 304 311 312 340 341 342 34a"), 1.9)}   # wall tops in a hall where people also stand on the walls' fronts
BRICKS = ids("298 299 29a 29b 29c 29d 29e 2a3 2a4 2a5 2aa 2ae 2b0 2b4 2b6 2ba 2bd 2be 2bf 2c5 2cb 2d5 2d9 2da 2e0 2e1 2e8 303 304 326 327 328 339 33a 33b 33c 33d 33e 342 2ac 2af")
VAULTS = {16: (5, 0x188), 17: (5, 0x2A7)}                                  # halls with nothing but black outside: a black picture, and their floor
SCRAPS = {16: [(26, 15, 30, 29)], 17: [(13, 0, 16, 5)]}  # spare pieces drawn beside a place, for doors that open
LENT = {(4, 11, 23): 0x2C1, **terraces.PIECES, **laboratory.PIECES, **statues.PIECES, **classroom.PIECES, **sanctum.PIECES, **propellers.PIECES, **lids.PIECES, **keep.PIECES, **pools.PIECES, (13, *changer.SHELL): changer.WALL[1]}                               # half hidden in the picture: drawn like another of its kind
FLAT = {38: [(18, 9)]}                                    # an anchor lying on the floor
BARE = {37: 0x2D3}                                       # the plain floor, where it is not simply the nearest
FRONTS = {29: ids("2ce 392"), 33: ids("33c 33d 33e 33f 340 341 342 343 04e 34d 34e 34f 0fa 350 351 368 357 358 334 335 336 377 371")}
STRIPS = {31: ids("34d 34e 34f 350 355 357 35b 35d 360 361 36f 370 371")}
PLAIN_SIDES = (0, 5, 12, 15, 11, 38, 26, 27, 28)         # castles, tents and caves, whose sides are drawn otherwise
ONE_ROW = (9, 10, 30)                                    # below the first row of a front lie wheels, or the ground
BACKED = (7, 14)                                         # thrones against the wall


def grow(mask, n):
    for _ in range(n):
        p = np.pad(mask, 1, "edge")
        mask = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return mask


def depth_in(mask, most):
    """How many squares deep each square lies inside the mask."""
    d, out = np.zeros(mask.shape, int), mask
    for _ in range(most):
        d += out
        out = ~grow(~out, 1)
    return d


def blobs(mask):
    """The separate patches of a mask, one mask each."""
    label, n = np.zeros(mask.shape, int), 0
    for y, x in np.argwhere(mask):
        if label[y, x]:
            continue
        n += 1
        todo = [(y, x)]
        label[y, x] = n
        while todo:
            v, u = todo.pop()
            for q in ((v + 1, u), (v - 1, u), (v, u + 1), (v, u - 1)):
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and mask[q] and not label[q]:
                    label[q] = n
                    todo.append(q)
    return [label == k for k in range(1, n + 1)]


def soften(a, r):
    a = a.astype(np.float32)
    for ax in (0, 1):
        p = np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in (0, 1)], "edge")
        c = np.cumsum(p, ax)
        a = (np.take(c, range(2 * r + 1, c.shape[ax]), ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), ax)) / (2 * r + 1)
    return a


def quads(p, n, t):
    """p (k,4,3) corners, n (k,3), t (k,4,2) -> triangles."""
    k = len(p)
    out = np.empty((k, 6, 8), np.float32)
    for i, c in enumerate((0, 1, 2, 0, 2, 3)):
        out[:, i, :3], out[:, i, 3:6], out[:, i, 6:] = p[:, c], n, t[:, c]
    return out.reshape(-1, 8)


DRY_MAPS = (12, 27, 28, 37, 39, 42, 43)                 # no water, or none to be found by its blue
STILTS = {32: [(33, 17, 38, 21, 3), (24, 18, 30, 22, 3), (39, 13, 45, 17, 1), (40, 23, 45, 27, 1)]}   # houses over the water, down to where their decks begin; 1: water on their west, 2: on their east
SEAS = {30: (11, 12), 32: (11, 12)}                      # maps whose water is drawn in two blues
SHIPS = (40, 41)
OPEN = (28, 29, 30, 31, 32, 33, 35, 36, 40, 41)         # maps from 18 on under the open sky: the land goes on beyond their edge
FRONT = {8: 9, 13: 9, 31: 3, 11: 2, 38: 2}                           # how far down a wall's front may reach, where it is not 4 squares
SMOOTH = {31: ids("2d0 2d6 2d9")}                         # fronts with nothing on them
PLASTER = {31: 0x2D6, 33: 0x0E, 37: 0x31F}                                   # wall picture outdoors, where the commonest one is not it
YARDS = (9, 10, 29, 30, 31, 33)                               # towns with open ground that is neither grass nor sand
DEEP = {30: 2}                                         # how deep, where trees and paths drawn against the fronts hide it
ROCKY = (31,)                                          # towns among rocks, which go on beyond the edge where others have a forest
WOODS = tuple(range(29, 40))                           # maps from 18 on that have trees: these share one set of blocks, 5 is a tree
SKY = (35,)                                            # the bridge at Pao: the sea and sky below it lie far down
RELIEF = {28: 0x334}                        # battlefields with cliffs one can climb, and a picture of such a cliff
CAVES = (26,)                                          # black between the passages is solid rock, and cliffs are its fronts
ROPE = {15: 6}                                         # the circus tent: canvas hangs from ropes; the colour of their edge
# things that stand on a square by themselves: pictures cut out along their edge, and the ground they were drawn on
STANDING = {
    2: (ids("31e 31f 320 322 323 324 325 30c"), ids("3c 3e 4a 5b")),   # dead trees; a small dog's house
    3: (ids("31e 31f 320 322 323 324 325 30c"), ids("3c 3e 4a 5b")),
    32: (ids("29b 365 360"), ids("2")),                          # palms
    40: (ids("2be"), ids("10 11 9 b")),
    26: (ids("2d8 304 2f2 2ea 2b7"), ids("4 2eb 303 2b9")),
    29: (ids("394 39e 39f 3a0 2d3 2d4 330 2ac"), ids("3")),
    15: (ids("2bb 2ba 2ce 2de 2e2 2e1 2cd 2cc 2c1 2f1 2fc 2d5 2ac 2c3 2ab 2af"), ids("3e 26f 2b5")),
}


def marked(town):
    """Map 17 is never walked on, and does not mark its blocked squares: its walls are told by their pictures."""
    from dataclasses import replace
    if town.number == terraces.PLACE[0]:                  # and the pipe of map 13 is built, not drawn
        return replace(town, a=sanctum.marked(terraces.without_pipe(town.a).copy()))
    if town.number == propellers.NUMBER:                  # nor is the engine on a table of map 7
        return replace(town, a=propellers.bare(town.a.copy()))
    if town.number in story.SPARE or town.number == story.HIDDEN[0]:
        return story.tidy(town)
    if town.number != 17:
        return town
    return replace(town, a=np.where(np.isin(town.a & 0x3FF, BRICKS), town.a | 0x8000, town.a).astype(town.a.dtype))


class Place:
    """One map. `set_state` is called again when a door opens or a roof lifts."""

    engine = False                                        # does it stand on its table? (propellers.py)
    state = None
    site = None                                           # its number, or minus that once the story has changed it (story.py)
    tented = 0                                            # in which tent of the camp is Max? (camp.py)
    uncovered = False                                     # a battle is on: all is drawn without roofs
    PAD = PAD
    tent = False                                          # is the circus tent up? (map 6)
    hills = None                                          # the side of a mountain, if the map lies on one (hillside.py)
    room = 0                                              # which room beside the map this is, if any (see storeys.py)

    def __init__(self, town, reader_words, tiles, current=None, ground=None, room=0):
        """current: the map Max is on, when this map is drawn joined to its neighbours (see joined.py).
        room: draw only this one of the rooms beside the map (see storeys.py)."""
        self.site = story.site(town.number, town.a)       # what is built by hand there
        self.state = story.state(town.number, town.a)
        town = marked(town)
        self.room = room
        self.joined = current is not None
        self.number, self.words = town.number, reader_words
        self.h, self.w = town.a.shape
        self.H, self.W = self.h + 2 * PAD, self.w + 2 * PAD
        n = town.a & 0x3FF
        kind = np.full(n.shape, GROUND)
        kind[(town.a & 0x8000) != 0] = WALL
        # ground that is only fenced off: pictures people may walk on elsewhere on this map, unless they show a wall top
        from sf1state import draw_words
        plain = draw_words(reader_words(n, town.b, 0), tiles)
        self.tiles0 = tiles
        self.cap_index = CAP.get(self.number, 7)
        self._tops(n, plain, town.a)
        self.counter, self.refloor = np.zeros(n.shape, bool), np.zeros(n.shape, bool)
        for c in COUNTERS.get(self.number, ()):
            x = slice(int(c[0]), int(np.ceil(c[1])))
            self.counter[c[9] : c[10], x] = self.refloor[c[9] : c[11] + 1, x] = True
        if self.number == changer.PLACE[0]:               # built by changer.py
            for m in (self.counter, self.refloor):
                changer.mark(m)
                statues.mark(m)
                classroom.mark(m)
                sanctum.mark(m)
                grotto.mark(m)
        if self.number in SHIPS:                          # the rowing boat and the rail of the bow, built by ship.py
            for m in (self.counter, self.refloor):
                ship.mark(self.number, m)
        self._furniture(town, plain)
        self.tent = self.number == bigtop.NUMBER and bigtop.up(n)
        if self.tent:                                     # the circus tent, built by bigtop.py
            x0, y0, x1, y1 = bigtop.AREA
            self.counter[y0:y1, x0:x1] = self.refloor[y0:y1, x0:x1] = True
            self.counter |= bigtop.rails(n.shape)
            self.refloor |= bigtop.rails(n.shape)
        if self.number == bigtop.HALL:
            circus.mark(self.refloor, town.a)
            m = bigtop.canvas(town.a) | bigtop.screens(town.a)
            self.counter |= m
            self.refloor |= m
        self.lift, self.steps = np.zeros((self.H, self.W), np.float32), LIFTS.get(self.site, (0, (), (), ()))[3]
        for x0, y0, x1, y1 in LIFTS.get(self.site, (0, ()))[1]:
            self.lift[y0 + PAD : y1 + PAD, x0 + PAD : x1 + PAD] = LIFTS[self.number][0]
        if self.number == circus.HALL:
            circus.levels(self.lift, PAD)
        self.hole = np.zeros((self.H, self.W), bool)
        if self.number in SHIPS:
            stern.levels(self.lift, self.hole, *ship.SHIFT[self.number], PAD)
        if self.number == pools.NUMBER and not room:
            self.hole, sunk = pools.levels(self.hole.shape, PAD)
            self.lift += sunk
            self.counter |= pools.open_squares(n.shape)
        if (self.number, room) == sanctum.PLACE:
            sanctum.levels(self, PAD)
            grotto.levels(self, PAD)
        if self.number in ALTARS and ALTARS[self.number][2]:
            self.lift[ALTARS[self.number][1] + PAD, ALTARS[self.number][0] + PAD] = ALTAR
        for x, y0, y1 in self.steps:                      # the steps themselves are built on the ground
            self.lift[y0 + PAD : y1 + PAD + 1, x + PAD] = 0
        if self.number == 0 and room == 4:                # the end of the telescope, which is built by _crown
            self.refloor[36, 55] = True
        if self.number in THRONES:
            x, y, _ = THRONES[self.number]
            self.counter[y : y + 2, x : x + 3] = self.refloor[y : y + 2, x : x + 3] = True
        if self.number in ALTARS:                         # built by _altar; the squares beside it belong to the wall and the floor
            x, y, _ = ALTARS[self.number]
            if self.number in ON_CARPET:
                self.counter[y, x] = True
                self.grey[y : y + 2, x] = False           # its top is as grey as that of a wall
            else:
                self.refloor[y : y + 2, x - 1 : x + 2] = True
                self.counter[y + 1, x - 1 : x + 2] = self.counter[y, x] = True
                self.grey[y, [x - 1, x + 1]] = False
        mounds.mark(self.site, self.counter, self.refloor)
        tavern.mark(self.number, self.counter, self.refloor)
        tavern.stand(self.number, self.counter, self.refloor)
        mounds.ground(self, PAD)
        if not self.room:
            breach.mark(self.number, self.counter, self.refloor)
            fences.mark(self.number, self.site, self.counter, self.refloor)
            camp.mark(self.site, self.counter, self.refloor)
            stakes.mark(self.number, self.counter, self.refloor)
            engine.mark(self.site, self.counter, self.refloor)
            story.mark(self.site, self.counter, self.refloor)
            icerooms.mark(self.number, town, self.counter, self.refloor)
            if self.number == abbey.NUMBER:
                abbey.mark(self.counter, self.refloor, *(m[PAD:-PAD, PAD:-PAD] for m in (self.hole, self.lift)))
        self.grey &= ~self.counter
        self.reach[self.counter] = 1.0
        if ground is not None:                            # in battle people can stand on these walls, so they stay flat
            self.grey &= ground <= 0
            self.reach[~self.grey] = 1.0
        walked = np.unique(n[(town.a & 0x8C00) == 0])
        kind[(np.isin(n, walked) | np.isin(n, MEADOW if self.number < 18 else []) | np.isin(n, PAVING[self.number])) & ~self.grey] = GROUND
        kind[(town.a & 0x0C00) != 0] = WALL
        for table in ((SHARED, EXTRA[town.number]) if town.number < 18 else (EXTRA[town.number],)):  # maps 0-17 share a set of blocks
            for k, v in table.items():
                kind[np.isin(n, v)] = k
        if self.number > 3 and self.number not in DRY_MAPS:  # river and shore: blocked squares with enough of the sea's blue in them
            blue = np.isin(plain, SEAS.get(self.number, (11,))).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.10
            kind[blue & np.isin(kind, (WALL, GROUND, TREE)) & ((town.a & 0x8C00) == 0x8000) & ~self.grey & ~(np.isin(n, DRY) & (self.number < 18))] = WATERY
        self.sea, self.art, self.art_now = SEAS.get(self.number, (11,)), tiles, plain
        if ground is not None and (ground == 6).sum() > 20:   # a battle's own ground says where the water is
            kind[(ground == 6) & (kind != ROCK)] = WATERY
            wet = np.repeat(np.repeat(ground == 6, SQ, 0), SQ, 1)
            self.sea = (int(np.bincount(plain[wet]).argmax()),)
            some = np.isin(plain, self.sea).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.12
            kind[some & (ground != 3)] = WATERY
        self.wild = ground is not None and (ground >= 0).any() and self.number in (28, 35, 27, 39, 43)  # no walls or rooms, only land
        if self.wild:
            kind[(kind == WALL) & ~self.grey] = GROUND
        if self.number in SKY:
            kind[np.isin(plain, (11, 12)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.3] = WATERY
        if self.number == 32:                             # water one is not kept from
            kind[np.isin(n, (0x96, 0x9D, 0xB1))] = WATERY
        self.black = np.zeros(n.shape, bool)
        if self.number in CAVES:
            self.black = ((town.a & 0x8000) != 0) & (np.isin(plain, (0, 14)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.6)
            share = lambda *c: np.isin(plain, c).reshape(self.h, SQ, self.w, SQ).mean((1, 3))
            self.under = (share(3, 4) == 0) & (share(8, 10) < .1) & (share(5, 6, 9) + share(14) > .1) & (n > 1)     # rock is drawn here, and there is floor below it
            self.refloor |= self.under
        if self.number in WOODS and self.number not in storeys.DARK and self.number not in SKY:
            kind[(n == 5) & (kind != WATERY)] = TREE
            leaves = np.setdiff1d(np.unique(self._block(5)), (3,))          # whole woods, drawn without a gap between the trees
            share = lambda c: np.isin(plain, c).reshape(self.h, SQ, self.w, SQ).mean((1, 3))
            chest = self.number == 32 and n == 0x2D5      # a green cupboard is none
            kind[~(chest) & (share(leaves) + share(3) > 0.97) & (share(leaves) > 0.5) & (share(np.setdiff1d(leaves, (0, 14))) > 0.25) & (kind != WATERY) & ((town.a & 0x8C00) == 0x8000) & ~self.grey] = TREE
        if self.number in RELIEF:
            rock = draw_words(reader_words(np.array([[RELIEF[self.number]]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
            kind[(np.isin(plain, np.unique(rock)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.6) & (kind != WATERY)] = ROCK
        # the shore: pieces of open ground with a corner of water in them
        self.soft = np.zeros(n.shape, bool)
        if self.number not in storeys.DARK and not self.wild:
            share = lambda c: np.isin(plain, c).reshape(self.h, SQ, self.w, SQ).mean((1, 3))
            open_ = ((town.a & 0xFC00) == 0) & ~self.grey
            even = [c for c in (3, 10, *FIELD.get(self.number, ()), *BRIGHT) if (share(c)[open_ | (c in BRIGHT)] > 0.9).any()]
            wet = share(SEAS.get(self.number, (11,)))
            self.soft = (share(even) + wet > (0.6 if self.number in OPEN else 0.72)) & (share(even) > 0.3) & (kind == WALL) & ~self.grey & ((town.a & 0xFC00) == 0x8000)
            kind[self.soft & (wet > 0.02) & (self.number not in DRY_MAPS)] = WATERY
        if self.number in CAVES:                          # its floor has the colour of water elsewhere
            self.soft &= ~self.under
            kind[(kind == WATERY) & self.under] = GROUND
        if self.number == harbour.NUMBER and not room:
            harbour.mark(kind, self.grey)
        if self.number == armchair.NUMBER:
            armchair.mark(self, kind)
        if self.number == propellers.NUMBER:
            propellers.mark(self, kind)
        self.pitch = np.isin(plain, (0, 14)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.97     # nothing drawn at all
        self._blanks(kind, plain, town.a, room)
        self._cuts(n, tiles)
        kind[self.standing & (kind != WATERY) | self.counter] = GROUND
        self.rounds, self.turned = [], np.zeros(n.shape, bool)
        for name, spots in PLACES.get(self.number, {}).items():
            for x, y, k in spots:
                if n[y, x] == k:                          # the game still shows it there
                    self.rounds.append((name, x, y))
                    w, h = rounds.SIZE.get(name, (1, 1))
                    self.turned[y : y + h, x : x + w] = True
        blocked = (town.a & 0x8000) != 0
        if self.number == circus.HALL:                    # crates, chests and benches, built by circus.py
            self.turned |= circus.solid(town.a)
        kind[self.turned] = np.where(blocked, LOW, GROUND)[self.turned]
        if self.number == 6:
            kind[7, 49] = GROUND                          # the edge of a carpet, drawn with a block that is a bench elsewhere
        for l, t, r, d in self._torches():                # the blue round a flame is no water
            part = kind[int(t) : int(d) + 1, int(l) : int(r) + 1]
            part[part == WATERY] = WALL
        if self.number == shrine.PLACE[0]:                # the blue of the statue is no water
            x0, y0, x1, y1 = shrine.AREA
            part = kind[y0:y1, x0:x1]
            part[part == WATERY] = GROUND
        self.standing &= ~self.turned
        self.grey &= ~self.turned
        self.seats = {(x, y): rounds.SHAPES[name]["rings"][0][2] for name, x, y in self.rounds if name.startswith("stool") and not blocked[y, x]}
        if self.number == changer.PLACE[0]:
            self.seats.update(changer.SEATS)
        if self.number == armchair.NUMBER:
            self.seats.update(armchair.SEATS)
        self.seats.update(mounds.seats(self.site))
        if self.number == circus.HALL:
            self.seats.update(circus.SEATS)
        if self.number == shrine.PLACE[0]:
            self.seats.update(shrine.SEATS)
        if self.number == abbey.NUMBER:
            self.seats.update(abbey.SEATS)
        if self.number == harbour.NUMBER and not room:
            self.seats.update(harbour.seats())
        if self.number in SHIPS:
            self.seats.update(stern.seats(*ship.SHIFT[self.number]))
        niche.mark(self.number, self.grey, kind, WALL, LOW)
        self.base_kind = self.first_kind = kind
        self.doors = ((town.a & 0x0C00) != 0) & (kind == WALL)  # shut now; see set_state
        ix, iy = np.clip(np.arange(self.W) - PAD, 0, self.w - 1), np.clip(np.arange(self.H) - PAD, 0, self.h - 1)
        self.sx, self.sy = np.meshgrid(ix, iy)
        for find in (lambda: (self.blank[self.sy, self.sx], self.filler), lambda: self._bare_edge(kind, plain)):
            m, at = find()
            if m is not None:
                self.sy[m], self.sx[m] = at[0][self.sy, self.sx][m], at[1][self.sy, self.sx][m]
        self.inside = np.zeros((self.H, self.W), bool)
        self.inside[PAD:-PAD, PAD:-PAD] = True
        self.own = self.keep = np.ones((self.H, self.W), bool)
        if self.joined:
            from joined import share
            y, x = np.mgrid[-PAD : self.H - PAD, -PAD : self.W - PAD]
            self.own, self.keep = share(self.number, current, x, y)
        if self.number in SEEN and not room:              # further out lies the country round the town (vista.py)
            far = np.ones((self.H, self.W), bool)
            far[PAD - RIM : RIM - PAD, PAD - RIM : RIM - PAD] = False
            self.own, self.keep = self.own & ~far, self.keep & ~far
        if room:
            dark = (plain == 0) | (plain == 14)
            sea = (plain == 11) | (plain == 12)
            most = lambda m: m.reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.85
            some = np.zeros(n.shape, bool)
            x0, y0, x1, y1 = storeys.ROOMS[self.number][room - 1][0]
            some[y0:y1, x0:x1] = True
            some &= ~((most(dark) | most(sea)) & (((town.a & 0x8000) != 0) | (self.number == 33)) & ~self.grey) | (n == 0) & False
            self.own = np.pad(some, PAD)
            self.keep = self.own.copy()
            self.kind_out = ~some
        for x0, y0, x1, y1 in SCRAPS.get(self.number, ()):
            self.own, self.keep = self.own.copy(), self.keep.copy()
            for m in (self.own, self.keep):
                m[y0 + PAD : y1 + PAD, x0 + PAD : x1 + PAD + PAD * (x1 == self.w)] = False
        if self.number in ALONE:
            self.own = self.inside.copy()
        self.base = n
        self.field = (np.isin(plain, FIELD.get(self.number, FIELD[0]))).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.5
        self._water(town, tiles)
        self._tree(tiles)
        if self.number == hillside.NUMBER:
            self.bank = np.zeros_like(self.bank)          # what is blue beside the mountain is sky
        self.hills = None
        if self.number == hillside.NUMBER and not room:
            blue = np.isin(plain, (2, 3, 10, 13, 15)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) < 0.1
            here = np.pad(np.where((kind == WATERY) & (np.arange(self.w) < 12) & ~blue & (np.arange(self.h)[:, None] < 26), WALL, kind), PAD, "edge")
            wood = here == TREE
            wood[:, 4 + PAD :] = False
            wood[24 + PAD :, : 3 + PAD] = True            # and the hills on the horizon above it
            self.hills = hillside.Hills(n, here == WATERY, wood, PAD)
            self.hole = self.hills.here
        elif (self.number, room) == (hillside.NUMBER, hillside.Climb.ROOM):
            self.hills = hillside.Climb(self, PAD)
        elif self.number in levels.MAPS and not room:
            self.hills = levels.Levels(self.number, PAD, ground, plain, self.site)
            self.hills.dry(self.bank)
        self.key = None

    def _furniture(self, town, plain):
        """Shelves, desks, crates and chests: their squares become floor and wall, and furniture.py builds them."""
        from sf1state import draw_words
        blocked = (town.a & 0x8000) != 0
        block = lambda k: draw_words(self.words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0), self.tiles0)
        self.pieces, floor, below, self.behind = furniture.find(self.number, plain, blocked & ~self.counter, self.grey, block)
        self.counter |= floor
        self.refloor |= floor | below
        self.recess = np.zeros(blocked.shape, int)        # wall tops with a shelf right under them (_step_back)
        end = self.grey & ~np.roll(self.grey, -1, 0)
        for p in self.pieces:
            if p.kind == "shelf" and p.cap >= 0 and p.foot == p.cap + 2 and end[p.cap, p.x]:
                a = b = p.x
                while a > 0 and end[p.cap, a - 1]:
                    a -= 1
                while b < self.w - 1 and end[p.cap, b + 1]:
                    b += 1
                ends = a > 0 and b < self.w - 1 and self.grey[p.cap, a - 1] and self.grey[p.cap, b + 1]
                self.recess[p.cap, a : b + 1] = 1 if ends else 2       # beside an opening it stays in line with the wall there
        tavern.heads(self.number, self.behind)
        if self.number in tavern.NUMBERS:
            self.recess[17, 22:24] = 3
        self.kept = furniture.slots(self.pieces, self.behind)
        for k, x, y in LENT:
            if k == self.number:
                self.kept[x, y] = len(self.kept)
        self.plaster = furniture.plaster(self, plain, blocked, self.behind, floor)
        self.plaster.update(tavern.PLAIN.get(self.number, {}))
        if self.number == armchair.NUMBER:
            armchair.keep(self)

    def kept_at(self, k):
        """Where in the texture the drawing of a square is kept that lost it to a plain wall."""
        return 2 * self.w + 1 + k // self.h, k % self.h

    def _blanks(self, kind, plain, a, room):
        """Black squares the player never gets to see lie round many a map. Here the land beside them goes on over them."""
        self.blank, self.filler = np.zeros(kind.shape, bool), np.indices(kind.shape)
        if room or self.number in storeys.DARK or self.number in SHIPS or self.number in DRY_MAPS and self.number not in OPEN:
            return
        dark = np.isin(plain, (0, 14)).reshape(self.h, SQ, self.w, SQ).mean((1, 3))
        black = (dark > 0.97) & (((a & 0xFC00) == 0x8000) | (a == 5) & (self.number < 18)) & ~self.grey & (kind != TREE)
        for m in blobs(black):
            ring = grow(m, 1) & ~m
            if m.sum() >= 8 and self.grey[ring].mean() < 0.5:
                self.blank |= m
        if not self.blank.any():
            return
        done = ~black & ~self.grey & ((a & 0x7000) == 0) & (dark < 0.6)
        if self.number in ROCKY:                          # only whole sea and whole rock go on
            blue = np.isin(plain, self.sea).reshape(self.h, SQ, self.w, SQ).mean((1, 3))
            done &= (blue > 0.9) | (blue < 0.02) & (kind == WALL)
        v, u = np.indices(kind.shape)
        for _ in range(sum(kind.shape)):
            todo = self.blank & ~done
            if not todo.any():
                break
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                src = np.pad(done, 1)[1 + dy : self.h + 1 + dy, 1 + dx : self.w + 1 + dx]
                m = todo & src & ~done
                y, x = np.nonzero(m)
                v[y, x], u[y, x] = v[y + dy, x + dx], u[y + dy, x + dx]
                done = done | m
        self.blank &= done
        self.filler = np.stack([v, u])
        k = kind[v, u]
        k = np.where((k == WALL) & self.soft[v, u], GROUND, k)
        kind[self.blank] = np.where(np.isin(k, (WATERY, TREE, ROCK, WALL)), k, GROUND)[self.blank]

    def _bare_edge(self, kind, plain):
        """Beyond the edge the last row goes on; tufts and ragged borders would make a comb there, so that ground is plain."""
        if self.number in storeys.DARK or self.number in SHIPS or self.number in RELIEF or self.number in SKY:
            return None, None
        count = np.stack([(plain == c).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) for c in range(16)])
        top, colour = count.max(0), count.argmax(0)
        v, u = np.indices(kind.shape)
        fix = np.zeros(kind.shape, bool)
        for c in range(1, 14):
            at = np.argwhere((colour == c) & (top > 0.9) & (kind == GROUND))
            if len(at):
                y, x = max(at.tolist(), key=lambda q: top[q[0], q[1]])
                m = (colour == c) & (top < 0.97) & (kind == GROUND) & ~self.blank
                v[m], u[m], fix = y, x, fix | m
        out = np.ones((self.H, self.W), bool)
        out[PAD:-PAD, PAD:-PAD] = self.blank
        return out & fix[self.sy, self.sx], (v, u)

    def _block(self, k):
        """One of the map's pictures, as colour numbers."""
        from sf1state import draw_words
        return draw_words(self.words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0), self.art)

    def _tops(self, n, plain, town_a):
        """Finds the squares that show a wall from above, and how far down each of them the top reaches (0 to 1)."""
        g = plain == self.cap_index
        c = np.pad(g.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        k = 6
        at = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k] == k * k  # solid grey 6 x 6: wider than any brick
        thick = np.zeros_like(g)
        for dy in range(k):
            for dx in range(k):
                thick[dy : dy + at.shape[0], dx : dx + at.shape[1]] |= at
        part = thick.reshape(self.h, SQ, self.w, SQ)
        self.grey = (part.mean((1, 3)) > 0.05) & ~np.isin(n, PAVING[self.number])
        rows = part.any(3)  # h, 24, w
        last = SQ - 1 - rows[:, ::-1].argmax(1)
        self.reach = np.where(last >= SQ - 3, 1.0, (last + 3) / SQ)
        ledge = np.isin(n, LEDGE) & (self.number == 0)
        self.grey |= ledge
        self.reach[ledge] = 16 / SQ
        if self.number in FRONTS:                         # plain walls in the light, as grey as the tops
            self.grey &= ~np.isin(n, FRONTS[self.number])
        if self.number in STRIPS:                         # tops too narrow to be found
            m = np.isin(n, STRIPS[self.number])
            self.grey |= m
            rows = g.reshape(self.h, SQ, self.w, SQ).sum(3) >= 2
            self.reach = np.where(m, (SQ - rows[:, ::-1].argmax(1)) / SQ, self.reach)
        self.reach[~self.grey] = 1.0

        if self.number in CAPS:
            self.grey = np.isin(n, CAPS[self.number]) & ((town_a & 0x8000) != 0)
            for x0, y0, x1, y1 in OVER[self.number]:
                self.grey[y0:y1, x0:x1] = True
            self.reach[...] = 1.0
            self.reach[np.isin(n, PART[self.number])] = 14 / SQ

        if self.number in ROPE:
            rope = (plain == ROPE[self.number]).reshape(self.h, SQ, self.w, SQ)
            self.grey = ((town_a & 0x8000) != 0) & (rope.sum((1, 3)) > 14)
            rows = rope.sum(3) > 1
            self.grey &= ~np.isin(n, bigtop.CLOTH)
            self.reach = np.where(self.grey, np.maximum((SQ - rows[:, ::-1].argmax(1)) / SQ, 0.25), 1.0)

    def _cuts(self, n, tiles):
        """Cuts the standing things out of their squares: everything the ground does not reach from the edges."""
        from sf1state import draw_words
        block = lambda k: draw_words(self.words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
        things, floors = STANDING.get(self.number, ((), ()))
        self.standing, self.cut_ids = np.isin(n, things), list(things)
        art, self.figures = figures.cut(self.number, block) if not self.room else ([], [])
        self.figures = [(x, y, [(i + len(things), dx, dy) for i, dx, dy in q]) for x, y, q in self.figures]
        self.cut_ids += [None] * len(art)
        if not things:
            self.cut_art = art
            return
        soil = np.unique(np.concatenate([block(k).ravel() for k in floors]))
        self.cut_art = []
        for k in things:
            art = block(k)
            out = np.pad(np.isin(art, soil), 1, constant_values=True)
            seen = np.zeros_like(out)
            seen[0], seen[-1], seen[:, 0], seen[:, -1] = True, True, True, True
            for _ in range(60):
                seen = grow(seen, 1) & out
            mask = ~seen[1:-1, 1:-1]
            if self.number in CAVES and k == 0x2B7:
                mask &= ~np.isin(art, (3, 4))             # not the shade on the water
            if self.number == 32 and self.cut_art:        # the palm alone, without the edge of the lake drawn beside it; one of them is turned round
                palm = self.cut_art[0][1]
                mask &= palm if (mask & palm).sum() > (mask & palm[:, ::-1]).sum() else palm[:, ::-1]
            self.cut_art.append((art, mask))

    def cut_picture(self, pal):
        return np.concatenate([np.dstack([pal[art], mask * np.uint8(255)]) for art, mask in self.cut_art], 1)

    # water: the sea-blue pixels of the water squares ---------------------------------
    def words_picture(self, town):
        from sf1state import draw_words
        return draw_words(self.words(town.a & 0x3FF, town.b, 0), self.art)

    def _water(self, town, tiles):
        from sf1state import draw_words
        img = draw_words(self.words(town.a & 0x3FF, town.b, 0), tiles)
        m, dry = np.zeros((2, *img.shape), bool)
        for y, x in np.argwhere(self.base_kind == WATERY):
            part = img[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
            blue = np.isin(part, (1, 11, 12)) if self.base[y, x] in POOL.get(self.number, ()) else np.isin(part, self.sea)
            if self.number in CAVES:                      # up to the bank, in the shade too, and under the foot of the rock
                dry[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = ~blue & np.isin(part, (1, 5, 6, 9, 14, 15))
                blue = np.isin(part, (3, 4) if np.isin(part, (11, 12)).any() else (1, 3, 4, 5, 6, 9, 14, 15))
            if self.number in SKY and np.isin(part, (0, 1, 7, 8, 11, 12, 14)).mean() > 0.95:
                blue = np.ones_like(blue)                 # sky with clouds
            if self.number in AUTO and self.sea == (11,) and np.isin(part, (1, 9, 11, 12) if self.number in SHIPS else (1, 11, 12)).mean() > 0.95:
                blue = np.ones_like(blue)                 # open water drawn with white crests
            m[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = True if blue.mean() > 0.85 or self.blank[y, x] or self.base[y, x] in DISTANT.get(self.number, ()) else blue
        for x, y, name in PIPES.get(self.number, ()):     # water goes on round a pipe
            m[y - 8 : y + (50 if name == "pipelong" else 31), x - 9 : x + 9] = True
        if self.room:
            m &= ~np.repeat(np.repeat(self.kind_out, SQ, 0), SQ, 1)
        self.wet, self.foot = np.pad(m, PAD * SQ, "edge"), dry        # foot: rock in the water, whose picture the wall above it shows
        if self.number in CAVES:                          # past the edge only a lake goes on; a stream or a cliff there would hang in the dark
            full = self.wet.reshape(self.H, SQ, self.W, SQ).mean((1, 3)) > 0.95
            lake = ~grow(~full, 2) & full
            lake = grow(lake, 3) & full | self.inside
            self.wet &= np.repeat(np.repeat(lake, SQ, 0), SQ, 1)
            rim = np.pad(self.black, PAD)                 # no floor under the rock along the edge either: it would show behind the rock
            rim[PAD + 1 : -PAD - 1, PAD + 1 : -PAD - 1] = False
            self.own = self.own & lake & ~rim
        if self.joined and self.number == 4:  # the moat lies north of the town
            self.wet[: PAD * SQ] = True
            self.wet[PAD * SQ : (PAD + 8) * SQ, (PAD + 20) * SQ : (PAD + 24) * SQ] = True  # under the drawbridge, which furniture.py lays
        if self.joined and self.number == 5:
            self.wet[(PAD + 32) * SQ :, (PAD + 16) * SQ : (PAD + 21) * SQ] = True
        if (self.number, self.room) in (terraces.PLACE, belfry.PLACE):                      # that blue is the sky
            self.wet[...] = False
        if (self.number, self.room) == sanctum.PLACE:
            sanctum.dry(self, PAD)
        if self.number == grotto.NUMBER and self.room in grotto.ALL:
            grotto.dry(self, PAD)
        if self.number == harbour.NUMBER and not self.room:
            harbour.sea(self.wet, PAD)
        if self.number == armchair.NUMBER:
            armchair.dry(self.wet, PAD)
        if self.number in SHIPS:
            ship.sea(self.number, self.wet, PAD)
        for x0, y0, x1, y1, side in STILTS.get(self.number, ()) if not self.room else ():
            a, b, c, d = (int((v + PAD) * SQ) for v in (x0, y0, x1, y1))
            self.wet[b : b + 20, a:c] = True
            if side & 1:
                self.wet[b:d, a : a + 14] = True
            if side & 2:
                self.wet[b:d, c - 14 : c] = True
        small = self.wet.reshape(self.H * 4, 6, self.W * 4, 6).mean((1, 3))
        self.bank = np.clip((soften(small, 1) - 0.35) / 0.5, 0, 1)  # 4 samples per square: 0 dry, 1 full depth
        self.low = np.zeros((self.H, self.W), np.float32)
        self.banks = self.bank                            # how the ground falls away; the pools of the castle have sides of their own
        if self.site in mounds.MOUNDS:
            pass
        elif self.hole.any() and self.number not in (abbey.NUMBER, *SHIPS):
            self.bank = (pools if self.number == pools.NUMBER else sanctum).water(self, PAD)
            if self.number == grotto.NUMBER:
                grotto.water(self, PAD)
        if self.number in SKY:                            # below everything
            self.low[...] = -6.0
            self.bank = self.banks = np.ones_like(self.bank)
        if self.number == 0 and not self.joined and not self.room:  # the tower rooms stand high above the sea
            self.low[:, 36 + PAD :] = -7.0

    # a tree cut out of its square ------------------------------------------------------
    def _tree(self, tiles):
        from sf1state import draw_words
        img = draw_words(self.words(np.array([[5 if self.number in WOODS else 0x36]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
        out = np.pad(img == 3, 1, constant_values=True)
        seen = np.zeros_like(out)
        seen[0], seen[-1], seen[:, 0], seen[:, -1] = True, True, True, True
        for _ in range(60):
            seen = grow(seen, 1) & out
        self.tree_index, self.tree_mask = img, ~seen[1:-1, 1:-1]

    # ---------------------------------------------------------------------------------
    def set_state(self, town):
        """Works out what stands up right now, then the mesh."""
        self.parting = sanctum.parted(town.a) if self.number == sanctum.PLACE[0] else 0
        self.fall = [int(v) & 0x3FF for v in town.a[16:18, pools.FALL]] if self.number == pools.NUMBER else None
        self.engine = self.number == propellers.NUMBER and int(town.a[5, 61]) & 0x3FF == propellers.ENGINE[61, 5][0]
        self.tented = town.roof & 15                      # the tent Max is in, or the house that has no roof in the game (lids.py)
        self.uncovered = town.open
        town = marked(town)
        cover = self.now_cover(town)
        self.cover0 = cover
        if self.number in WOODS:                          # a gap of one square in a roof; scraps of roof off in the dark
            p = np.pad(cover, 1)
            cover = cover | p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            for m in blobs(cover):
                cover = cover & ~m if m.sum() < 10 else cover
        from sf1state import draw_words                   # grey roofs are flat
        roofs = draw_words(self.words((town.a & 0x3FF) | 0x1000, town.b, 0), self.art)
        light = (~np.isin(roofs, (0, 14))).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.45
        grey = np.isin(roofs, (0, 1, 7, 8, 14)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.9
        on = ((town.a & 0x7000) != 0) & light
        ids_ = (town.b & 63)[on & ~grey if (on & ~grey).any() else on]
        self.slate = int(np.bincount(ids_).argmax()) if len(ids_) else 0x0F  # the roof picture used most, for sides drawn plain black
        self.roof_ids = town.b & 63
        dark = np.isin(roofs, (0, 14))
        for ax in (0, 1):                                 # 5 dark pixels each way: shade, not a joint
            dark = np.logical_and.reduce([np.roll(dark, k, ax) for k in range(5)])
        self.light = np.pad(~dark.reshape(self.h, SQ, self.w, SQ).any((1, 3)), PAD, "edge")  # plain tiles, not the edge of a shaded side
        part = lambda c: np.pad(np.isin(roofs, c).reshape(self.h, SQ, self.w, SQ).sum((1, 3)), PAD, "edge")
        stone, paint = part((1, 7, 8)), SQ * SQ - part((0, 14))
        self.flat = np.zeros((self.H, self.W), bool)
        if self.number > 6:                               # a building whose roof is all stone is flat
            for m in blobs(np.pad(cover, PAD)):
                self.flat[m] = stone[m].sum() > 0.9 * paint[m].sum()
        if self.number == 0:                              # only the small house has a sloping roof here
            self.flat[:] = True
            for m in blobs(np.pad(cover, PAD)):
                if not m[:, 13 + PAD :].any() and not m[22 + PAD :].any():
                    self.flat[m] = False
        E = lambda a: np.pad(a, PAD, "edge")
        blocked = (town.a & 0x8000) != 0
        # a door that was shut when the map was first built, and is open now, is a way through and no longer part of the wall
        kind = self.base_kind = np.where(self.doors & ((town.a & 0x0C00) == 0), GROUND, self.first_kind)
        top = self.grey & (kind != LOW) & ~cover                       # wall tops, doorways in them included
        lone = np.zeros_like(top)
        for x0, y0, x1, y1, z in TALL.get(self.number, ()):
            lone[y0:y1, x0:x1] = True
        raised = (top | cover | self.black) & ~lone | top & lone   # a wall that runs up to a tower goes on to it
        blocked = blocked & ~self.standing | self.black
        reach = np.where(cover, np.where(np.isin(town.b & 63, EAVES[self.number]), 16 / SQ, 1.0), self.reach)
        front = ((kind == WALL) & ~self.black & ~self.grey & ~cover & ~lone) | ((town.a & 0x0C00) != 0) & ~cover
        front &= ~self.counter
        for _ in range(3):  # plain-looking pieces of a front, right under the roof and between other pieces of it
            beside = np.zeros_like(front); beside[:, 1:] |= front[:, :-1]; beside[:, :-1] |= front[:, 1:]
            under = np.zeros_like(front); under[1:] = (cover | top & ((town.a & 0x7000) != 0))[:-1]
            front |= beside & under & blocked & (kind == GROUND) & ~raised & ~self.counter
        # rows of front below each top; an open doorway belongs to the front it is in
        beside = np.zeros_like(front); beside[:, 1:] |= front[:, :-1]; beside[:, :-1] |= front[:, 1:]
        both = front | beside & (kind == GROUND) & ~raised & ~blocked
        # pictures that mostly stand where no wall top is above them are woods and cliffs, never part of a front
        self.land = np.zeros_like(front)
        if self.number in WOODS:
            over = np.zeros_like(front)
            for k in range(1, 5):
                over[k:] |= raised[:-k]
            n = town.a & 0x3FF
            wall = (kind == WALL) & ~self.grey & ~cover
            total = np.bincount(n[wall], minlength=0x400)
            self.land = wall & (np.bincount(n[wall & ~over], minlength=0x400) > 0.5 * total)[n] & ((town.a & 0x0C00) == 0)
        face, both = front & ~self.land, both & ~self.land
        self.doorway = np.zeros((self.h, self.w), bool)
        if self.number in TOWER_DOOR:
            self.doorway[TOWER_DOOR[self.number][::-1]] = True
        self.leaf = np.pad(((town.a & 0x0C00) != 0) & ~cover, PAD)
        # steps drawn against a front stay with it, and so do the doors of the circus wagons, high over their wheels
        whole = np.isin(town.a & 0x3FF, [k for t in (stairs.UP[self.number >= 18], stairs.DOWN[self.number >= 18], stairs.MORE.get(self.number, {})) for k in t]) | (self.number in (9, 10))
        if self.number == 8:                              # the hanging over the porch of the church
            whole[24, 7:10] = True
        rows = np.zeros((self.h, self.w), int)
        hung = np.zeros_like(front)                                    # front squares that hang from a top
        for y in range(self.h - 1):
            for x in np.nonzero(raised[y] & ~raised[y + 1])[0]:
                j = y + 1
                while j < self.h and j < y + FRONT.get(self.number, 5) and (face[j, x] or both[j, x] and (j == y + 1 or both[j - 1, x])):
                    j += 1
                while j > y + 1 and not face[j - 1, x] and (not cover[y, x] or not blocked[j - 1, x] and not whole[j - 1, x]):
                    j -= 1                                # an open doorway is no part of the front
                rows[y, x] = j - y - 1
                hung[y + 1 : j, x] = True
        if self.number in DEEP:                           # every house on this map has a front this deep
            roof = (town.a & 0x7000) != 0
            for y, x in np.argwhere(raised[:-3] & roof[:-3] & ~roof[1:-2]):
                k = DEEP[self.number]
                if not cover[y, x] and not blocked[y + 1 : y + 1 + k, x].any():
                    k = 0                                 # an open doorway
                hung[y + 1 : y + 5, x] = np.arange(1, 5) <= k
                rows[y, x] = k
        self.raised, self.reach_now, self.rows = E(raised), E(reach), E(rows)
        self.hung = E(hung) & self.inside
        self.cover, self.stub = E(cover), E(front & ~hung & ~self.soft & ~self.pitch)             # stub: a front with no top, such as an altar
        self.lone = E(lone) & self.inside
        self.walk = E(~blocked & (kind != LOW) & ~cover)
        self.kind = E(kind).copy()
        if self.joined and self.number == 4:
            self.kind[:PAD] = WATERY
        if self.number in HILL and not self.room:         # the squares in front of the cliff are part of it
            (x0, y0, x1, y1), _ = HILL[self.number]
            hill = np.zeros_like(self.stub)
            hill[y0 + PAD : y1 + PAD, x0 + PAD : x1 + PAD] = True
            hill &= ~self.raised
            self.kind[hill], self.stub[hill] = ROCK, False
        self.apart = self.number >= 18 and self.number not in OPEN or self.number in ROPE or self.number in HEADQUARTERS or self.number == 16       # a place of its own: nothing but its own edge beyond it
        built = ~self.inside & self.apart | ~self.inside & (self.raised | self.cover | self.lone | np.isin(self.kind, (WALL, LOW, FENCE)))
        for m in (self.raised, self.cover, self.stub):
            if m is not self.stub or self.number not in SHIPS:     # the railing of the quay goes on
                m[built] = False
        if self.number in SHIPS:                          # and so does the quay
            built[...] = False
        if self.number in ROCKY and not self.room:
            more = (~self.inside | np.pad(self.blank, PAD, "edge")) & (self.kind == WALL)
            self.stub |= more
            built &= ~more
        if self.apart and self.number not in CAVES:       # the sea goes on beyond the edge
            built &= self.kind != WATERY
        self.kind[built] = VOID if self.apart else GROUND if self.number >= 18 and self.number not in WOODS else TREE
        self.kind[self.kind == TREE] = GROUND if self.number >= 18 and self.number not in WOODS else TREE
        if self.number in SEEN and not self.room:         # water goes on past the edge as water
            self.kind[~self.inside & (self.kind == GROUND) & (self.bank.reshape(self.H, 4, self.W, 4).mean((1, 3)) > .9)] = WATERY
        self.built = built
        self.roofed = E((town.a & 0x7000) != 0)           # belongs to a building with a roof, open or closed
        self.indoors = self.roofed.copy()
        if self.number in AUTO:
            room = self._rooms(town) if not self.wild else np.zeros((self.h, self.w), bool)
            self.indoors |= E(room)
            self._usual(town, room, front & ~cover & ~self.land)
        for x0, y0, x1, y1 in ROOMS.get(self.number, ()):
            if self.joined and self.number != 5 and not self.room:
                continue
            self.indoors[y0 + PAD : y1 + PAD, x0 + PAD : x1 + PAD] = True
        if self.room:                                     # whatever the walls of a room enclose is inside, furniture or not
            free, wall = ~self.raised, np.pad(self.raised, ((0, 0), (2, 2)))
            l1, l2, r1, r2 = wall[:, 1:-3], wall[:, :-4], wall[:, 3:-1], wall[:, 4:]
            way_in = self.keep & free & (l1 & r1 | l1 & r2 | l2 & r1)                        # a doorway, one or two squares wide
            out = free & ~self.keep
            while True:
                p = np.pad(out, 1)
                more = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | out) & free & ~way_in
                if (more == out).all():
                    break
                out = more
            self.indoors |= free & ~out
            self.indoors |= self.raised & np.roll(self.indoors & free, -1, 0)              # and so is the front of the wall behind it
        for m in (self.raised, self.cover, self.lone):
            m &= self.keep
        self.stub &= self.own
        if self.number not in ALONE:                      # there the cliffs go on beyond the edge
            self.kind[~self.own & ~self.raised] = GROUND
        self.high = storeys.high(self.number, self.room)
        if self.room:
            self._apart()
        if self.number == grotto.NUMBER and self.room in grotto.ALL:
            grotto.ground(self, PAD)
        if (self.number, self.room) == burrow.PLACE:
            burrow.ground(self, PAD)
        if (self.number, self.room) == belfry.PLACE:      # built by belfry.py; only the floor is the map's
            for m in (self.raised, self.cover, self.lone, self.stub, self.hung, self.leaf):
                m[...] = False
            self.kind[...] = GROUND
            self.own = np.zeros_like(self.own)
            x0, y0, x1, y1 = (int(v) for v in belfry.IN)
            self.own[y0 + PAD : y1 + PAD, x0 + PAD : x1 + 1 + PAD] = True
        if (self.number, self.room) == terraces.PLACE:     # all of it is built by terraces.py; what is blue there is the sky
            for m in (self.raised, self.cover, self.lone, self.stub, self.hung, self.leaf):
                m[...] = False
            self.kind[...] = GROUND
            self.own = np.zeros_like(self.own)
            self.lift = terraces.levels(town, self.lift.shape, PAD)
            self.rounds, self.pieces = [], []
        if self.hills:
            self.hills.clear(self, town)
        if (self.number, self.room) == (hillside.NUMBER, hillside.HOUSE):
            hillside.alone(self, PAD)
        self.front0 = front | lone
        self._battlements(town)
        self._flights(town)
        self._mesh(town)
        self.trees = [(x - PAD + 0.5, y - PAD + 0.97) for y, x in np.argwhere((self.kind == TREE) & ~(self.hills.bare if self.hills else False) & ~self.cover & ~self.raised & (self.own | (self.number not in ALONE + SEEN)))]
        if hasattr(self.hills, "more_trees"):
            self.trees += self.hills.more_trees()
        self.cuts = []                                    # where each stands, and which picture; people step in front of those they can walk to
        if self.standing.any():
            free = (town.a & 0x8000) == 0
            self.cuts = [((x + 0.5, float(self.lift[y + PAD, x + PAD]) + self.soil(x + .5, y + .5), y + (0.3 if free[y, x] else 0.95)), self.cut_ids.index(town.a[y, x] & 0x3FF)) for y, x in np.argwhere(self.standing & ~cover)]
        for x, y, parts in self.figures:
            if not self.cover[y + PAD, int(x) + PAD]:
                self.cuts += [((x, self.stand(int(x), y), y + .8), *q) for q in parts]
        self.extra = []

    def _apart(self):
        """One room by itself: no floor sticks out behind its back wall, and an open tower top has its walls right at the edge."""
        self.own = self.keep.copy()
        R = self.raised | self.hung
        back = self.raised & ~np.roll(self.own, 1, 0)
        for v, u in np.argwhere(back):
            self.own[v, u] = False
            if R[v + 1, u] and not self.walk[v + 1, u] and not self.recess[v - PAD, u - PAD]:
                self.own[v + 1, u] = False
        if (self.number, self.room) == MACHINES:          # plain walls and floor; _machines builds what stands there
            self.fronts = self.hung.copy()                # the staircase still has to know what it runs into
            for m in (self.hung, self.stub):
                m[self.keep] = False
            self.rows[self.keep] = 0
            self.kind[self.keep & (self.kind == LOW)] = GROUND
        if (self.number, self.room) in storeys.CROWNS:    # the wall round it is built by _crown
            x0, y0, x1, y1 = storeys.CROWNS[self.number, self.room][0]
            floor = np.zeros_like(self.own)
            floor[y0 + PAD : y1 + PAD, x0 + PAD : x1 + PAD] = True
            self.own &= floor
            self.rows[...] = 0
            for m in (self.hung, self.raised):
                m[...] = False

    def paint(self, town, tiles, pal):
        return pal[self.drawing(town, tiles, pal)]

    def drawing(self, town, tiles, pal):
        """The texture, as colour numbers: the map as drawn | ground without standing things | a column of wall pictures."""
        town = marked(town)
        from sf1state import draw_words
        w1 = self.words(town.a & (0x8FFF if town.open else 0xFFFF), town.b, town.roof)
        one = lambda k: self.words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0)
        left = draw_words(w1, tiles)
        more = self._keep(left, tiles)
        furniture.doorways(self, left)
        # the game paints the shaded side of a roof plain black; lay its own roof tiles there, the sun does the shading
        slate = draw_words(self.words(np.array([[0x1000]], np.uint16), np.array([[self.slate if self.number in AUTO else SLOPE[self.number]]], np.uint16), 0), tiles)
        roof = np.repeat(np.repeat(self.now_cover(town), SQ, 0), SQ, 1)
        black = (pal[left].sum(2) == 0) & roof
        solid = black.copy()
        for ax in (0, 1):  # black in every direction for 5 pixels: shade, not a joint between tiles
            solid = np.logical_and.reduce([np.roll(solid, k, ax) for k in range(5)])
        for ax in (0, 1):
            solid = np.logical_or.reduce([np.roll(solid, -k, ax) for k in range(5)])
        shade = grow(solid, 2) & black
        left[shade] = np.tile(slate, (self.h, self.w))[shade]
        right = left.copy()
        K = lambda m: np.repeat(np.repeat(m, SQ, 0), SQ, 1)
        flat = K(self.flat[PAD:-PAD, PAD:-PAD])
        left[shade & flat], right[shade & flat] = 0, 0    # between battlements it is simply dark
        right[K((self.base_kind == TREE) & ~self.now_cover(town))] = 3
        right[self.wet[PAD * SQ : -PAD * SQ, PAD * SQ : -PAD * SQ] & ~self.foot] = 3
        if self.number in SKY:                            # the walls of the chasm
            cliff = np.tile(draw_words(one(0x294), tiles), (self.h, self.w))
            m = self.wet[PAD * SQ : -PAD * SQ, PAD * SQ : -PAD * SQ]
            right[m] = cliff[m]
        if self.number in POOL:  # stone below indoor water
            pool = K(np.isin(self.base, POOL[self.number]))
            right[pool & (right == 3)] = 8
        if self.number == 12:  # cliff squares drawn with a strip of sea: all rock, the sea has its own surface
            rock = np.tile(draw_words(one(0x295), tiles), (self.h, self.w))
            sea = K(self.base_kind == ROCK) & np.isin(right, (11, 12))
            right[sea] = rock[sea]
        if self.room and storeys.high(self.number, 0) and self.room in storeys.INSIDE.get(self.number, ()):
            x0, y0, x1, y1 = storeys.ROOMS[self.number][self.room - 1][0]     # the corners of the tower's walls are drawn on the sea
            part = left[y0 * SQ : y1 * SQ, x0 * SQ : x1 * SQ]
            open_ = (self.number, self.room) in storeys.WALLS
            out = np.ones(part.shape, bool) if open_ else np.arange(part.shape[0])[:, None] >= part.shape[0] - 2 * SQ
            out = np.broadcast_to(out, part.shape)
            part[out & np.isin(part, (11, 12))] = 0 if open_ else 8
        if self.room:                                     # a room in a cliff: its walls, drawn plain black, are that cliff
            (x0, y0, x1, y1), parent = storeys.ROOMS[self.number][self.room - 1][:2]
            dx, _, dz = storeys.offset(self.number, self.room)
            walls = (self.raised | self.hung | self._cave())[PAD:-PAD, PAD:-PAD]
            rock = {}
            black = lambda v, u: np.isin(left[v * SQ : v * SQ + SQ, u * SQ : u * SQ + SQ], (0, 14)).mean()
            for y, x in np.argwhere(walls) if not parent and self._cave().any() else ():
                v, u = y + int(dz), x + int(dx)
                if y0 <= y < y1 and x0 <= x < x1:
                    rock[y, x] = v, u, 0 <= v < self.h and 0 <= u < self.w and self.base_kind[v, u] in (ROCK, WALL) and bool(town.a[v, u] & 0x8000) and black(v, u) < 0.5
            some = next(((v, u) for v, u, ok in rock.values() if ok), None)
            for (y, x), (v, u, ok) in rock.items():
                if ok or some:
                    v, u = (v, u) if ok else some
                    at = np.s_[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
                    m = np.isin(left[at], (0, 14))
                    if m.mean() > 0.4:
                        left[at][m] = left[v * SQ : v * SQ + SQ, u * SQ : u * SQ + SQ][m]
        if self.number == changer.PLACE[0]:
            changer.clean(left)
        self._floors(town, left, right, tiles)
        if self.number == changer.PLACE[0]:
            laboratory.clean(right)
        self._sweep(town, right)
        tavern.clean(self.number, left, right)
        if self.number == harbour.NUMBER and not self.room:
            harbour.clean(self.art_now, right)
        if self.number in SHIPS:
            ship.clean(self, self.art_now, right)
        if self.number == abbey.NUMBER and not self.room:
            abbey.clean(self, left, right)
        if self.number == 13:
            statues.clean(right)
            grotto.clean(right, left)
        if self.number == pools.NUMBER and self.hole.any():
            pools.floor(self, right)
        for x, y, name in PIPES.get(self.number, ()):
            right[y - 9 : y + (50 if name == "pipelong" else 31), x - 9 : x + 9] = self.sea[0]
        if (self.number, self.room) == shrine.PLACE:
            shrine.clean(left, right)
        at = lambda a, y, x: a[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
        for x, y in furniture.SIGNS.get(self.number, ()):  # the grass goes on under a sign
            at(right, y, x)[:] = np.bincount(at(self.art_now, y, x).ravel()).argmax()
        for p in self.pieces:                             # and plain ground behind a crate, where its top was drawn
            if p.kind == "crate" and len(p.top) > 1 and not town.a[p.top[0][0], p.x] & 0x8000:
                seen = at(self.art_now, p.top[0][0], p.x)[: p.top[0][1] - 1]
                at(right, p.top[0][0], p.x)[:] = np.bincount(seen.ravel()).argmax()
        if self.number == propellers.NUMBER:
            propellers.floor(right, self.art_now)
        if self.number == 6 and not self.room:            # boards under the stools before the stage, not its carpet
            at(right, 28, 13)[:] = at(right, 28, 12)
        if self.number == 33 and not self.room:           # the flat roof runs on to its parapet
            for x in range(21, 31):
                at(right, 6, x)[:8] = at(right, 7, 27)[:8]
        if self.tent:                                     # grass under the fence and round the yard
            x0, y0, x1, y1 = bigtop.YARD
            for y, x in np.argwhere(bigtop.rails(self.base.shape) | self.refloor | self.turned):
                if x0 <= x < x1 and y0 <= y < y1 and np.isin(at(self.art_now, y, x), (3,)).mean() > 0.12 and self.base[y, x] not in range(0x397, 0x3C8):
                    at(right, y, x)[:] = 3
        if self.number in ON_CARPET:
            x, y, _ = ALTARS[self.number]
            part = right[y * SQ : (y + 1) * SQ + 8, x * SQ - 1 : (x + 1) * SQ + 1]
            part[3:] = np.bincount(at(right, y + 1, x)[12:].ravel()).argmax()
        elif self.number in ALTARS and not self.cover0[ALTARS[self.number][1], ALTARS[self.number][0]]:
            x, y, steps = ALTARS[self.number]             # the wall beside the niche: as it goes on, without the steps drawn on it
            for u, wall, top, edge in ((x - 1, slice(0, 12), 3, (20, 22)), (x + 1, slice(12, 24), 20, (2, 0))):
                seen = at(left, y, u)[2:16, wall]
                at(left, y, u)[:] = np.bincount(seen[~np.isin(seen, (0, 1, 7, 8, 14))]).argmax()
                cell = at(left, y - 1, u)
                cell[:] = cell[:, top : top + 1].copy()
                n = int(self.reach[y - 1, u] * SQ)
                cell[n + 1 :] = at(left, y, u)[0, 0]
                cell[:n, edge[0] : edge[0] + 2], cell[:n, edge[1] : edge[1] + 2] = 0, 1
        if self.number in HILL and not self.room:         # plain rock over the door
            (x0, y0, x1, y1), _ = HILL[self.number]
            for v in range(y0, y1):
                for u in range(x0, x1):
                    at(right, v, u)[:] = at(left, v - 2, u)
        for x0, y0, x1, y1 in OVER.get(self.number, ()):  # the tops of those: plain stone
            y, x = np.mgrid[0 : (y1 - y0) * SQ, 0 : (x1 - x0) * SQ]
            left[y0 * SQ : y1 * SQ, x0 * SQ : x1 * SQ] = np.where((x + y) % 2, 7, 8)
        if self.number == bigtop.HALL:                    # sand up to the canvas, the dark ground beyond it
            y, x = np.mgrid[0 : self.h * SQ, 0 : self.w * SQ]
            m = K(bigtop.canvas(town.a) | np.isin(self.base, (0x26E, 0x323)))
            pick = np.where(bigtop.within((x + .5) / SQ, (y + .5) / SQ), np.tile(draw_words(one(0x3E), tiles), (self.h, self.w)), np.tile(draw_words(one(0x26E), tiles), (self.h, self.w)))
            right[m] = pick[m]
            m = K(bigtop.screens(town.a))
            right[m] = np.where(((y // SQ > 6) & (x // SQ > 8) & (x // SQ < 23)), np.tile(draw_words(one(0x26F), tiles), (self.h, self.w)), np.tile(draw_words(one(0x3E), tiles), (self.h, self.w)))[m]
            circus.clean(left, right, town.a)
        if (self.number, self.room) == belfry.PLACE:      # boards under the walls
            x0, y0, x1, y1 = (int(v) for v in belfry.IN)
            for v in range(y0, y1):
                for u in range(x0, x1 + 1):
                    if town.a[v, u] & 0x8000:
                        at(right, v, u)[:] = draw_words(one(0x2A), tiles)
        merlon = None
        if len(self.merlons):                             # plain stone where the blocks were drawn; _blocks puts them up
            y, x = self.merlons[0]
            merlon = at(left, y, x).copy()
            for y, x in np.argwhere(self.zone):
                at(left, y, x)[: SQ if self.raised[y + 1 + PAD, x + PAD] else int(round(self.reach_now[y + PAD, x + PAD] * SQ))] = self.cap_index
        if self.room and self.number < 18 and self.room not in storeys.INSIDE.get(self.number, ()):                # under the walls of a room lies plain floor, not a slice of a carpet
            I = np.s_[PAD:-PAD, PAD:-PAD]
            own, walk = self.own[I], self.walk[I]
            under = (self.raised | self.hung)[I] & own & ~walk
            pick = np.argwhere(own & walk & ~(self.raised | self.hung)[I] & (self.base == 0x2A))      # the lit one
            if under.any() and len(pick):
                y, x = pick[0]
                for v, u in np.argwhere(under):
                    right[v * SQ : v * SQ + SQ, u * SQ : u * SQ + SQ] = right[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ].copy()
        if self.number in HEADQUARTERS:                   # floor under the walls, black behind them
            I = np.s_[PAD:-PAD, PAD:-PAD]
            wall, walk = (self.raised | self.hung)[I], self.walk[I]
            floor, dark = (draw_words(one(k), tiles) for k in HEADQUARTERS[self.number])
            for y, x in np.argwhere(wall):
                behind = y == 0 or not (wall | walk)[y - 1, x] and np.isin(at(left, y - 1, x), (0, 14)).mean() > 0.95
                right[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = dark if self.raised[I][y, x] and behind else floor
        if (self.number, self.room) == MACHINES:          # nothing but floor under the machines
            x0, y0, x1, y1 = storeys.ROOMS[self.number][self.room - 1][0]
            right[y0 * SQ : y1 * SQ, x0 * SQ : x1 * SQ] = np.tile(draw_words(one(0x2A), tiles), (y1 - y0, x1 - x0))
        col = np.zeros((self.h * SQ, SQ), left.dtype)
        put = lambda row, k, n=1: col.__setitem__(np.s_[row * SQ : (row + n) * SQ], np.tile(draw_words(one(k), tiles), (n, 1)))
        u = getattr(self, "usual", None)
        put(0, u[2] if u else OUTSIDE[self.number], 8)
        if self.number in TOWER_STONE and self.room in storeys.INSIDE.get(self.number, ()):   # a floor of the tower, seen from outside
            x, y = TOWER_STONE[self.number]
            col[: 8 * SQ] = np.tile(left[y * SQ : (y + 2) * SQ, x * SQ : (x + 1) * SQ], (4, 1))
        if self.number in (4, 6):  # the plaster without the seams at the edge of its square
            col[: 8 * SQ] = np.tile(col[6:18, 6:18], (16, 2))
        put(8, u[3] if u else INSIDE.get(self.number, 0x1B), 2)
        landing = HEADQUARTERS.get(self.number)
        col[10 * SQ : 11 * SQ], col[11 * SQ : 12 * SQ] = self.cap_index, 3
        edge = np.concatenate([left[:2].ravel(), left[-2:].ravel(), left[:, :2].ravel(), left[:, -2:].ravel()])
        if self.apart:
            c = np.bincount(edge)
            col[11 * SQ : 12 * SQ] = c.argmax() if c.max() > len(edge) * 0.4 else 0
        put(12, u[3] if u else 0x295 if self.number == 0 else INSIDE.get(self.number, 0x1B), 2)
        put(14, u[1] if u else 0x33)
        col[15 * SQ : 16 * SQ] = 0                        # dark
        if merlon is not None:                            # a battlement's block: its top, and its front
            i = np.arange(SQ) * 14 // SQ + self.merlon_at
            col[16 * SQ : 17 * SQ] = merlon[np.arange(SQ) * 14 // SQ][:, i]
            col[17 * SQ : 18 * SQ] = merlon[15 + np.arange(SQ) * 8 // SQ][:, i]
        for _, x0, y0, x1, y1 in FIRES.get(self.number, ()):   # the drawn flames make way for moving ones (townscene.py)
            part = left[int(y0 * SQ) : int(y1 * SQ), int(x0 * SQ) : int(np.ceil(x1 * SQ))]
            part[np.isin(part, (5, 9, 10, 15))] = 14
        for a, b, c, d in self._torches():
            v, u = int(round(b * SQ)), int(round(a * SQ))
            part = left[v : int(round(d * SQ)), u : int(round(c * SQ))]
            around = left[v : v + SQ // 2, max(u - 8, 0) : u + 16]
            part[:] = np.bincount(around.ravel()).argmax() if self.number != 34 else 8
        if self.number in PORTALS:                        # a beam, the closed door as drawn, and the sand of the path
            x, y = PORTALS[self.number]
            i = np.arange(SQ)
            col[18 * SQ : 19 * SQ] = np.where((i[:, None] // 2 + i[None] // 9) % 5 == 0, 13, np.where(i[None] % 12 < 2, 6, 5))
            shut = self.words(np.array([[0x400 | int(self.base[y + 1, x])]], np.uint16), np.array([[0x400]], np.uint16), 0)
            col[19 * SQ : 20 * SQ] = draw_words(shut, tiles)
            col[20 * SQ : 21 * SQ] = np.bincount(left[(y + 2) * SQ : (y + 3) * SQ, x * SQ : (x + 1) * SQ].ravel()).argmax()
        if self.hills:
            self.hills.paint(left, right)
        return np.concatenate([left, right, col] + more, 1).astype(np.uint8)

    def _keep(self, left, tiles):
        """Moves the drawings of furniture off the walls: extra columns of the texture that hold them."""
        from sf1state import draw_words
        kept = getattr(self, "kept", None)
        if not kept:
            return []
        at = lambda x, y: np.s_[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
        more = [np.zeros((self.h * SQ, SQ), left.dtype) for _ in range((len(kept) - 1) // self.h + 1)]
        for spot, k in kept.items():
            cell = more[k // self.h][(k % self.h) * SQ : (k % self.h + 1) * SQ]
            if spot is None:
                cell[: SQ // 2, : SQ // 2], cell[: SQ // 2, SQ // 2 :], cell[SQ // 2 :] = 15, 13, 8
            elif (self.number, *spot) in LENT:
                what = LENT[self.number, *spot]           # a picture of a roof has its number in the upper half
                cell[:] = draw_words(self.words(np.array([[what & 0xFFFF]], np.uint16), np.array([[what >> 16]], np.uint16), 0), tiles)
            else:
                cell[:] = left[at(*spot)]
        new = {}
        for (x, y), what in self.plaster.items():
            if self.cover0[y, x]:                         # a roof lies over it now, and this is its picture
                continue
            if what is None:
                what = (x, y) if self.number >= 18 else None
                new[x, y] = left[at(*what)].copy() if what else draw_words(self.words(np.array([[0x1A]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
            else:
                new[x, y] = left[at(*what)].copy() if isinstance(what, tuple) else what
        for (x, y), picture in new.items():
            left[at(x, y)] = picture
        return more

    def _torches(self):
        """Flames drawn on walls: left, top, right, bottom on the map."""
        return [(x / SQ, y / SQ, (x + 10) / SQ, (y + 10) / SQ) for x, y in TORCHES.get(self.number, ())] + [(x + 10 / 24, y + 1.0, x + 14 / 24, y + 1.25) for x, y in CANDLES.get(self.number, ())]

    def _sweep(self, town, right):
        """Bare floor under the round things, also where their pictures reach over the edge of their own squares."""
        if not self.rounds:
            return
        reach = np.zeros(right.shape, bool)
        for name, x, y in self.rounds:
            w, h = rounds.SIZE.get(name, (1, 1))
            m = grow(np.pad(rounds.outline(name, w, h, 12), 3), 3)
            v, u = np.nonzero(m)
            v, u = v + y * SQ - 15, u + x * SQ - 3
            ok = (v >= 0) & (v < reach.shape[0]) & (u >= 0) & (u < reach.shape[1])
            reach[v[ok], u[ok]] = True
            reach[y * SQ : (y + h) * SQ, x * SQ : (x + w) * SQ] = True
        touched = reach.reshape(self.h, SQ, self.w, SQ).any((1, 3))
        clean = ~touched & ((town.a & 0x8000) == 0) & (self.base_kind == GROUND) & ~self.now_cover(town)
        if self.number in BARE:
            clean = ~touched & (self.base == BARE[self.number])
        for y, x in np.argwhere(touched):
            for r in (1, 2, 3, 5):
                y0, x0 = max(y - r, 0), max(x - r, 0)
                near = np.argwhere(clean[y : y + 1, x0 : x + r + 1]) + (y, x0)      # to the left and right first: a carpet begins further down
                if not len(near):
                    near = np.argwhere(clean[y0 : y + r + 1, x0 : x + r + 1]) + (y0, x0)
                if len(near):
                    break
            if not len(near):
                continue
            ids_ = self.base[near[:, 0], near[:, 1]]
            v, u = near[np.argmax(ids_ == np.bincount(ids_).argmax())]
            at = np.s_[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
            m = reach[at]
            right[at][m] = right[v * SQ : v * SQ + SQ, u * SQ : u * SQ + SQ][m]

    def _usual(self, town, room, front):
        """The pictures this map uses most for walls and floors, outdoors and in: maps from 18 on have blocks of their own."""
        n, open_ = town.a & 0x3FF, ((town.a & 0x8C00) == 0) & ~self.grey
        front = front & (n > 1)                           # a chest is no wall
        above = np.roll(room, 1, 0) | np.roll(room, -1, 0)
        dark = np.isin(self.art_now, (0, 14)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.7
        dark |= np.isin(self.art_now, (11, 12)).reshape(self.h, SQ, self.w, SQ).mean((1, 3)) > 0.5
        def most(m, other):
            v = n[m & ~dark]
            return int(np.bincount(v).argmax()) if len(v) else other
        def plain(m, other):                              # the plainest of the common ones, not the bricks at a corner or a tuft of grass
            many = np.bincount(n[m & ~dark], minlength=0x400)
            if not many.any():
                return other
            even = lambda k: max((np.bincount(self.art_now[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ].ravel()).max() for y, x in np.argwhere(n == k)[:1]), default=0)
            return int(max(np.nonzero(many >= 0.35 * many.max())[0], key=even))
        self.usual = None
        if self.number >= 18 or self.number in ROPE:
            out = plain(open_ & ~room, most(open_, 0))
            in_ = 0x1E if self.number == 32 else most(open_ & room, out)  # Waral's sandy yards are walled in like rooms
            wall = most(front & ~above, most(front, out))
            wall = PLASTER.get(self.number, plain(front & ~above, wall))
            self.usual = out, in_, wall, wall if self.number == 37 else INROOM[self.number] if self.number in INROOM else most(front & np.roll(room, -1, 0) & ~np.roll(room, 1, 0), most(front & above, wall))

    def _floors(self, town, left, right, tiles):
        """Lays plain ground under everything that stands up, carried on from the nearest open ground."""
        from sf1state import draw_words
        I = np.s_[PAD:-PAD, PAD:-PAD]
        n, inside = town.a & 0x3FF, self.indoors[I].copy()
        if self.number in AUTO:                           # and under the walls round it, down to where their fronts stand
            for _ in range(5):                            # the upper part of a front that a room looks at
                inside[:-1] |= inside[1:] & self.hung[I][1:] & self.hung[I][:-1]
            for _ in range(2):
                inside[1:] |= inside[:-1] & self.raised[I][1:]
            for d in (1, -1):
                inside |= np.roll(inside, d, 1) & self.raised[I]
        # a room's floor runs on to the back of its front wall, which stands on the squares below the drawn top
        inside[1:] |= inside[:-1] & self.raised[I][:-1] & (self.rows[I][:-1] > 0)
        # the way through a deep front: the room's floor goes on to the doorstep, not the picture of the front
        way = np.zeros_like(inside)
        side = self.hung[I] & ~self.cover[I]
        for y, x in np.argwhere(self.walk[I] & ~side):
            row = side[y]
            l = next((q for q in range(x - 1, max(x - 4, -1), -1) if row[q]), None)
            r = next((q for q in range(x + 1, min(x + 4, self.w)) if row[q]), None)
            way[y, x] = l is not None and r is not None and not row[l + 1 : r].any()
        for y in range(1, self.h):                        # only where it leads on from a room
            way[y] &= ((town.a[y] & 0x0C00) != 0) | np.isin(n[y], GATE_FLOOR if self.number == 0 else [])
            way[y] &= inside[y - 1] | way[y - 1] | self.raised[I][y - 1] & inside[y - 2]
        inside |= way
        if self.room:                                     # a room beside the map has no ground outside
            inside |= self.own[I]
        need = way | (self.raised | self.cover | self.stub | self.hung | self.lone)[I] | (self.base_kind == LOW) | self.standing | self.refloor | np.isin(n, GATE_FLOOR if self.number == 0 else COLUMN_FOOT if self.number in (2, 3) else [])
        block = lambda k: draw_words(self.words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
        most = lambda img: int(np.bincount(img.ravel(), minlength=64).argmax())
        u = getattr(self, "usual", None)
        OUT, IN = u[:2] if u else (0x3C, 0x33)
        if self.number in VAULTS:
            OUT, IN = VAULTS[self.number]
        plain = {} if u else {most(block(k)): k for k in (0x3C, 0xD3, 0x3F)}
        pick = np.full(n.shape, -1)
        for y, x in np.argwhere(~need & ~self.blank):
            if self.base_kind[y, x] in (TREE, WATERY):
                deep = self.number in AUTO and self.base_kind[y, x] == WATERY and self.number not in ALONE
                pick[y, x] = n[y, x] if deep else IN if inside[y, x] else OUT
            elif self.base_kind[y, x] == GROUND and not self.standing[y, x]:
                m = most(left[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ])
                pick[y, x] = 0x2DF if self.number in (2, 3) and n[y, x] in PAVING[2] and n[y, x] not in COLUMN_FOOT else IN if inside[y, x] and (self.number in (4, 6) or m not in plain and n[y, x] < 0x294 and not u) else plain.get(m, n[y, x])
        for _ in range(10):  # spread, below first: that is the ground a front stands on
            for dy, dx in ((1, 0), (0, 1), (0, -1), (-1, 0)):
                p, q = np.pad(pick, 1, constant_values=-1), np.pad(inside, 1, "edge")
                src = p[1 + dy : p.shape[0] - 1 + dy, 1 + dx : p.shape[1] - 1 + dx]
                same = q[1 + dy : q.shape[0] - 1 + dy, 1 + dx : q.shape[1] - 1 + dx] == inside
                pick = np.where((pick < 0) & same, src, pick)
        if self.number == 0:
            pick[5:7, 29] = IN                             # through the door of the tower
        if self.number == 7:
            pick[13, 10:17] = pick[12, 11] = IN                              # not the edge of the carpet once more
        if self.number == 8:
            pick[24:28, [6, 10]] = OUT                       # under the columns beside the porch
            pick[17:19, 7:10], need[17:19, 7:10] = 0x2A, True            # planks go on under the arch to the nave
        if self.number in (2, 3, 32, 40):                 # plain ground under palms and dead trees, not the water or paving beside them
            pick[self.standing] = STANDING[self.number][1][0]
        camp.grass(self.site, pick)
        engine.grass(self.site, pick)
        story.grass(self.site, pick)
        icerooms.grass(self.number, town, pick)
        if not self.room:
            stakes.grass(self.number, pick, self.refloor)
        pick[pick < 0] = np.where(inside[pick < 0], IN, OUT)
        art = {int(k): block(int(k)) for k in np.unique(pick[need])}
        for y, x in np.argwhere(need):
            right[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = art[int(pick[y, x])]
        # walls stand 4/3 of a square south of where they are drawn: behind a building the ground outside goes on that far
        R, room = self.raised[I], self.indoors[I]
        even = {}                                         # the plainest picture of each colour of ground
        if u:
            for k in np.unique(n[self.walk[I] & (self.base_kind == GROUND)]):
                c = np.bincount(block(int(k)).ravel())
                if c.max() > even.get(int(c.argmax()), (0, 0))[0]:
                    even[int(c.argmax())] = int(c.max()), int(k)
            even = {c: k for c, (_, k) in even.items()}
        for y, x in np.argwhere(R[1:] & ~R[:-1] & ~room[:-1] & ~self.hung[I][:-1]) + (1, 0):
            k = int(pick[y - 1, x])
            if inside[y - 1, x] or self.base_kind[y - 1, x] in (WALL, LOW, FENCE) or most(block(k)) == most(block(OUT)):
                k = OUT
            ground = block(k if k == OUT and self.number in VAULTS else even.get(most(block(k)), k))
            right[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = ground
            back = right[(y - 1) * SQ : y * SQ, x * SQ : x * SQ + SQ]
            if self.base_kind[y - 1, x] == GROUND and not self.standing[y - 1, x] and (back[: SQ // 2] == most(ground)).mean() > 0.9:
                back[SQ // 2 :] = ground[SQ // 2 :]       # the tufts drawn along the foot of the wall that has moved
            if y + 1 < self.h and self.recess[y, x] != 1:
                right[(y + 1) * SQ : (y + 1) * SQ + 8, x * SQ : x * SQ + SQ] = ground[:8]
        for x0, y0, x1, y1, _ in STILTS.get(self.number, ()):       # a ledge of planks behind the house, not water
            right[y0 * SQ + 8 : (y0 + 1) * SQ + 8, x0 * SQ : x1 * SQ] = np.tile(block(n[22, 32]), (1, x1 - x0))
        if self.number in CAVES:                          # under all of the rock, not the picture of the stairs or of black rock
            near = grow(self.walk[I], 1) | grow(self.walk[I], 2) & ~grow(self.base_kind == WATERY, 1)
            for y, x in np.argwhere(self.under | (n < 2)):       # and under the chests
                right[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = block(4) if near[y, x] else 14
            part = lambda m: m.reshape(self.h, SQ, self.w, SQ).mean((1, 3))
            lake = (self.base_kind == WATERY) & (part(np.isin(self.art_now, (11, 12))) == 0)
            wall = lake & (np.pad(self.hung[I], ((1, 0), (0, 0)))[:-1] & (self.standing | (part(self.foot) > 0)) | (part(self.foot) > .2))
            loose = self.foot & np.repeat(np.repeat(lake & ~wall, SQ, 0), SQ, 1)
            right[loose] = 3                              # and none of it lies on the water by itself
            for y, x in np.argwhere(wall):                # the foot of the rock goes down into the water
                right[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = block(0x29E)
            for y, x in np.argwhere(self.raised[I]):      # and no strip of floor on top of it
                left[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = 14
        if self.number in VAULTS:                         # under the walls: the floor of the hall, not its carpets or water
            for y, x in np.argwhere(R | self.hung[I]):
                at = np.s_[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
                if y == 0 or n[y - 1, x] == OUT:
                    right[at] = block(OUT)
                elif np.isin(right[at], (2, 3, 11, 12)).mean() > 0.4:
                    right[at] = block(IN)

    def _rooms(self, town):
        """Floors nobody can walk to from outside except through a doorway, and that show no grass or sand."""
        blocked = (town.a & 0x8000) != 0
        side = lambda m, d: np.roll(m, d, 1)
        door = (town.a & 0x0C00) != 0
        gap = ~blocked & side(blocked, 1) & side(blocked, -1)
        free = ~self.grey & ~gap & ~door
        green = grow(np.isin(self.base_kind, (TREE, WATERY)), 1)
        label, out = np.zeros(blocked.shape, int), np.zeros(blocked.shape, bool)
        for n, (y, x) in enumerate(np.argwhere(free & ~blocked), 1):
            if label[y, x]:
                continue
            todo, seen = [(y, x)], []
            label[y, x] = n
            while todo:
                v, u = todo.pop()
                seen.append((v, u))
                if blocked[v, u]:
                    continue                      # furniture and wall fronts belong to the room but do not lead on
                for dv, du in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                    q = v + dv, u + du
                    if 0 <= q[0] < self.h and 0 <= q[1] < self.w and not label[q] and free[q]:
                        label[q] = n
                        todo.append(q)
            i = tuple(np.array(seen).T)
            walk = ~blocked[i]
            if self.field[i][walk].mean() < 0.15 and not (self.number in YARDS and (green[i].sum() > 3 or len(seen) > 300)):
                out[i] = True
        return out | gap & (np.roll(out, 1, 0) | np.roll(out, -1, 0))

    def now_cover(self, town):
        if town.open:
            return np.zeros(town.a.shape, bool)
        return ((town.a & 0x7000) != 0) & ((town.a & 0x7000) != town.roof)

    def tree_picture(self, pal):
        return np.dstack([pal[self.tree_index], self.tree_mask * np.uint8(255)])

    # mesh ------------------------------------------------------------------------------
    def uv(self, X, Y):
        """Texture place for picture coordinates given in squares."""
        kept = getattr(self, "kept", ())                  # see _keep
        return np.stack([X / (2 * self.w + 1 + ((len(kept) - 1) // self.h + 1 if kept else 0)), Y / self.h], -1)

    def _nodes(self):
        """Extra height at square corners: sloping roofs and rock."""
        z = np.zeros((self.H + 1, self.W + 1), np.float32)
        node = lambda m: ~grow(~np.pad(m, ((0, 1), (0, 1)), "edge") , 0)
        def corner_depth(m, most):
            c = np.ones((self.H + 1, self.W + 1), bool)
            p = np.pad(m, 1)
            for a in (0, 1):
                for b in (0, 1):
                    c &= p[a : a + self.H + 1, b : b + self.W + 1]
            return depth_in(c, most)
        slope = np.zeros_like(z)                          # filled in by _roofs
        rock = corner_depth(self.kind == ROCK, 2 if self.number in RELIEF else 8).astype(np.float32)
        Y, X = np.mgrid[0 : self.H + 1, 0 : self.W + 1]
        rough = 0.35 * np.sin(X * 2.3 + Y * 1.7) + 0.25 * np.sin(X * 5.1 - Y * 3.1)
        rock = np.where(rock > 0, rock * 0.8 + rough, 0)
        if self.number in HILL and not self.room:         # it comes forward over its door, and is as high there as the walls beside it
            (x0, y0, x1, y1), _ = HILL[self.number]
            for j in range(0, y1 + 1):
                for i in range(x0 - 1, x1 + 1):
                    want = 2.75 + 0.42 * (y1 - j) + 0.6 * rough[j + PAD, i + PAD]
                    if i >= x1 - 1:
                        want = min(want, self.high + 0.45 - 0.25 * (i == x1))
                    if i < x0:
                        want *= 0.7 if j < y1 else 0.45
                    rock[j + PAD, i + PAD] = max(rock[j + PAD, i + PAD], want)
            # the rock on both sides of it is nearly as high, and all of it goes on past the edge of the map (vista.py)
            peak = max(float(rock[PAD, x0 + PAD : x1 + PAD].mean()), 1.0)
            for j in range(-RIM, y1 + 3):
                for i in list(range(-RIM, x0)) + list(range(x1, self.w)):
                    q = max(j, 0) + PAD, max(i, 0) + PAD
                    if rock[q] <= 0:
                        continue
                    if i < x0:
                        want = (peak - .3 * (x0 - i)) * np.clip((y1 + 3 - j) / 9, .2, 1)
                    else:
                        want = 2.3 + .75 * max(1 - j, 0) if j < 2 else 0
                    rock[j + PAD, i + PAD] = max(rock[q], want + .8 * rough[j + PAD, i + PAD])
            for j in range(-RIM, 0):
                for i in range(x0, x1):
                    rock[j + PAD, i + PAD] = rock[PAD, i + PAD] + .5 * rough[j + PAD, i + PAD]
            rock[y1 + 2 + PAD : y1 + 4 + PAD, PAD - RIM] = WATER - .1       # there the lake begins outside
            # the land outside has a corner at every second square only
            a = PAD - RIM
            rock[a, a + 1 : -a - 1 : 2] = (rock[a, a : -a - 2 : 2] + rock[a, a + 2 : -a : 2]) / 2
            rock[a + 1 : -a - 1 : 2, a] = (rock[a : -a - 2 : 2, a] + rock[a + 2 : -a : 2, a]) / 2
        return slope, rock

    def _steps_of_rock(self):
        """Where rock on a higher level meets lower rock, the higher one has a dark side."""
        out, house = [], self.hills.house
        for y, x in np.argwhere(self.raised[:-1, :-1]):
            for v, u in ((y + 1, x), (y, x + 1)):
                a, b = float(house[y, x]), float(house[v, u])
                if not self.raised[v, u] or not abs(a - b) > .01:
                    continue
                X, z0, z1 = x - PAD, float(self.Z0[y, x]), float(self.Z1[y, x])
                p, q = ((X, z1), (X + 1, z1)) if v > y else ((X + 1, z0), (X + 1, z1))
                if a < b:
                    p, q = q, p
                n = (0, 0, 1 if a > b else -1) if v > y else (1 if a > b else -1, 0, 0)
                lo, hi = min(a, b) + float(self.tall[y, x]), max(a, b) + float(self.tall[y, x])
                uv = self.uv(np.float32(X + .5), np.float32(y - PAD + .5))
                c = [(s[0], h, s[1], *n, float(uv[0]), float(uv[1])) for s, h in ((p, hi), (p, lo), (q, lo), (q, hi))]
                out += [c[0], c[1], c[2], c[0], c[2], c[3]]
        return [np.array(out, np.float32).reshape(-1, 8)] if out else []

    def _flights(self, town):
        """The staircases one can see now, and where each leads."""
        self.flights, self.well = [], np.zeros((self.H, self.W), bool)
        if town.open:
            return
        free = (town.a & 0x8000) == 0
        for (x, y), (up, side) in stairs.find(self.number, self.base, free).items():
            j, i = y + PAD, x + PAD
            if self.cover[j, i] or not self.own[j, i]:
                continue
            around = {d: (j + d[1], i + d[0]) for d in (stairs.E, stairs.W, stairs.N)}
            d = stairs.direction(up, side, {k: bool(self.raised[q]) for k, q in around.items()}, {k: not self.walk[q] for k, q in around.items()}, bool(getattr(self, "fronts", self.hung)[around[stairs.N]]))
            self.flights.append(stairs.Flight(x, y, up, d, self.high if up else 1.9, float(self.lift[y + PAD, x + PAD]) if self.number in (13, 34) and not self.room else self.soil(x + .5, y + .5)))
            self.flights[-1].bare = storeys.linked(self.number, x, y)     # the floor it leads to is there: no made-up doorway
            self.well[j, i] = not up

    def _mesh(self, town):
        parts = []
        self.slope, self.rock = self._nodes()
        ys, xs = np.mgrid[0 : self.H, 0 : self.W]
        bank = getattr(self, "banks", self.bank)
        hole = getattr(self, "hole", np.zeros((self.H, self.W), bool))
        shore = bank.reshape(self.H, 4, self.W, 4).max((1, 3)) > 0
        shore |= grow(shore, 1) & np.isin(self.kind, (GROUND, WATERY, TREE))
        shore &= self.kind != ROCK
        rise = getattr(self, "rise", None)                # the overworld's hills and mountains, at quarter squares
        if rise is not None:
            r = np.maximum.reduce([rise[:-1, :-1], rise[1:, :-1], rise[:-1, 1:], rise[1:, 1:]])
            shore |= r.reshape(self.H, 4, self.W, 4).max((1, 3)) > 0
        near = grow(shore, 2)
        foot = np.where(near, self.low - 1.0, 0.0).astype(np.float32)
        if self.room and self.room not in storeys.INSIDE.get(self.number, ()):  # an upper floor's outer walls go down to the ground
            foot[...] = -max(0.0, storeys.offset(self.number, self.room)[1])
        C4 = ((0, 0), (0, 1), (1, 1), (1, 0))
        e = np.float32(0.02)
        # the ground, everywhere
        well = getattr(self, "well", np.zeros_like(shore))
        m = ~shore & self.own & ~well & ~hole
        y, x = ys[m], xs[m]
        t = [self.uv(np.where(self.built[m], 2 * self.w + 0.5, self.sx[m] + self.w + e + cx * (1 - 2 * e)),
                     np.where(self.built[m], 11.5, self.sy[m] + e + cy * (1 - 2 * e))) for cx, cy in C4]
        isrock = self.kind[m] == ROCK
        short = (self.number not in (circus.HALL, 13, 32, 33, abbey.NUMBER, *SHIPS)) & (self.lift[y, x] > 0) & (self.lift[np.minimum(y + 1, self.H - 1), x] == 0)  # a raised floor ends inside the wall round it
        for u, v0, _ in self.steps:
            short &= x != u + PAD
        p = np.stack([np.stack([x + cx - PAD, self.rock[y + cy, x + cx] * isrock + self.lift[y, x], y + np.where(short, 0.4, 1.0) * cy - PAD], -1) for cx, cy in C4], 1).astype(np.float32)
        parts.append(self._facing(p, np.stack(t, 1)))
        if self.number == 33 and (self.lift[y, x] > 0).any():     # what one sees through the doors under the flat roof
            up = self.lift[y, x] > 0
            parts.append(self._facing(p[up] - np.float32([0, LIFTS[33][0], 0]), np.stack(t, 1)[up]))
        if short.any():                                   # and the lower ground runs on to the foot of that wall
            v, u = y[short], x[short]
            q = [np.stack([u + cx - PAD, 0.0 * u, v + 0.4 + 0.6 * cy - PAD], -1) for cx, cy in C4]
            parts.append(self._facing(np.stack(q, 1).astype(np.float32), np.stack([self.uv(self.sx[v + 1, u] + self.w + e + cx * (1 - 2 * e), self.sy[v + 1, u] + e + cy * 0.5) for cx, cy in C4], 1)))
        # banks and sea bed: 4 x 4 per square
        by, bx = np.nonzero(shore & self.own & ~well & ~hole)
        if len(by):
            d = np.pad(bank, 1, "edge")
            corner = (d[:-1, :-1] + d[1:, :-1] + d[:-1, 1:] + d[1:, 1:]) / 4
            low = np.repeat(np.repeat(self.low, 4, 0), 4, 1)
            low = np.pad(low, ((0, 1), (0, 1)), "edge")
            hgt = np.where(corner > 0, (BED + low * (corner > 0.5)) * corner * corner * (3 - 2 * corner), 0)
            if rise is not None:
                hgt = hgt + rise
            gy, gx = np.gradient(hgt, 0.25)
            N = np.dstack([-gx, np.ones_like(gx), -gy]); N /= np.linalg.norm(N, axis=2, keepdims=True)
            fy, fx = (by[:, None] * 4 + np.repeat(np.arange(4), 4)).ravel(), (bx[:, None] * 4 + np.tile(np.arange(4), 4)).ravel()
            sx, sy = self.sx[fy // 4, fx // 4], self.sy[fy // 4, fx // 4]
            P, T = [], []
            for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0)):
                P.append(np.stack([(fx + cx) / 4 - PAD, hgt[fy + cy, fx + cx], (fy + cy) / 4 - PAD], -1))
                T.append(self.uv(np.clip(sx + (fx % 4 + cx) / 4, sx + .02, sx + .98) + self.w, np.clip(sy + (fy % 4 + cy) / 4, sy + .02, sy + .98)))
            parts.append(quads(np.stack(P, 1).astype(np.float32), N[fy, fx], np.stack(T, 1)))
        if self.number in ALONE:
            parts.append(self._skirts(shore))
        walls = self._walls(foot)
        if self.number in CAVES:                          # the rock has no outer side: past the map's edge everything is dark
            v = np.concatenate(walls).reshape(-1, 3, 8)
            x, z, side = v[:, :, 0], v[:, :, 2], np.abs(v[:, 0, 4]) < 0.5
            walls = [v[~(side & ((x < 0.01).all(1) | (x > self.w - 0.01).all(1) | (z < 0.6).all(1) | (z > self.h - 0.01).all(1)))].reshape(-1, 8)]
        parts += breach.build(self, walls, PAD) + breach.ruin(self)
        if self.room and (self.raised & self.own).any():
            parts += self._seams()
        if (self.number, self.room) == MACHINES:
            parts += self._machines()
        parts = openings.cut(self, camp.trim(self, parts)) + openings.build(self) + self._boxes(foot) + camp.build(self, PAD, getattr(self, "high", 0)) + lids.build(self) + keep.build(self) + engine.build(self, PAD)
        parts += self._steps()
        if (self.number, self.room) in storeys.CROWNS:
            parts += self._crown(*storeys.CROWNS[self.number, self.room])
        if self.number in THRONES:
            seat = self._throne(*THRONES[self.number])
            for v in seat:
                v.reshape(-1, 8)[:, 1] += self.lift[THRONES[self.number][1] + 1 + PAD, THRONES[self.number][0] + 1 + PAD]
            parts += seat
        if self.number in ALTARS:
            parts += self._altar(*ALTARS[self.number])
        if self.number in HILL and not self.room:
            parts += self._hill(*HILL[self.number])
        parts += self._blocks()
        for name, x, y in getattr(self, "rounds", ()):
            j, i = y + PAD, x + PAD
            if self.own[j, i] and not self.cover[j, i]:
                dx, dy = np.subtract(self.kept_at(self.kept[x, y]), (x, y)) if (self.number, x, y) in LENT else (0, 0)
                parts.append(rounds.build(name, x, y, lambda X, Y: self.uv(np.float32(X + dx), np.float32(Y + dy)), float(self.lift[j + 2 * (name == "mast40"), i])))
        for x, y, name in PIPES.get(self.number, ()):
            if not self.cover[y // SQ + PAD, x // SQ + PAD]:
                parts.append(rounds.build(name, x / SQ, y / SQ, lambda X, Y: self.uv(np.float32(X), np.float32(Y))))
        if self.number == pools.NUMBER and hole.any():
            parts += pools.build(self, PAD)
        if self.tent and self.own[bigtop.AREA[1] + PAD, bigtop.AREA[0] + PAD]:
            parts += bigtop.build(self) + bigtop.fence(self)
        if self.number == bigtop.HALL:
            parts += bigtop.hall(self) + circus.build(self, town.a)
        if (self.number, self.room) == belfry.PLACE:
            parts += belfry.build(self)
        if (self.number, self.room) == terraces.PLACE:
            parts = terraces.build(self, town)
        elif self.number == terraces.PLACE[0] and self.room in terraces.PIPE:
            parts += terraces.pipe(self, PAD)
        if self.number == harbour.NUMBER and not self.room:
            parts += harbour.build(self)
        if self.number in SHIPS:
            parts += ship.build(self)
        if self.number == abbey.NUMBER and not self.room:
            parts += abbey.build(self, PAD, PITCH, EAVE, town)
        if self.number == 13:
            parts += classroom.build(self, PAD)
        if self.number == 13 and not self.room:
            parts += laboratory.build(self, PAD) + statues.build(self, PAD)
        if (self.number, self.room) == sanctum.PLACE:
            parts += sanctum.build(self, self.parting)
        if self.number == grotto.NUMBER and self.room in grotto.ALL:
            parts += grotto.build(self)
        if (self.number, self.room) == burrow.PLACE:
            parts += burrow.build(self)
        if (self.number, self.room) == changer.PLACE:
            parts += changer.build(self)
        if (self.number, self.room) == shrine.PLACE:
            parts += shrine.build(self, self.words_picture(town))
        self.fires = self._hearths() + (shrine.fires() if (self.number, self.room) == shrine.PLACE else [])
        if self.number in PORTALS:
            parts += self._portal(*PORTALS[self.number])
        # fences: a thin rail
        for y, x in np.argwhere(self.kind == FENCE):
            X, Z, s, q = x - PAD, y - PAD, self.sx[y, x], self.sy[y, x]
            for z0, z1, n in ((Z + .5, Z + .5, 1), (Z + .38, Z + .38, -1)):
                p = np.array([[(X, .6, z0), (X, 0.12, z0), (X + 1, 0.12, z0), (X + 1, .6, z0)]], np.float32)
                t = np.array([[self.uv(np.float32(s + a_), np.float32(q + b_)) for a_, b_ in ((.02, .12), (.02, .6), (.98, .6), (.98, .12))]])
                parts.append(quads(p, np.array([[0, 0, n]], np.float32), t))
            p = np.array([[(X, .6, Z + .38), (X, .6, Z + .5), (X + 1, .6, Z + .5), (X + 1, .6, Z + .38)]], np.float32)
            t = np.array([[self.uv(np.float32(s + a_), np.float32(q + b_)) for a_, b_ in ((.02, .2), (.02, .25), (.98, .25), (.98, .2))]])
            parts.append(quads(p, np.array([[0, 1, 0]], np.float32), t))
        parts += fences.build(self, PAD)
        if self.hills:
            parts = self.hills.lift(parts, self.uv) + self.hills.build(self)
            if self.number in CAVES:
                parts += self._steps_of_rock()
        if self.number == armchair.NUMBER:
            parts += armchair.build(self, PAD)
        if self.number == propellers.NUMBER:
            parts += propellers.build(self, PAD) + propellers.engine(self, PAD)
        parts += mounds.build(self, PAD)
        parts += story.doors(self, PAD, town)
        parts += stakes.build(self, PAD, town)
        parts += niche.build(self, PAD)
        parts += icerooms.build(self, PAD, town)
        if self.site == -story.SEA and not self.room:
            parts += story.build(self, PAD, self.words_picture(town))
        self.solid = np.concatenate(parts)
        for f in getattr(self, "flights", ()):
            self.solid = f.build(self, self.solid)

    def _skirts(self, shore):
        """The side of a rock or of a building's ground, where the bank beside it already falls away to the water."""
        out = [np.zeros((0, 8), np.float32)]
        for dx, dy, a, b in ((0, 1, (0, 1), (1, 1)), (0, -1, (1, 0), (0, 0)), (1, 0, (1, 1), (1, 0)), (-1, 0, (0, 0), (0, 1))):
            y, x = np.nonzero(~shore & self.own & np.roll(shore, (-dy, -dx), (0, 1)))
            m = (y + dy >= 0) & (y + dy < self.H) & (x + dx >= 0) & (x + dx < self.W)
            y, x = y[m], x[m]
            stone = self.kind[y, x] == ROCK
            top = lambda c: self.rock[y + c[1], x + c[0]] * stone
            low = np.full(len(y), BED - 0.1)
            p = np.stack([np.stack([x + c[0] - PAD, h, y + c[1] - PAD], -1) for c, h in ((a, top(a)), (a, low), (b, low), (b, top(b)))], 1)
            t = np.stack([self.uv(self.sx[y, x] + self.w + u, self.sy[y, x] + v) for u, v in ((.02, .02), (.02, .98), (.98, .98), (.98, .02))], 1)
            out.append(quads(p.astype(np.float32), np.tile(np.array([[dx, 0, dy]], np.float32), (len(y), 1)), t))
        return np.concatenate(out)

    @staticmethod
    def _facing(p, t):
        n = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0]) + np.cross(p[:, 2] - p[:, 1], p[:, 3] - p[:, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        return quads(p.astype(np.float32), n, t)

    def _side(self, dx, dy, x0, z0, x1, z1, hi, lo, X, Y0, Y1):
        """Upright quads facing (dx, dy); X, Y0, Y1 say which picture, in squares."""
        if dx > 0 or dy < 0:
            x0, z0, x1, z1 = x1, z1, x0, z0
        p = np.stack([np.stack([a, h, b], -1) for a, h, b in ((x0, hi, z0), (x0, lo, z0), (x1, lo, z1), (x1, hi, z1))], 1).astype(np.float32)
        t = np.stack([self.uv(X + a, b) for a, b in ((.02, Y0 + .01), (.02, Y1 - .01), (.98, Y1 - .01), (.98, Y0 + .01))], 1)
        return quads(p, np.tile(np.array([[dx, 0, dy]], np.float32), (len(p), 1)), t)

    def _walls(self, foot):
        """Wall tops and roofs, moved forward to stand above the foot of their fronts, with the fronts hung upright below."""
        R, out, H = self.raised, [], self.high
        gate = min(DOOR, H - 0.15)
        self.porch, self.clearing = np.zeros((self.H, self.W), bool), np.full((self.H, self.W), min(DOOR, H - 0.15), np.float32)
        y, x = np.nonzero(R)
        self.arch, self.Z0, self.Z1 = np.zeros((self.H, self.W), bool), *np.zeros((2, self.H, self.W), np.float32)
        self.tall = np.full((self.H, self.W), H, np.float32)
        if not len(y):
            return out
        south = ~R[np.minimum(y + 1, self.H - 1), x]
        rows = np.where(south, self.rows[y, x], 0)
        shift = np.full(len(y), SHIFT)
        if self.number == 33:                             # the parapet at the back of the flat roof stays where it is drawn: one walks right behind it
            shift[y == 5 + PAD] = .42
        room = np.zeros(len(y), int)                      # squares below that nobody can stand on
        open_ = south.copy()
        for k in range(1, 4):
            open_ &= ~self.walk[np.minimum(y + k, self.H - 1), x]
            room += open_
        z0 = y - PAD + shift
        z1 = np.where(south, np.minimum(z0 + self.reach_now[y, x], y + 1 - PAD + np.maximum(room, rows)), z0 + 1)
        flat = z1 < z0 + 0.1                              # no room to move: leave it where it is drawn
        z0, z1 = np.where(flat, y - PAD, z0), np.where(flat, y - PAD + self.reach_now[y, x], z1)
        # a piece with no room of its own, over a doorway, lines up with the wall beside it
        at = np.full((3, self.H, self.W), np.nan)
        at[0, y, x], at[1, y, x], at[2, y, x] = z0, z1, 1.0 * flat
        stuck = flat & south
        front = np.zeros((self.H, self.W), bool)
        front[y, x] = south
        for k, d in [(k, d) for k in (0, 0, 0, 1, 1, 1, 1, 1, 1) for d in (1, -1)]:      # the front it is in, before a wall that runs up to it
            nx = np.clip(x + d, 0, self.W - 1)
            take = stuck & (at[2, y, nx] == 0) & south & (front[y, nx] | (k > 0))
            z0, z1 = np.where(take, at[0, y, nx], z0), np.where(take, at[1, y, nx], z1)
            stuck = stuck & ~take
            at[0, y, x], at[1, y, x], at[2, y, x] = z0, z1, np.where(take, 0, at[2, y, x])
        self._step_back(y, x, z0, z1)
        self._feet(y, x, south, rows, z0, z1)
        self.closed, self.sides = blobs(self.cover & ~self.flat), None
        # a doorway: people can stand where this piece now is, so it becomes a lintel over their heads
        walk = lambda z: self.walk[np.clip(np.floor(z).astype(int) + PAD, 0, self.H - 1), x]
        arch = (walk(z0 + 0.05) | walk(z1 - 0.05)) & ~(self.cover[y, x] & (rows > 0))
        arch &= ~(self.deep[y, x] & (rows > 0))
        for k, u, v in SHUT:                              # a wall drawn so low that one stands right before it: no way through
            arch &= ~((self.number == k) & (x == u + PAD) & (y == v + PAD))
        for k in range(1, 4):                             # a closed door fills its doorway, from the floor up
            arch &= ~(self.leaf[np.minimum(y + k, self.H - 1), x] & (rows >= k))
        # the front of a building with a way in that has no door: it is drawn as the floor one sees through it
        below = np.minimum(y + 1, self.H - 1)
        way = south & (rows > 0) & self.walk[below, x] & ~self.leaf[below, x] & (self.cover[y, x] | self.deep[y, x])
        # a doorway at the foot of a high front, which has rows of plain wall above it
        low = south & (rows > 0) & self.deep[y, x] & (z1 - (y + 1 - PAD) > rows + 0.5) & walk(z1 - 0.05) & ~self.leaf[np.minimum(y + 1 + rows, self.H - 1), x]
        way |= low
        arch |= way
        z0 = np.where(arch & ~low & self.deep[y, x] & ~self.cover[y, x] & (z1 - z0 > 1.05), np.maximum(z0, z1 - LINTEL), z0)
        grid = lambda v, fill: (lambda g: (g.__setitem__((y, x), v), g)[1])(np.full((self.H, self.W), fill, np.float32))
        A, Z0, Z1 = grid(arch, 0) > 0, grid(z0, 0), grid(z1, 0)
        self.arch, self.Z0, self.Z1 = A, Z0, Z1
        self.tall = np.full((self.H, self.W), H, np.float32)   # closed buildings with a tall front, such as a church, stand higher
        for m in self.closed:
            if (self.rows * (m & self.deep)).max() >= 3:
                self.tall[m] = max(H, 2.8)
        for u0, v0, u1, v1 in LIFTS.get(self.site, (0, (), ()))[2]:
            self.tall[v0 + PAD : v1 + PAD, u0 + PAD : u1 + PAD] = H + LIFTS[self.number][0]
        # where the floor before a front lies higher, the front starts there; over the steps it starts at the door's sill
        sill = self.lift[np.minimum(y + 1 + rows, self.H - 1), x].astype(float)
        self.clearing = np.maximum(gate, np.where(self.cover & ~self.flat, 0, self.tall - H + gate)).astype(np.float32)
        for u, v0, _ in self.steps:
            here = (x == u + PAD) & south & (y < v0 + PAD) & (y >= v0 + PAD - 3)
            sill[here] = LIFTS[self.number][0]
            self.clearing[v0 + PAD - 4 : v0 + PAD, u + PAD] = gate + LIFTS[self.number][0]
        clear = self.clearing[y, x].astype(float)
        base = np.where(arch, clear, foot[y, x])
        sx, sy = self.sx[y, x].astype(np.float32), self.sy[y, x].astype(np.float32)
        e, X = 0.02, x - PAD
        cov = self.cover[y, x]
        T = self.tall[y, x].astype(float)
        h = lambda cx, cy: T + self.slope[y + cy, x + cx] * cov
        long = np.where(south, np.minimum(self.reach_now[y, x], 1.0), 1.0)
        # tops
        out += [self._roof(m) for m in self.closed]
        g = ~cov | self.flat[y, x]
        # the top of a deep front: its own picture at the back and front edge, carried on between them
        d = g & ~cov & self.deep[y, x] & (z1 - z0 > long + 0.05)
        g &= ~d
        if d.any():
            half = long[d] / 2
            za, zb = z0[d] + half, z1[d] - half
            for a, b, va, vb in ((z0[d], za, e, half), (za, zb, half - .02, half + .02), (zb, z1[d], half, long[d] - e)):
                q = np.stack([np.stack([X[d] + cx, T[d], b if cy else a], -1) for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0))], 1)
                if self.number in CAPS:                   # patterned stone: a whole square of it all the way
                    v, u = np.argwhere(self.base == 0x30C)[0]
                    out.append(self._facing(q, np.stack([self.uv(np.full(d.sum(), u + e + cx * (1 - 2 * e)), v + e + cy * np.minimum(b - a, 1 - 2 * e)) for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0))], 1)))
                    continue
                out.append(self._facing(q, np.stack([self.uv(sx[d] + e + cx * (1 - 2 * e), sy[d] + (vb if cy else va)) for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0))], 1)))
        p = np.stack([np.stack([X + cx, h(cx, cy), z1 if cy else z0], -1) for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0))], 1)
        t = np.stack([self.uv(sx + e + cx * (1 - 2 * e), sy + e + cy * (long - 2 * e)) for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0))], 1)
        out.append(self._facing(p[g], t[g]))
        # undersides of lintels
        if arch.any():
            a = arch
            p = np.stack([np.stack([(X + cx)[a], clear[a], (z1 if cy else z0)[a]], -1) for cx, cy in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
            out.append(self._facing(p, np.stack([self.uv(np.full(a.sum(), 2 * self.w + .5), np.where(self.cover[y, x][a], 15.5, 10.5))] * 4, 1)))
        plain = np.where(self.indoors[y, x], 8.0, 0.0)
        wall = np.full(len(y), 2.0 * self.w)
        # fronts
        k = south
        art = (rows > 0) | arch & (self.reach_now[y, x] < 0.99)
        Xa, Ya = np.where(art, sx, wall), np.where(art, sy + np.minimum(self.reach_now[y, x], 1), plain)
        Yb = np.where(rows > 0, sy + 1 + rows, np.where(art, sy + 1, plain + np.minimum(H, 1.9)))
        lo = np.where(arch, clear, sill)
        for i in np.nonzero(way)[0]:                      # over it the wall beside it goes on
            for d in (1, -1, 2, -2, 3, -3):
                j = np.nonzero((y == y[i]) & (x == x[i] + d) & south & ~way & (rows > 0))[0]
                if len(j):
                    Xa[i], Ya[i] = Xa[j[0]], Ya[j[0]]
                    Yb[i] = Ya[i] + (Yb[j[0]] - Ya[i]) * (T[i] - clear[i]) / T[i]
                    break
        shut = np.zeros(len(y), int)                      # which row below the top has a closed door in it
        for i in np.nonzero(k & (rows > 0))[0]:
            shut[i] = next((q for q in range(1, rows[i] + 1) if self.leaf[y[i] + q, x[i]]), 0)
        m = k & (shut == 0)
        out.append(self._side(0, 1, X[m], z1[m], X[m] + 1, z1[m], T[m], lo[m], Xa[m], Ya[m], Yb[m]))
        m = shut > 0
        if m.any():                                       # the door is drawn one square high; it gets its full height, and the wall above it less
            row = sy[m] + shut[m]
            one = (T - lo)[m] / (Yb - Ya)[m]
            b = lo[m] + (rows[m] - shut[m]) * one
            c = np.minimum(b + gate, T[m] - 0.12)
            for hi, low, ya, yb in ((T[m], c, Ya[m], np.minimum(Ya[m] + (T[m] - c) / one, row)), (c, b, row, row + 1), (b, lo[m], row + 1, Yb[m])):
                q = hi > low + 0.01
                out.append(self._side(0, 1, X[m][q], z1[m][q], X[m][q] + 1, z1[m][q], hi[q], low[q], Xa[m][q], ya[q], yb[q]))
        deep = k & ~arch & (foot[y, x] < 0)
        out.append(self._side(0, 1, X[deep], z1[deep], X[deep] + 1, z1[deep], np.zeros(deep.sum()), foot[y, x][deep], wall[deep], plain[deep], plain[deep] + 1))
        # the other three sides, wherever the neighbour leaves them open
        dress = self._dress(y, x, south, rows)
        def close(sel, dx, dy, za, zb, hi, lo_, slope=None):
            if not sel.any():
                return
            sel = sel.copy()
            here = np.clip(y + dy, 0, self.H - 1), np.clip(x + dx, 0, self.W - 1)
            own_ = sel & (dress[1, y, x, 0] >= 0) & ~self.indoors[here]     # outdoors: the building's own wall, stones at its corners
            if own_.any():
                i = np.nonzero(own_)[0]
                n = np.maximum(1, np.round(zb[i] - za[i]).astype(int)) if dx else np.ones(len(i), int)
                part = np.concatenate([np.arange(k) for k in n])
                i, n = np.repeat(i, n), np.repeat(n, n)
                a, b = za[i] + (zb[i] - za[i]) * part / n, za[i] + (zb[i] - za[i]) * (part + 1) / n
                if dx:                                    # the ends of this side, as one looks at it
                    first, last = (part == 0) & ~R[np.maximum(y[i] - 1, 0), x[i]], (part == n - 1) & ~R[np.minimum(y[i] + 1, self.H - 1), x[i]]
                    l, r = (last, first) if dx > 0 else (first, last)
                else:
                    l, r = ~R[y[i], np.minimum(x[i] + 1, self.W - 1)], ~R[y[i], np.maximum(x[i] - 1, 0)]
                    if dy > 0:
                        l, r = r, l
                q = dress[np.where(l, 0, np.where(r, 2, 1)), y[i], x[i]]
                xa = X[i] + (dx > 0) if dx else X[i]
                top_, end = hi[i].astype(float), np.maximum(lo_[i], 0.0)
                v = lambda h_: q[:, 1] + (q[:, 2] - q[:, 1]) * np.clip((T[i] - h_) / T[i], 0, 1)
                out.append(self._side(dx, dy, xa, a, xa if dx else xa + 1, b, top_, end, q[:, 0], v(top_), v(end)))
                hi = np.where(own_, 0.0, hi)              # below the ground: plain
                sel &= ~own_ | (lo_ < -0.01)
                if not sel.any():
                    return
            xa = X[sel] + (dx > 0) if dx else X[sel]
            xb = xa if dx else xa + 1
            inroom = self.indoors[np.clip(y + dy, 0, self.H - 1), np.clip(x + dx, 0, self.W - 1)][sel]
            Y = np.where(inroom, 8.0, 0.0)
            out.append(self._side(dx, dy, xa, za[sel], xb, zb[sel], hi[sel], lo_[sel], wall[sel], Y, Y + np.minimum(hi[sel] - lo_[sel], np.where(inroom, 1.9, 7.9))))
        top = T
        for dx in (1, -1):
            nx = np.clip(x + dx, 0, self.W - 1)
            nb = R[y, nx]
            close(~nb, dx, 0, z0, z1, top, base)
            close(nb & (self.tall[y, nx] < T - 0.03), dx, 0, z0, z1, top, self.tall[y, nx].astype(float))
            close(nb & A[y, nx] & ~arch, dx, 0, z0, z1, self.clearing[y, nx].astype(float), base)
            close(nb & (Z1[y, nx] < z1 - 0.03), dx, 0, np.maximum(Z1[y, nx], z0), z1, top, base)
            close(nb & (Z0[y, nx] > z0 + 0.03), dx, 0, z0, np.minimum(Z0[y, nx], z1), top, base)
        up = np.maximum(y - 1, 0)
        nb = R[up, x]
        close(~nb, 0, -1, z0, z0, top, base)
        close(nb & A[up, x] & ~arch, 0, -1, z0, z0, self.clearing[up, x].astype(float), base)
        dn = np.minimum(y + 1, self.H - 1)
        close(R[dn, x] & (self.tall[dn, x] < T - 0.03), 0, 1, z1, z1, top, self.tall[dn, x].astype(float))
        close(nb & (self.tall[up, x] < T - 0.03), 0, -1, z0, z0, top, self.tall[up, x].astype(float))
        close(R[dn, x] & A[dn, x] & ~arch, 0, 1, z1, z1, self.clearing[dn, x].astype(float), base)
        # an open doorway in a closed building: a dark way in, as deep as the squares one can stand on before the roof lifts
        self.porch = np.zeros((self.H, self.W), bool)
        dark = lambda n: (np.full(n, 2.0 * self.w), np.full(n, 15.2), np.full(n, 15.8))
        for i in np.nonzero(arch & cov & south)[0]:
            j, u = y[i] + 1, x[i]
            zb, zf, c, s, U = float(j - PAD), z1[i], clear[i], sill[i], float(u - PAD)
            if zf - zb < 0.3:
                continue
            self.porch[j : int(np.ceil(zf)) + PAD, u] = True
            one = lambda *v: [np.array([q], float) for q in v]
            out.append(self._side(0, 1, *one(U, zb + .01, U + 1, zb + .01, c, 0), *dark(1)))
            for d, q in ((1, u - 1), (-1, u + 1)):
                if not (R[j - 1, q] and A[j - 1, q]):
                    e_ = U + (.004 if d > 0 else .996)
                    if s > 0:                             # a wagon: boards inside as well
                        out.append(self._side(d, 0, *one(e_, zb, e_, zf, c, s), *one(U - 1, zf - 1 - rows[i] + self.reach_now[y[i], u - 1], zf)))
                        continue
                    out.append(self._side(d, 0, *one(e_, zb, e_, zf, c, 0), *one(2.0 * self.w, 0, 1.4)))
        # beside a wide opening the wall's own edge is drawn on, as it is along the room
        ink = [np.argwhere(self.art_now == k) for k in (1, 0)]
        if len(ink[0]) and len(ink[1]):
            for d in (1, -1):
                nx = np.clip(x + d, 0, self.W - 1)
                for i in np.nonzero(~arch & ~cov & self.deep[y, x] & A[y, nx] & R[y, nx] & (Z0[y, nx] > z0 + 0.1))[0]:
                    edge = X[i] + (d > 0)
                    for a, b, dots in ((0.0, 0.09, ink[0]), (0.09, 0.26, ink[1])):
                        q = sorted((edge - d * a, edge - d * b))
                        zf = float(Z0[y[i], nx[i]]) + a
                        p = np.array([[(q[0], T[i] + .006, z0[i] + a), (q[0], T[i] + .006, zf), (q[1], T[i] + .006, zf), (q[1], T[i] + .006, z0[i] + a)]], np.float32)
                        out.append(self._facing(p, np.tile(self.uv((dots[0][1] + .5) / SQ, (dots[0][0] + .5) / SQ), (1, 4, 1))))
        return out

    def _dress(self, y, x, south, rows):
        """What the sides and backs of a building are drawn with: pieces of its own front, which the game does show.
        For each square of a wall top three pieces, for the left end, the middle and the right end: column, from row, to row."""
        out = np.full((3, self.H, self.W, 3), -1.0)
        if self.number in PLAIN_SIDES or self.room:
            return out
        art, found = self.art_now, {}
        foot = np.minimum(y + 1 + rows, self.H - 1)
        for i in np.nonzero(south & (rows > 0) & self.inside[y, x] & ~self.indoors[foot, x])[0]:
            v, u, n = y[i] - PAD, x[i] - PAD, 1 if self.number in ONE_ROW else rows[i]
            if v + 1 + n > self.h or self.leaf[y[i] + 1 : y[i] + 1 + n, x[i]].any() or self.walk[y[i] + 1 : y[i] + 1 + n, x[i]].any():
                continue
            if self.number in SMOOTH and not np.isin(self.base[v + 1 : v + 1 + n, u], SMOOTH[self.number]).all():
                continue
            if self.number == 29 and (self.base[v + 1 : v + 1 + n, u] == 0x392).any():
                continue                                  # the silver door in the garden
            a = art[(v + 1) * SQ : (v + 1 + n) * SQ - 4, u * SQ : u * SQ + SQ]
            c = np.bincount(a.ravel(), minlength=16)
            odd = a != c.argmax()
            l, m, r = odd[:, :8].mean(), odd[:, 8:16].mean(), odd[:, 16:].mean()
            if c.max() > 0.5 * a.size and c.argmax() not in (0, 3, 14):     # plaster
                kind = 1 if max(l, m, r) < 0.02 else 0 if r < 0.02 and l > 0.2 and m < 0.7 else 2 if l < 0.02 and r > 0.2 and m < 0.7 else None
            else:                                         # bricks, logs: the same everywhere
                kind = 3
            if kind is not None:
                found.setdefault(kind, []).append((y[i], x[i], self.base[v + 1 : v + 1 + n, u].tobytes(), (u, v + float(self.reach[v, u]), v + 1.0 + n)))
        if not found:
            return out
        most = lambda got: max(got, key=lambda q: (sum(q[2] == p[2] for p in got), -q[0], -q[1]))[3]
        def choose(sel):
            got = {k: [q for q in v if sel is None or sel[q[0], q[1]]] for k, v in found.items()}
            got = {k: v for k, v in got.items() if v}
            if 3 in got and (len(got) == 1 or self.number in ONE_ROW):
                return [most(got[3])] * 3
            if 1 in got or 0 in got and 2 in got:
                return [most(got[k]) if k in got else None for k in (0, 1, 2)]
        whole = choose(None)
        for m in blobs(self.raised & self.inside):
            pick = choose(m) or whole
            if pick:
                mid = pick[1] or (whole and whole[1])
                if mid is None:
                    continue
                for k in range(3):
                    out[k][m] = pick[k] or mid
        return out

    def _steps(self):
        """Flights of steps up to a door, as wide as their square."""
        out, k = [], 4
        for u, v0, v1 in self.steps:
            if not self.own[v0 + PAD, u + PAD]:
                continue
            n, h = k * (v1 - v0 + 1), LIFTS[self.number][0]
            i = np.arange(n)
            zs, hs = v1 + 1 - i / k, (i + 1) / n * h      # from the bottom step up
            one, U = np.ones(n), np.full(n, float(u))
            row = v0 + 0.02 + (i % 2) * 0.5               # a grey slab and the dark joint under it, as drawn
            p = np.stack([np.stack([U + a, hs, zs - b / k], -1) for a, b in ((0, 1), (0, 0), (1, 0), (1, 1))], 1)
            out.append(self._facing(p, np.stack([self.uv(U + .02 + .96 * a, row + b) for a, b in ((0, 0), (0, .17), (1, .17), (1, 0))], 1)))
            out.append(self._side(0, 1, U, zs, U + 1, zs, hs, hs - h / n, U, row + .17, row + .32))
            for d, a in ((-1, 0), (1, 1)):
                out.append(self._side(d, 0, U + a, zs - 1 / k - 0.12 * (i == n - 1), U + a, zs, hs, 0 * one, 2.0 * self.w * one, 8.0 * one, 8.0 + hs))
        return out

    def _throne(self, x, y, tables):
        """A seat between two arms before a tall back, built from the parts of its picture; x, y: the picture's top left square."""
        out = []
        if self.cover[y + PAD, x + PAD] or not self.own[y + PAD, x + PAD]:
            return out
        at, by = lambda a, b: self.uv(np.float32(x + a), np.float32(y + b)), 0.45 * (self.number in BACKED)
        def box(x0, x1, z0, z1, low, high, top, front):
            """top, front: rows of the picture from, to"""
            a, b, e = x + x0, x + x1, 0.01
            face = lambda p, t: out.append(self._facing(np.array([p], np.float32), np.array([[at(*q) for q in t]], np.float32)))
            strip = lambda v: ((x0 + e, v[0]), (x0 + e, v[1]), (x1 - e, v[1]), (x1 - e, v[0]))
            z0, z1 = y + z0, y + z1
            face(((a, high, z0), (a, high, z1), (b, high, z1), (b, high, z0)), strip(top))
            face(((a, high, z1), (a, low, z1), (b, low, z1), (b, high, z1)), strip(front))
            side = ((x0 + .08, front[0]), (x0 + .08, front[1]), (x0 + .14, front[1]), (x0 + .14, front[0]))
            face(((a, high, z0), (a, low, z0), (a, low, z1), (a, high, z1)), side)
            face(((b, high, z1), (b, low, z1), (b, low, z0), (b, high, z0)), side)
            face(((b, high, z0), (b, low, z0), (a, low, z0), (a, high, z0)), side)
        if tables:
            for a in (0.04, 2.36):
                box(a, a + 0.58, 0.95, 1.55, 0, 0.42, (0.70, 1.28), (1.30, 1.62))
        box(0.66, 2.35, 0.50 + by, 0.72 + by, 0, 1.45, (0.06, 0.10), (0.06, 0.95))
        for a in (0.66, 1.98):
            box(a, a + 0.37, 0.72 + by, 1.45 + by / 2, 0, 0.62, (0.50, 1.08), (1.08, 1.62))
        box(1.03, 1.98, 0.72 + by, 1.35 + by / 2, 0, 0.34, (0.70, 1.10), (1.10, 1.52))
        return out

    def _battlements(self, town):
        """Finds the blocks drawn on the tops of castle walls and roofs."""
        self.zone, self.across, self.merlons = np.zeros((self.h, self.w), bool), np.zeros((self.h, self.w), bool), []
        if self.number not in BATTLEMENTS or self.room:
            return
        from sf1state import draw_words
        now = draw_words(self.words(town.a & (0x8FFF if town.open else 0xFFFF), town.b, town.roof), self.art)
        cells = now.reshape(self.h, SQ, self.w, SQ).transpose(0, 2, 1, 3)
        block = draw_words(self.words(np.array([[0x302]], np.uint16), np.zeros((1, 1), np.uint16), 0), self.art)[1:23, 11:23]
        same = lambda i: (cells[:, :, 1:23, i : i + 12] == block).mean((2, 3)) > 0.9
        up = self.raised[PAD:-PAD, PAD:-PAD]
        right, left_ = (np.logical_or.reduce([same(i) for i in k]) & up for k in ((10, 11, 12), (1, 2, 3)))
        self.across = (cells[:, :, 3:12, 2:21] == self.cap_index).all((2, 3)) & (right | ((cells[:, :, 16:22, 12:22] == block[15:21, 1:11]).mean((2, 3)) > 0.9)) & up
        some = right | left_ | self.across
        self.zone = some.copy()
        self.zone[1:] |= some[:-1] & up[1:]
        self.merlons = [tuple(q) for q in np.argwhere(right & ~self.across)] or [tuple(q) for q in np.argwhere(self.across)]
        self.merlon_at = 10

    def _blocks(self):
        """Battlements: blocks along the outer edge of a castle's walls and roofs, one on each corner and the others evenly between."""
        out, high, deep, size, gap, inset = [], 0.55, 0.5, 0.58, 0.42, 0.03
        if getattr(self, "zone", None) is None or not self.zone.any():   # a piece of the overworld has none
            return out
        Z = np.pad(self.zone, PAD) & self.raised
        A = np.pad(self.across, PAD) & self.raised
        def column(x):                                    # what stands in one column, from back to front
            return [(float(self.Z0[q, x]), float(self.Z1[q, x])) for q in np.nonzero(self.raised[:, x])[0]] if 0 <= x < self.W else []
        def free(a, b, taken):
            left = [(a, b)]
            for c, d in taken:
                left = [r for p, q in left for r in ((p, min(q, c)), (max(p, d), q)) if r[1] - r[0] > 0.05]
            return left
        def join(parts):                                  # pieces of one edge that touch
            done = []
            for k, a, b, h in sorted(parts):
                if done and done[-1][0] == k and abs(done[-1][2] - a) < 0.06 and abs(done[-1][3] - h) < 0.01:
                    done[-1][2] = b
                else:
                    done.append([k, a, b, h])
            return done
        south, sides, boxes = [], {-1: [], 1: []}, []
        for y, x in np.argwhere(Z):
            T, z0, z1, X = float(self.tall[y, x]), float(self.Z0[y, x]), float(self.Z1[y, x]), x - PAD
            foot = not self.raised[y + 1, x]
            if foot:
                south.append((round(z1, 2), X, X + 1, T))
            if A[y, x] and not foot:
                if self.raised[y + 2, x] or not self.raised[y + 1, x]:
                    boxes.append((X + inset, z0 + 0.42, X + 1 - inset, z0 + 1.0, T))
                continue
            if A[y - 1, x] and foot:
                continue
            for d in (-1, 1):
                sides[d] += [(X + (d > 0), a, b, T) for a, b in free(z0, z1, column(x + d))]
        south, sides = join(south), {d: join(v) for d, v in sides.items()}
        ends = {d: {(k, round(b, 1)) for k, a, b, h in v} for d, v in sides.items()}
        def along(a, b, first, last):                     # where the blocks begin on an edge from a to b
            if first:
                a += size
            if last:
                b -= size
            n = int(round((b - a - gap * (first + last - 1)) / (size + gap)))
            if n < 1:
                return []
            space = (b - a - n * size) / max(n - 1 + first + last, 1)
            return [a + space * first + i * (size + space) for i in range(n)]
        for z, a, b, T in south:
            l, r = (a, round(z, 1)) in ends[-1], (b, round(z, 1)) in ends[1]
            for s in along(a, b, l, r) + [a] * l + [b - size] * r:
                s = min(max(s, a + inset), b - size - inset)
                boxes.append((s, z - deep - inset, s + size, z - inset, T))
        feet = {-1: {(a, round(z, 1)) for z, a, b, T in south}, 1: {(b, round(z, 1)) for z, a, b, T in south}}
        for d, v in sides.items():
            for k, a, b, T in v:
                for s in along(a, b, False, (k, round(b, 1)) in feet[d]):
                    x0 = k + inset if d < 0 else k - deep - inset
                    boxes.append((x0, s, x0 + deep, s + size, T))
        if not boxes:
            return out
        a, b, c, d, T = np.array(boxes, float).T
        w, one = np.full(len(a), 2.0 * self.w), np.ones(len(a))
        q = ((0, 0), (0, 1), (1, 1), (1, 0))
        p = np.stack([np.stack([c if i else a, T + high, d if j else b], -1) for i, j in q], 1)
        out.append(self._facing(p, np.stack([self.uv(w + .03 + .94 * i, 16.03 * one + .94 * j) for i, j in q], 1)))
        for dx, dy, xa, za, xb, zb in ((0, 1, a, d, c, d), (0, -1, a, b, c, b), (-1, 0, a, b, a, d), (1, 0, c, b, c, d)):
            out.append(self._side(dx, dy, xa, za, xb, zb, T + high, T - 0.01, w, 17.0 * one, 18.0 * one))
        self.block_boxes = boxes
        return out

    def _altar(self, x, y, steps):
        """The desk a priest stands behind, on two broad steps that fill the niche in the wall."""
        out, wall = [], 2.0 * self.w
        if self.cover[y + PAD, x + PAD] or not self.own[y + PAD, x + PAD]:
            return out
        def box(x0, x1, z0, z1, low, high, top, front, side=None):
            """top, front, side: left, top, right, bottom in the picture"""
            a, b, c, d = (np.array([float(v)]) for v in (x + x0, x + x1, y + z0, y + z1))
            tex = lambda t: ((t[0], t[1]), (t[0], t[3]), (t[2], t[3]), (t[2], t[1]))
            def face(p, t):
                out.append(self._facing(np.array([p], np.float32).reshape(1, 4, 3), np.array([[self.uv(np.float32(u), np.float32(v)) for u, v in tex(t)]], np.float32)))
            a, b, c, d = (float(v[0]) for v in (a, b, c, d))
            side = side or front
            face(((a, high, c), (a, high, d), (b, high, d), (b, high, c)), top)
            face(((a, high, d), (a, low, d), (b, low, d), (b, high, d)), front)
            face(((a, high, c), (a, low, c), (a, low, d), (a, high, d)), side)
            face(((b, high, d), (b, low, d), (b, low, c), (b, high, c)), side)
            face(((b, high, c), (b, low, c), (a, low, c), (a, high, c)), side)
        grey = (wall + .1, 10.1, wall + .9, 10.9)
        if steps:
            rim = (x - 0.55, y + 0.92, x - 0.06, y + 1.27)   # the front of the lower step, as drawn
            box(-0.75, 1.75, 0.80, 1.36, 0, ALTAR / 2, grey, rim)
            box(-0.38, 1.38, 0.80, 1.14, ALTAR / 2, ALTAR, grey, rim)
            box(0.0, 1.0, -0.10, 0.90, 0, ALTAR, grey, rim)
            box(0.03, 0.97, 0.92, 1.24, ALTAR / 2, ALTAR + 0.62, (x + .05, y + .36, x + .93, y + .56), (x + .03, y + .58, x + .94, y + 1.25), (x + .2, y + .7, x + .8, y + 1.1))
            self.box[y + 1 + PAD, x + PAD] = ALTAR + 0.62
        elif self.number in ON_CARPET:
            wood, edge = (furniture.tones(self)[k] * 2 for k in (0, 1))
            box(0.02, 0.98, 0.62, 1.2, 0, 0.75, (x + .03, y + .68, x + .97, y + 1.25), edge)
            box(0.08, 0.92, 0.615, 1.205, 0.06, 0.69, wood, wood)
            box(0.015, 0.985, 0.68, 1.14, 0.06, 0.69, wood, wood)
            self.box[y + PAD, x + PAD] = self.box[y + 1 + PAD, x + PAD] = 0.75
        else:
            box(0.03, 0.97, 0.80, 1.22, 0, 0.75, (x + .05, y + .36, x + .93, y + .56), (x + .03, y + .58, x + .94, y + 1.25), (x + .2, y + .7, x + .8, y + 1.1))
        return out

    def _hearths(self):
        """Where flames stand before a wall that can be seen now: left, bottom, right, top, and how far down the map."""
        out = []
        for y, x0, y0, x1, y1 in FIRES.get(self.number, ()):
            j, i = y + PAD, int(x0) + PAD
            if self.raised[j, i] and not self.cover[j, i]:
                T, a, b = float(self.tall[j, i]), y + float(self.reach_now[j, i]), y + 1 + int(self.rows[j, i])
                out.append((x0, 0.0, x1, T * (b - y0) / (b - a), float(self.Z1[j, i]), 0.0))
        for l, t, r, d in self._torches():                # and on the walls; the last numbers: how far their light reaches, and the top of the wall
            i, y = int((l + r) / 2) + PAD, int(t) + PAD
            j = next((j for j in range(y, y - 5, -1) if self.raised[j, i]), None)
            if j is None or self.cover[j, i] or not self.keep[j, i]:
                continue
            T, a, b = float(self.tall[j, i]), j - PAD + float(self.reach_now[j, i]), j - PAD + 1 + int(self.rows[j, i])
            if not a < d < b:
                continue
            low = T * (b - d) / (b - a)
            out.append((l, low, r, low + (d - t) * 1.35, float(self.Z1[j, i]), 1.0 if r - l > .3 else .55, T))
        return out

    def _portal(self, x, y):
        """A wooden frame round a doorway that is open, sand on its doorstep, and the door folded back against the wall."""
        j, i = y + PAD, x + PAD
        if not self.arch[j, i]:
            return []
        out, wall = [], 2.0 * self.w
        z0, z1, c = float(self.Z0[j, i]), float(self.Z1[j, i]), float(self.clearing[j, i])
        def box(a, b, lo, hi, c, d, tex):
            """tex: left, top, right, bottom in the picture"""
            u0, v0, u1, v1 = tex
            t = ((u0, v0), (u0, v1), (u1, v1), (u1, v0))
            for p in (((a, hi, c), (a, hi, d), (b, hi, d), (b, hi, c)), ((a, hi, d), (a, lo, d), (b, lo, d), (b, hi, d)), ((a, hi, c), (a, lo, c), (a, lo, d), (a, hi, d)),
                      ((b, hi, d), (b, lo, d), (b, lo, c), (b, hi, c)), ((b, hi, c), (b, lo, c), (a, lo, c), (a, hi, c))):
                out.append(self._facing(np.array([p], np.float32), np.array([[self.uv(np.float32(q[0]), np.float32(q[1])) for q in t]], np.float32)))
        beam = (wall + .05, 18.05, wall + .95, 18.95)     # light wood
        box(x - 0.06, x + 0.07, 0, c, z0 - 0.04, z1 + 0.07, beam)
        box(x + 0.93, x + 1.06, 0, c, z0 - 0.04, z1 + 0.07, beam)
        box(x - 0.10, x + 1.10, c - 0.10, c + 0.06, z0 - 0.04, z1 + 0.09, beam)
        step = ((x + .07, .02, z0 - .04), (x + .07, .02, z1 + .02), (x + .93, .02, z1 + .02), (x + .93, .02, z0 - .04))
        out.append(self._facing(np.array([step], np.float32), np.array([[self.uv(np.float32(wall + a), np.float32(20 + b)) for a, b in ((.02, .02), (.02, .98), (.98, .98), (.98, .02))]], np.float32)))
        box(x - 1.03, x - 0.08, 0.02, c - 0.12, z1 + 0.02, z1 + 0.09, (wall + .02, 19.02, wall + .98, 19.98))
        return out

    def _hill(self, square, door):
        """The front of a cliff that a door leads into: rock above, the drawn masonry at its foot, and the door in its frame."""
        out, wall = [], 2.0 * self.w
        x0, y0, x1, y1 = square
        if not self.own[y1 - 1 + PAD, door + PAD]:
            return out
        def face(p, t):
            out.append(self._facing(np.array([p], np.float32), np.array([[self.uv(np.float32(u), np.float32(v)) for u, v in t]], np.float32)))
        z, shut = float(y1), bool(self.leaf[y1 - 1 + PAD, door + PAD])
        for y in range(y0 - 3, y1):                       # solid below, for when it is cut open around somebody
            for x in range(x0 - 1, x1):
                face(((x, 0, y), (x, 0, y + 1), (x + 1, 0, y + 1), (x + 1, 0, y)), ((wall + .1, 15.2), (wall + .1, 15.8), (wall + .9, 15.8), (wall + .9, 15.2)))
        for y, x in np.argwhere(self.raised[y0 + PAD : y1 + PAD, x0 + PAD : x1 + PAD]) + (y0, x0):   # behind the end of the castle wall
            h = lambda cx, cy: float(self.rock[y + cy + PAD, x + cx + PAD])
            c = ((0, 0), (0, 1), (1, 1), (1, 0))
            face([(x + i, h(i, j), y + j) for i, j in c], [(x + .02 + .96 * i, y - 2 + .02 + .96 * j) for i, j in c])
        for x in range(x0, x1):
            l, r = (float(self.rock[y1 + PAD, u + PAD]) for u in (x, x + 1))
            row, low = float(y1 - 1), 1.0
            if x == door:
                if shut:
                    face(((x, DOOR, z), (x, 0, z), (x + 1, 0, z), (x + 1, DOOR, z)), ((x + .02, row + .02), (x + .02, row + .98), (x + .98, row + .98), (x + .98, row + .02)))
                else:                                     # open: a dark way in
                    n = z - 1.9
                    w = wall + .5
                    face(((x, DOOR, n), (x, 0, n), (x + 1, 0, n), (x + 1, DOOR, n)), ((w, 15.2), (w, 15.8), (w, 15.8), (w, 15.2)))
                    s = ((wall + .02, 0.02), (wall + .02, 1.98), (wall + .98, 1.98), (wall + .98, 0.02))
                    face(((x, DOOR, n), (x, 0, n), (x, 0, z), (x, DOOR, z)), s)
                    face(((x + 1, DOOR, z), (x + 1, 0, z), (x + 1, 0, n), (x + 1, DOOR, n)), s)
                    f = self.w + door
                    face(((x, .01, n), (x, .01, z), (x + 1, .01, z), (x + 1, .01, n)), ((f + .02, y1 + .02), (f + .02, y1 + .98), (f + .98, y1 + .98), (f + .98, y1 + .02)))
                face(((x, l, z), (x, DOOR, z), (x + 1, DOOR, z), (x + 1, r, z)), ((x + .02, row - 1 + .1), (x + .02, row - .02), (x + .98, row - .02), (x + .98, row - 1 + .1)))
                continue
            own = x if x > x0 else x0 + 1
            face(((x, low, z), (x, 0, z), (x + 1, 0, z), (x + 1, low, z)), ((own + .02, row + .02), (own + .02, row + .98), (own + .98, row + .98), (own + .98, row + .02)))
            up = y0 - 1.0                                 # rock, from higher up the same cliff
            face(((x, l, z), (x, low, z), (x + 1, low, z), (x + 1, r, z)), ((x + .02, up - (l - low) + 1), (x + .02, up + .98), (x + .98, up + .98), (x + .98, up - (r - low) + 1)))
        return out

    def _feet(self, y, x, south, rows, z0, z1):
        """Outer walls stand where the game draws their foot. That is up to four squares in front of the room behind them,
        so the building is made that much deeper, and every piece of one front stands on the same line."""
        self.deep = np.zeros((self.H, self.W), bool)
        at = np.full((self.H, self.W), -1)
        at[y, x] = np.arange(len(y))
        line = np.zeros((self.H, self.W), bool)
        line[y[south], x[south]] = True
        r = np.zeros((self.H, self.W), int)
        r[y, x] = rows
        foot = lambda v, u: (min(v + 1 + r[v, u], self.H - 1), u)
        outside = lambda v, u: not self.indoors[foot(v, u)] or self.roofed[v, u] and not self.roofed[foot(v, u)]
        for v in np.unique(y[south]):
            u = 0
            while u < self.W:
                if not line[v, u]:
                    u += 1
                    continue
                end = u
                while end < self.W and line[v, end]:
                    end += 1
                run = list(range(u, end))
                while run:                                # a run changes where a room begins below it
                    first = next((q for q in run if r[v, q]), None)
                    if first is None:
                        break
                    side, n = outside(v, first), 0
                    while n < len(run) and (not r[v, run[n]] or outside(v, run[n]) == side):
                        n += 1
                    part, run = run[:n], run[n:]
                    if side:
                        i = at[v, part]
                        z1[i] = v + 1 - PAD + np.bincount([r[v, q] for q in part if r[v, q]]).argmax()
                        z0[i] = np.minimum(v - PAD + SHIFT, z1[i] - 0.1)
                        self.deep[v, part] = True
                u = end

    def _roof(self, m):
        """A plain hipped roof over one building, laid with the roof tiles the game uses for each side of it."""
        y, x = np.nonzero(m)
        # where each line between two rows of squares is: walls have moved forward to their feet
        line = {}
        for v, u in zip(y, x):
            if not m[v - 1, u]:
                line.setdefault(v, self.Z0[v, u])
        for v, u in zip(y, x):
            if not self.raised[v + 1, u]:
                line[v + 1] = self.Z1[v, u]
        for v, u in zip(y, x):
            if not m[v + 1, u]:
                line.setdefault(v + 1, self.Z1[v, u])
        rows = sorted(line)
        zs = np.maximum.accumulate([line[v] for v in rows])
        Z = lambda v: np.interp(v, rows, zs)
        fine = np.pad(np.repeat(np.repeat(m, 2, 0), 2, 1), 1)
        d = (fine[:-1, :-1] & fine[1:, :-1] & fine[:-1, 1:] & fine[1:, 1:])
        depth, now = np.zeros(d.shape, int), d
        for _ in range(8):                                # squares to the nearest edge, straight or diagonal: this is a hipped roof
            depth += now
            p = np.pad(now, 1)
            now = np.logical_and.reduce([p[1 + a : p.shape[0] - 1 + a, 1 + b : p.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        self.slope[...] = np.maximum(self.slope, depth[::2, ::2] * 0.5 * PITCH)
        cell = self._tiles(m)
        # half squares, each cut along its slope
        P, T, high = [], [], float(self.tall[y[0], x[0]])
        empty = ~np.pad(self.raised, 1)
        def corner(j, i):
            h = depth[j, i] * 0.5 * PITCH
            px, pz = i / 2 - PAD, Z(j / 2)
            if depth[j, i] == 0:                          # the eaves reach out a little
                q = [(sy, sx) for sy in (0, 1) for sx in (0, 1) if empty[(j + 1) // 2 + (sy if j % 2 == 0 else 0), (i + 1) // 2 + (sx if i % 2 == 0 else 0)]]
                ox, oz = np.sign(sum(2 * sx - 1 for _, sx in q)), np.sign(sum(2 * sy - 1 for sy, _ in q))
                px, pz = px + ox * EAVE, pz + oz * EAVE
                h -= EAVE * PITCH * bool(ox or oz)
            return px, high + h + 0.01, pz
        for v, u in zip(y, x):
            for a in (0, 1):
                for b in (0, 1):
                    j, i = 2 * v + a, 2 * u + b
                    c = (j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)
                    D = [depth[q] for q in c]
                    tris = ((0, 1, 2), (0, 2, 3)) if D[1] == D[3] else ((0, 1, 3), (1, 2, 3))
                    for tri in tris:
                        q = [c[s] for s in tri]
                        A = np.array([[r[0] - q[0][0], r[1] - q[0][1]] for r in q[1:]], float)
                        gy, gx = np.linalg.solve(A, [depth[r] - depth[q[0]] for r in q[1:]])
                        side = 4 if abs(gy) + abs(gx) < 1e-6 else (1 if gy > 0 else 0) if abs(gy) >= abs(gx) else (3 if gx > 0 else 2)
                        ty, tx = cell[side]
                        P.append([corner(*r) for r in q])
                        T.append([self.uv(self.sx[ty, tx] + .02 + .96 * (r[1] / 2 - u), self.sy[ty, tx] + .02 + .96 * (r[0] / 2 - v)) for r in q])
        P, T = np.array(P, np.float32), np.array(T, np.float32)
        N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        N *= np.where(N[:, 1:2] < 0, -1, 1)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        return np.concatenate([P, np.repeat(N[:, None], 3, 1), T], 2).reshape(-1, 8).astype(np.float32)

    def _tiles(self, m):
        """Where on the map to find the roof tiles for each side of a building: south, north, east, west, top."""
        bid = np.pad(self.roof_ids, PAD, "edge")
        if self.sides is None:                            # the ones used most on the whole map, for buildings too small to tell
            self.sides = {}
            count = [np.zeros(64, int) for _ in range(4)]
            for q in self.closed:
                for i, (sel, lit) in enumerate(self._facets(q)):
                    count[i] += np.bincount(bid[sel & lit], minlength=64)
            for i, c in enumerate(count):
                if c.any():
                    self.sides[i] = tuple(np.argwhere(self.cover & self.light & (bid == c.argmax()))[0])
        cell = {}
        for i, (sel, lit) in enumerate(self._facets(m)):
            many = np.bincount(bid[sel & lit], minlength=64)
            if many.max() >= max(1, 0.25 * sel.sum()):    # else that side is in the shade: it gets the tiles of the other one
                cell[i] = tuple(np.argwhere(sel & lit & (bid == many.argmax()))[0])
        for a, b in ((0, 1), (1, 0), (2, 3), (3, 2)):
            if a not in cell:
                cell[a] = self.sides.get(a) if a == 0 and a in self.sides else cell.get(b) or self.sides.get(a) or self.sides.get(b)
        some = next((c for c in cell.values() if c), None) or tuple(np.argwhere(m)[0])
        cell = {k: v or some for k, v in cell.items()}
        if self.number == abbey.NUMBER and self.cover[abbey.RED[0] + PAD, abbey.RED[1] + PAD] and m[:, : 16 + PAD][: 24 + PAD].any():
            cell[2] = cell[3] = (abbey.RED[0] + PAD, abbey.RED[1] + PAD)                    # its sides are in the shade
        cell[1] = cell[4] = cell[0]                       # the game hardly shows the backs of roofs
        return cell

    def _facets(self, m):
        """Per side of a roof: its squares, and which of them show plain tiles (not the edge above the wall)."""
        near = np.stack([self._reach(m, dy, dx) for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))])
        best = near.min(0)
        lit = self.light & (near[0] > 1)
        return [(m & (near[i] == best) & ((near == best).sum(0) == 1), lit) for i in range(4)]

    def _reach(self, m, dy, dx):
        """How many squares there are from each square to the edge in one direction."""
        out, now = np.zeros(m.shape, int), m.copy()
        for _ in range(40):
            out += now
            now = m & now & np.roll(np.roll(m, -dy * (_ + 1), 0), -dx * (_ + 1), 1)
        return out

    def _cave(self):
        """The walls of a room in the rock, which has no wall tops: what stands at its edge."""
        m = np.zeros_like(self.stub)
        if not self.room or self.number not in (7, 31) or (self.raised & self.own).any():
            return m
        edge = grow(~self.own, 1) & self.stub & self.own & ~self.leaf
        if self.number < 18:
            return edge
        for b in blobs(self.stub & self.own & ~self.leaf):
            m |= b if (b & edge).any() else False
        return m

    def _boxes(self, foot):
        """Furniture, altars and the castle's round tower: they stand on their own squares."""
        out, wall = [], 2.0 * self.w
        height = np.zeros((self.H, self.W), np.float32)
        height[self.kind == LOW] = SEAT
        height[self.stub & (self.kind != LOW)] = 0.9
        height[self.stub & self.leaf] = DOOR
        height[np.pad(self.turned, PAD)] = 0              # those are built by rounds.py
        for x, y in FLAT.get(self.number, ()):
            height[y + PAD, x + PAD] = 0.08
        height[self._cave()] = self.high
        if self.number in POSTS:
            height[np.isin(np.pad(self.base, PAD), POSTS[self.number][0]) & self.inside] = POSTS[self.number][1]
        for x0, y0, x1, y1, z in TALL.get(self.number, ()):
            height[y0 + PAD + 2 : y1 + PAD, x0 + PAD : x1 + PAD] = z * self.lone[y0 + PAD + 2 : y1 + PAD, x0 + PAD : x1 + PAD]
        height[self.cover & ~self.lone] = 0
        if (self.number, self.room) == shrine.PLACE:
            height[...] = 0
        self.box = height
        y, x = np.nonzero(height)
        X, Z, h = x - PAD, y - PAD, height[y, x]
        # the tower is as deep as the rooms in it, whose walls stand further down the map than they are drawn
        Z = Z + (SHIFT - 1) * (self.lone[y, x] & (height[y - 1, x] == 0))
        up = self.lift[y, x] * ~self.lone[y, x]
        sx, sy = self.sx[y, x].astype(np.float32), self.sy[y, x].astype(np.float32)
        C4 = ((0, 0), (0, 1), (1, 1), (1, 0))
        p = np.stack([np.stack([X + cx, h + up, np.where(cy, np.floor(Z) + 1, Z)], -1) for cx, cy in C4], 1)
        # a door or window at the foot of a cliff belongs on its front; the top there goes on from the square behind
        stub = self.stub & (self.kind != LOW)
        front = stub[y, x] & (height[np.minimum(y + 1, self.H - 1), x] == 0) & stub[np.maximum(y - 1, 0), x] & (self.number in AUTO)
        front |= self.stub[y, x] & self.leaf[y, x]
        sy_ = np.where(front, np.maximum(sy - 1, 0), sy)
        out.append(self._facing(p, np.stack([self.uv(sx + .02 + .96 * cx, sy_ + .02 + .96 * cy) for cx, cy in C4], 1)))
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            o = height[np.clip(y + dy, 0, self.H - 1), np.clip(x + dx, 0, self.W - 1)]
            lone = self.lone[y, x]
            m = (o < h - 1e-3) & ~(lone & (dy > 0 or self.number in TOWER_STONE))
            seat = h == np.float32(SEAT)
            Xa = np.where(lone & (dy <= 0), wall, sx)
            sy = sy_ if dx else self.sy[y, x].astype(np.float32)   # not the door again on its sides
            Y0 = np.where(lone, sy - 6 if dy > 0 else 0, np.where(seat, sy + 0.6, sy))
            Y1 = np.where(lone, sy + 1 if dy > 0 else 6.5, np.where(seat, sy + 0.98, sy + 1))
            Y0 = np.maximum(Y0, 0)
            xa = X + (dx > 0) if dx else X
            za = Z if dx else np.floor(Z) + 1 if dy > 0 else Z
            out.append(self._side(dx, dy, xa[m], za[m], (xa if dx else xa + 1)[m], (np.floor(za) + 1 if dx else za)[m], (h + up)[m], (np.maximum(o, 0) + self.lift[np.clip(y + dy, 0, self.H - 1), np.clip(x + dx, 0, self.W - 1)])[m], Xa[m], Y0[m], Y1[m]))
        for c in COUNTERS.get(self.number, ()):
            out += self._counter(*c)
        out += tavern.wardrobe(self)
        if getattr(self, "pieces", None):
            out += furniture.build(self)
            out += tavern.build(self) + tavern.boards(self)
            if self.hole.any():                           # what stands down there is not under water
                for q in out:
                    q[q[:, 1] < -0.05, 3:6] *= 0.5
        out += furniture.extras(self) if self.number < 18 else []
        for x0, y0, x1, y1, z in TALL.get(self.number, ()):
            if self.own[y1 - 1 + PAD, x0 + PAD] and self.lone[y1 - 1 + PAD, x0 + PAD]:
                out += self._tower(x0, y0, x1, y1, z)
        return out

    def _tower(self, x0, y0, x1, y1, z):
        """The front of the tower, from the floor before it up, with its door as high as any other."""
        out, low = [], float(self.lift[y1 + PAD, x0 + PAD])
        one = (z - low) / (y1 - y0)
        def piece(x, hi, lo, ya, yb, src=None):
            a, zf = np.array([float(x)]), float(y1)
            out.append(self._side(0, 1, a, a * 0 + zf, a + 1, a * 0 + zf, a * 0 + hi, a * 0 + lo, a if src is None else a * 0 + src, a * 0 + ya, a * 0 + yb))
        if self.number in TOWER_STONE:
            sx, sy = TOWER_STONE[self.number]
            back, n = y0 + 1 + SHIFT, max(1, round((z - low) / 2))
            for dx, dy, xa, za, xb, zb in ((-1, 0, x0, back, x0, y1), (1, 0, x1, back, x1, y1), (0, -1, x0, back, x1, back)):
                m = round(abs(xb - xa) + abs(zb - za))
                i, j = (v.ravel() for v in np.meshgrid(np.arange(m), np.arange(n)))
                at = lambda a, b, s: a + (b - a) * s / m
                step = (z - low) / n
                out.append(self._side(dx, dy, at(xa, xb, i), at(za, zb, i), at(xa, xb, i + 1), at(za, zb, i + 1), z - j * step, z - (j + 1) * step, sx + i % 2.0, sy + 0.0 * i, sy + 2.0 + 0 * i))
        for x in range(x0, x1):
            if self.doorway[y1 - 1, x]:
                top = low + DOOR
                piece(x, z, top, y0, y1 - DOOR / one)
                if self.leaf[y1 - 1 + PAD, x + PAD]:
                    piece(x, top, low, y1 - 1, y1)
                else:                                     # open: a dark way in
                    a, w = np.ones(1), 2.0 * self.w
                    out.append(self._side(0, 1, a * x, a * (y1 - 0.9), a * x + 1, a * (y1 - 0.9), a * top, a * low, a * w, a * 15.2, a * 15.8))
                    for d, e in ((1, x), (-1, x + 1)):
                        out.append(self._side(d, 0, a * e, a * (y1 - 0.9), a * e, a * y1, a * top, a * low, a * w, a * 0, a * 1.4))
                    self.porch[y1 - 1 + PAD, x + PAD] = True
            elif self.raised[y1 - 1 + PAD, x + PAD]:      # a wall runs up to the tower here: its picture is not the tower's
                k = next(v for v in range(y0, y1) if self.raised[v + PAD, x + PAD])
                piece(x, z, z - (k - y0) * one, y0, k)
                piece(x, z - (k - y0) * one, low, k, y1, src=x + 1)
            else:
                piece(x, z, low, y0, y1)
        return out

    def _seams(self):
        """A room's walls stand a little further down the map than they are drawn: the floor goes on to their feet."""
        out = []
        def strip(x, y, a, b):                            # square x, y of the padded map, from a to b
            c = [(x - PAD + u, self.lift[y, x], v) for u, v in ((0, a), (0, b), (1, b), (1, a))]
            t = [self.uv(np.float32(self.sx[y, x] + self.w + .02 + .96 * u), np.float32(self.sy[y, x] + .02 + min(b - a, .96) * v)) for u, v in ((0, 0), (0, 1), (1, 1), (1, 0))]
            out.append(self._facing(np.array([c], np.float32), np.array([t], np.float32)))
        for y, x in np.argwhere(self.own):
            if self.raised[y, x] and not self.own[y + 1, x] and y + 1 - PAD < self.Z0[y, x] < y + 2 - PAD and not self.arch[y, x]:
                strip(x, y, y + 1.0 - PAD, self.Z0[y, x] + 0.02)
            if not self.own[y - 1, x]:
                v = next((q for q in range(y - 1, y - 4, -1) if self.raised[q, x]), None)
                if v is not None and y - PAD - 1 < self.Z1[v, x] < y - PAD and not self.arch[v, x]:
                    strip(x, y, self.Z1[v, x] - 0.02, float(y - PAD))
        return out

    def _machines(self):
        """The machine room: round pipes and three machines with a crystal each, where the game draws them."""
        out, R = [], 0.13
        def faces(p, t):
            out.append(self._facing(np.array(p, np.float32), np.stack([self.uv(np.float32(t)[..., 0], np.float32(t)[..., 1])], 0)[0]))
        def ring(c, along, r, n=12):
            along = along / np.linalg.norm(along)
            u = np.cross(along, (0, 1, 0) if abs(along[1]) < 0.9 else (0, 0, 1)); u /= np.linalg.norm(u)
            v = np.cross(u, along)
            return [c + r * (np.cos(a) * u + np.sin(a) * v) for a in np.arange(n) * 2 * np.pi / n], [np.cos(a) * u + np.sin(a) * v for a in (np.arange(n) + 0.5) * 2 * np.pi / n]
        shade = lambda n: 8.065 + 0.21 * min(1.0, 1.5 * (1 - (n[1] if abs(n[1]) > 0.05 else 0.6 + 0.3 * (n[0] - n[2]))))   # light above, dark below, as the pipes are drawn
        def tube(a, b, r, x0=53.08, x1=53.5):
            (p, n), (q, _) = ring(a, b - a, r), ring(b, b - a, r)
            P, T = [], []
            for i in range(len(p)):
                j, s = (i + 1) % len(p), shade(n[i])
                f = [p[i], q[i], q[j], p[j]]
                if np.dot(np.cross(f[1] - f[0], f[3] - f[0]), n[i]) < 0:
                    f = f[::-1]
                P.append(f); T.append([(x0, s - .015), (x1, s - .015), (x1, s + .015), (x0, s + .015)])
            faces(P, T)
        def disc(c, along, r, pic):
            p, _ = ring(c, along, r)
            P = [[c, p[i], p[(i + 1) % 12], c] for i in range(12)]
            P = [f if np.dot(np.cross(f[1] - f[0], f[2] - f[0]), along) > 0 else f[::-1] for f in P]
            faces(P, [[pic] * 4] * len(P))
        def ball(c, r):
            P, T = [], []
            at = lambda i, j: np.array([np.cos(j) * np.cos(i), np.sin(j), np.cos(j) * np.sin(i)])
            for i in range(10):
                for j in range(-3, 3):
                    a, b, c_, d = (at(u * np.pi / 5, v * np.pi / 6) for u, v in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)))
                    n = a + b + c_ + d
                    f = [c + r * q for q in (a, b, c_, d)]
                    if np.dot(np.cross(f[2] - f[0], f[3] - f[1]), n) < 0:
                        f = f[::-1]
                    s = shade(n / np.linalg.norm(n))
                    P.append(f); T.append([(53.1, s), (53.2, s), (53.2, s + .01), (53.1, s + .01)])
            faces(P, T)
        def pipe(*points, joints=()):
            points = [np.array(p, float) for p in points]
            for a, b in zip(points, points[1:]):
                tube(a, b, R)
                n = (b - a) / np.linalg.norm(b - a)
                for k in joints:                          # collars, so far along each piece
                    m = a + (b - a) * k
                    tube(m - n * .045, m + n * .045, R * 1.28, 53.78, 53.84)
                    for s in (-1, 1):
                        disc(m + s * n * .045, s * n, R * 1.28, (53.8, 8.28))
            for p in points[1:-1]:
                ball(p, R)
        L = R + 0.02                                      # lying on the floor
        for z in (6.24, 6.52, 6.8):
            pipe((50, L, z), (52.1, L, z), joints=(0.3 + (z == 6.52) * 0.2, 0.85))
        for z in (8.2, 8.5, 8.8):
            pipe((50, L, z), (52.1, L, z), joints=(0.55 - (z == 8.5) * 0.2, 0.85))
        for z in (7.22, 7.5, 7.78):
            pipe((54.9, L, z), (56, L, z), joints=(0.7 - (z == 7.5) * 0.35,))
        for x in (52.2, 52.8):
            pipe((x, L, 6.9), (x, L, 8.1), joints=(0.4,))
            pipe((x, L, 8.9), (x, L, 10.35), joints=(0.5,))
        pipe((52.9, L, 8.2), (54.2, L, 8.2), joints=(0.7,))
        pipe((52.9, L, 8.5), (54.2, L, 8.5), (54.2, L, 7.9), joints=(0.3,))
        pipe((52.9, L, 8.8), (54.8, L, 8.8), (54.8, L, 7.9), joints=(0.45,))
        back, side = 4.92 + R + .02, 50 + R + .02         # along the walls
        pipe((51.2, 2.1, 4.9), (51.2, 2.1, back), (51.2, 1.2, back), (51.2, 1.2, 6.08), (side, 1.2, 6.08), (side, 1.2, 9.35), joints=(0.6,))
        pipe((51.2, 1.75, back), (51.85, 1.75, back), (51.85, 0, back), joints=(0.45,))
        pipe((51.52, 1.3, 4.9), (51.52, 1.3, back), (51.52, 0, back), joints=(0.6,))
        pipe((50, 0.75, 7.2), (50.45, 0.75, 7.2), (50.45, 0, 7.2), joints=(0.5,))
        pipe((50, 0.6, 7.65), (50.3, 0.6, 7.65), (50.3, 0, 7.65), joints=(0.5,))
        pipe((55.05, 1.0, 5.4), (54.5, 1.0, 5.4), (54.5, 0, 5.4), joints=(0.5,))
        for x, y in ((52, 6), (54, 7), (52, 8)):
            H, top = 0.58, (y - 0.275, y + 0.625)         # its top in the picture, drawn half a square up
            X0, X1, Z0, Z1 = x + .04, x + .96, y + .05, y + .95
            pic = lambda p: (p[0], top[0] + (p[2] - Z0) / (Z1 - Z0) * (top[1] - top[0]))
            c = 0.13
            rim = [(X0 + c, Z0), (X1 - c, Z0), (X1, Z0 + c), (X1, Z1 - c), (X1 - c, Z1), (X0 + c, Z1), (X0, Z1 - c), (X0, Z0 + c)]
            mid = np.array([x + .5, H, y + .5])
            P = [[mid, (*[b[0]], H, b[1]), (a[0], H, a[1]), mid] for a, b in zip(rim, rim[1:] + rim[:1])]
            faces(P, [[pic(p) for p in f] for f in P])
            P, T = [], []
            for a, b in zip(rim, rim[1:] + rim[:1]):
                n = np.array([a[0] + b[0] - 2 * mid[0], 0, a[1] + b[1] - 2 * mid[2]])
                for lo, hi, t in ((0, H - .1, ((x + .32, y + .74), (x + .68, y + .96))), (H - .1, H, ((x + .3, y - .265), (x + .7, y - .235)))):
                    f = [np.array(v) for v in ((a[0], hi, a[1]), (a[0], lo, a[1]), (b[0], lo, b[1]), (b[0], hi, b[1]))]
                    g = [(t[0][0], t[0][1]), (t[0][0], t[1][1]), (t[1][0], t[1][1]), (t[1][0], t[0][1])]
                    if np.dot(np.cross(f[1] - f[0], f[3] - f[0]), n) < 0:
                        f, g = f[::-1], g[::-1]
                    P.append(f); T.append(g)
            faces(P, T)
            out_, in_, h = (x + .2, y - .1, x + .8, y + .46), (x + .29, y - .03, x + .71, y + .39), H + .16
            place = lambda u, v, h_: (u, h_, Z0 + (v - top[0]) / (top[1] - top[0]) * (Z1 - Z0))
            o = [(out_[0], out_[1]), (out_[2], out_[1]), (out_[2], out_[3]), (out_[0], out_[3])]
            i = [(in_[0], in_[1]), (in_[2], in_[1]), (in_[2], in_[3]), (in_[0], in_[3])]
            P, T = [[place(*i[q], h) for q in (0, 3, 2, 1)]], [[i[q] for q in (0, 3, 2, 1)]]
            for q in range(4):
                k = (q + 1) % 4
                P.append([place(*i[q], h), place(*i[k], h), place(*o[k], H), place(*o[q], H)])
                T.append([i[q], i[k], o[k], o[q]])
            faces(P, T)
        return out

    def _crown(self, floor, outer, tower):
        """The open top of a tower: a wall all round with blocks standing on it, on a ledge that widens from the tower below."""
        out, wall = [], 2.0 * self.w
        thick, low, high, drop, block = 0.55, 0.42, 0.95, 0.7, 0.6
        fx, fy = floor[0] + 1, floor[3] - 1               # a plain square of the floor
        ex, ey = floor[0] - 1, floor[1] + 1               # the picture of the blocks: a light top and a dark front
        X0, Z0, X1, Z1 = map(float, outer)
        x0, z0, x1, z1 = X0 + thick, Z0 + thick, X1 - thick, Z1 - thick
        def face(p, t, n):
            p, t = np.array([p], np.float32), np.array([[self.uv(np.float32(a), np.float32(b)) for a, b in t]], np.float32)
            if np.dot(np.cross(p[0, 1] - p[0, 0], p[0, 3] - p[0, 0]), n) < 0:
                p, t = p[:, ::-1], t[:, ::-1]
            out.append(self._facing(p, t))
        def flat(a, b, c, d, h, t):                       # t: left, top, right, bottom in the picture
            face(((a, h, b), (a, h, d), (c, h, d), (c, h, b)), ((t[0], t[1]), (t[0], t[3]), (t[2], t[3]), (t[2], t[1])), (0, 1, 0))
        def upright(p, q, lo, hi, n, t):
            face(((*p[:1], hi, p[1]), (p[0], lo, p[1]), (q[0], lo, q[1]), (q[0], hi, q[1])), ((t[0], t[1]), (t[0], t[3]), (t[2], t[3]), (t[2], t[1])), n)
        stone = (lambda i: (TOWER_STONE[self.number][0] + i % 2, TOWER_STONE[self.number][1])) if self.number in TOWER_STONE else lambda i: (wall, 0)
        cap, dark = (ex + .1, ey + .1, ex + .88, ey + .5), (ex + .42, ey + .68, ex + .88, ey + .93)
        # the floor goes on to the wall
        pave = lambda a, b, c, d: [flat(u, v, min(np.floor(u) + 1, c), min(np.floor(v) + 1, d), 0.0, (self.w + fx + u % 1 + .01, fy + v % 1 + .01, self.w + fx + (min(np.floor(u) + 1, c) - u) + u % 1 - .01, fy + (min(np.floor(v) + 1, d) - v) + v % 1 - .01))
                                   for u in np.unique(np.append(np.arange(np.floor(a), c), a)) if u >= a for v in np.unique(np.append(np.arange(np.floor(b), d), b)) if v >= b]
        if z0 < floor[1]: pave(x0, z0, x1, floor[1])
        pave(x0, floor[3], x1, z1)
        pave(x0, floor[1], floor[0], floor[3])
        pave(floor[2], floor[1], x1, floor[3])
        ring = lambda r: ((r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3]))
        for (a, b), (c, d), (e, f), n in ((ring(outer)[i], ring(outer)[(i + 1) % 4], (ring(tower)[i], ring(tower)[(i + 1) % 4]), n) for i, n in enumerate(((0, 0, -1), (1, 0, 0), (0, 0, 1), (-1, 0, 0)))):
            m = int(round(abs(c - a) + abs(d - b)))
            at = lambda p, q, s: (p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s)
            for i in range(m):                            # the outside, and the ledge under it, narrowing to the tower
                p, q, r, s = at((a, b), (c, d), i / m), at((a, b), (c, d), (i + 1) / m), at(e, f, i / m), at(e, f, (i + 1) / m)
                X, Y = stone(i)
                upright(p, q, -0.05, low, n, (X + .02, Y + .01, X + .98, Y + .47))
                face(((p[0], -.05, p[1]), (r[0], -drop, r[1]), (s[0], -drop, s[1]), (q[0], -.05, q[1])), ((X + .02, Y + 1.01), (X + .02, Y + 1.7), (X + .98, Y + 1.7), (X + .98, Y + 1.01)), (n[0], -.5, n[2]))
        for (a, b), (c, d), n in (((x0, z0), (x1, z0), (0, 0, 1)), ((x1, z0), (x1, z1), (-1, 0, 0)), ((x0, z1), (x1, z1), (0, 0, -1)), ((x0, z0), (x0, z1), (1, 0, 0))):
            m = int(round(abs(c - a) + abs(d - b)))
            for i in range(m):
                upright((a + (c - a) * i / m, b + (d - b) * i / m), (a + (c - a) * (i + 1) / m, b + (d - b) * (i + 1) / m), 0.0, low, n, (stone(i)[0] + .02, stone(i)[1] + .01, stone(i)[0] + .98, stone(i)[1] + .43))
        # its top, and the blocks: one on each corner and as many between as fit, evenly
        for a, b, c, d in ((X0, Z0, X1, z0), (X0, z1, X1, Z1), (X0, z0, x0, z1), (x1, z0, X1, z1)):
            flat(a, b, c, d, low, (ex + .15, ey + .2, ex + .8, ey + .45))
        blocks = [(a, b, a + thick, b + thick) for a in (X0, x1) for b in (Z0, z1)]
        for along, size in ((0, x1 - x0), (1, z1 - z0)):
            n = int(round((size - 0.42) / (block + 0.42)))
            gap = (size - n * block) / (n + 1)
            for i in range(n):
                s = (x0, z0)[along] + gap + i * (block + gap)
                blocks += [(s, k, s + block, k + thick) if along == 0 else (k, s, k + thick, s + block) for k in ((Z0, z1), (X0, x1))[along]]
        for a, b, c, d in blocks:
            flat(a, b, c, d, high, cap)
            for p, q, n in (((a, d), (c, d), (0, 0, 1)), ((a, b), (c, b), (0, 0, -1)), ((a, b), (a, d), (-1, 0, 0)), ((c, b), (c, d), (1, 0, 0))):
                upright(p, q, low, high, n, dark)
        if self.number == 0:                              # the telescope on its table, pointing up over the wall
            a, b, r = np.array([55.5, SEAT + 0.12, 37.62]), np.array([55.5, SEAT + 0.78, 36.55]), 0.085
            u, v = np.array([1.0, 0, 0]), np.cross(np.array([1.0, 0, 0]), b - a)
            v /= np.linalg.norm(v)
            tube = lambda p, q, r: [face((p + r * c0, p + r * c1, q + r * c1, q + r * c0), ((t[0], t[1]), (t[0], t[3]), (t[2], t[3]), (t[2], t[1])), c0 + c1)
                                    for c0, c1, t in ((u + v, v - u, cap), (v - u, -u - v, dark), (-u - v, u - v, dark), (u - v, u + v, cap))]
            ends = lambda p, r, n: face((p + r * (u + v), p + r * (v - u), p - r * (u + v), p + r * (u - v)), ((dark[0], dark[1]), (dark[0], dark[3]), (dark[2], dark[3]), (dark[2], dark[1])), n)
            mid = a + (b - a) * 0.62
            tube(a, mid, r); tube(mid, b, r * 1.35)
            ends(a, r, a - b); ends(b, r * 1.35, b - a); ends(mid, r * 1.35, a - b)
            foot = a + (b - a) * 0.4
            for q in ((55.4, 37.15), (55.6, 37.15), (55.5, 37.4)):
                e = np.array([q[0], SEAT, q[1]])
                for w_ in (np.array([.025, 0, 0]), np.array([0, 0, .025])):
                    for s in (1, -1):
                        n = np.cross(foot - e, w_) * s
                        face((foot - w_, e - w_, e + w_, foot + w_), ((dark[0], dark[1]), (dark[0], dark[3]), (dark[2], dark[3]), (dark[2], dark[1])), n)
        return out

    def _step_back(self, y, x, z0, z1):
        """A wall drawn so low that its shelves have no room to stand out from it goes back by a square, to where its top is drawn."""
        near = np.pad(self.recess == 3, PAD)[y, x]
        z1[near] = np.minimum(z1[near], y[near] - PAD + 2.0)       # not past the end of its drawing
        thin = np.pad(self.recess == 2, PAD)[y, x]
        z1[thin] = z0[thin] + .15                         # or only gets thinner
        back = np.pad(self.recess == 1, PAD)
        k = back[y, x]
        z0[k], z1[k] = z0[k] - 1, y[k] - PAD + 1.0         # to where the floor begins
        side = ~k & (back[y, np.maximum(x - 1, 0)] | back[y, np.minimum(x + 1, self.W - 1)])
        z0[side] -= 1                                     # the walls at its sides start further back too

    def _counter(self, x0, x1, z0, z1, high, t0, t1, f0, f1, r0, r1, _):
        j, i = r0 + PAD, int(x0) + PAD
        if self.cover[j, i] or not self.own[j, i]:
            return []
        self.box[j : r1 + PAD, i : int(np.ceil(x1)) + PAD] = high
        out, wall, cut = [], 2.0 * self.w, np.arange(int(x0), int(np.ceil(x1)))
        a, b = np.maximum(cut, x0).astype(float), np.minimum(cut + 1, x1).astype(float)     # one piece per square across
        n = len(a)
        F = lambda v: np.full(n, float(v))
        corner = ((a, z0, t0), (a, z1, t1), (b, z1, t1), (b, z0, t0))
        p = np.stack([np.stack([x, F(high), F(z)], -1) for x, z, _ in corner], 1)
        out.append(self._facing(p, np.stack([self.uv(np.where(x == a, x + .02, x - .02), F(t)) for x, _, t in corner], 1)))
        out.append(self._side(0, 1, a, F(z1), b, F(z1), F(high), F(0), cut.astype(float) if f1 else F(wall), F(f0 if f1 else 8.1), F(f1 if f1 else 8.1 + high)))
        out.append(self._side(0, -1, a, F(z0), b, F(z0), F(high), F(0), F(wall), F(8.1), F(8.1 + high)))
        zs = np.arange(z0, z1, 1.0)
        for dx, x in ((-1, x0), (1, x1)):
            k = np.full(len(zs), float(x))
            o = np.ones(len(zs))
            out.append(self._side(dx, 0, k, zs, k, np.minimum(zs + 1, z1), high * o, 0 * o, wall * o, 8.1 * o, (8.1 + high) * o))
        return out

    # what the camera and the people need ---------------------------------------------------
    def ground(self, x, z):
        i = int(np.floor(x)) + PAD
        if not (0 <= i < self.W and 0 <= z + PAD < self.H):
            return 0.0
        j = int(np.floor(z)) + PAD
        best = max(float(self.box[j, i] + self.lift[j, i]), float(self.rock[j : j + 2, i : i + 2].mean()) if self.kind[j, i] == ROCK else 0.0)
        if self.number == circus.HALL:
            best = max(best, circus.slope(x, z))
        for q in range(j, j - 6, -1):  # walls and roofs stand a little further down than they are drawn
            if q >= 0 and self.raised[q, i] and self.Z0[q, i] <= z <= self.Z1[q, i] and not self.arch[q, i]:
                best = max(best, float(self.tall[q, i]) + float(self.slope[q : q + 2, i : i + 2].mean()) * self.cover[q, i])
        return max(best, lids.height(self, x, z), keep.height(self, x, z)) + self.soil(x, z)

    def soil(self, x, z):
        """How high the ground lies there on the side of a mountain (hillside.py)."""
        return float(self.hills.under(np.float64(x), np.float64(z))) if self.hills else 0.0

    def blocks(self, x, y, z):
        """Is this point inside a wall, a roof or the top of a doorway?"""
        if engine.blocks(self, x, y, z):
            return True
        if self.hills:
            y -= self.soil(x, z)
        i, j = int(np.floor(x)) + PAD, int(np.floor(z)) + PAD
        if not (0 <= i < self.W and 0 <= j < self.H):
            return False
        for q in range(j, max(j - 6, -1), -1):
            if self.raised[q, i] and self.Z0[q, i] <= z <= self.Z1[q, i]:
                top = float(self.tall[q, i]) + float(self.slope[q : q + 2, i : i + 2].mean()) * bool(self.cover[q, i])
                if (float(self.clearing[q, i]) if self.arch[q, i] else 0.0) <= y <= top:
                    return True
        return y < float(self.box[j, i] + self.lift[j, i]) and self.box[j, i] > 1.2 or lids.blocks(self, x, y, z)

    def stand(self, x, y):
        for f in self.flights:
            if (f.x, f.y) == (x, y):
                return f.middle()
        base = 0.0
        if self.hills:
            base = self.hills.stand(x, y)
            if self.site not in LIFTS:
                return base + self.seats.get((x, y), 0.0)
        if self.number in RELIEF and 0 <= y < self.h and 0 <= x < self.w and self.kind[y + PAD, x + PAD] == ROCK:
            return float(self.rock[y + PAD : y + PAD + 2, x + PAD : x + PAD + 2].mean())
        for u, v0, v1 in self.steps:
            if x == u and v0 <= y <= v1:
                return base + LIFTS[self.number][0] * (v1 - y + 0.5) / (v1 - v0 + 1)
        return base + float(self.lift[y + PAD, x + PAD]) + self.seats.get((x, y), 0.0) if 0 <= y < self.h and 0 <= x < self.w else 0.0

    def hidden(self, x, y):
        """Under a closed roof."""
        return bool(0 <= y < self.h and 0 <= x < self.w and self.cover0[y, x]) or (lambda i: i > 0 and i != self.tented)(0 if self.room else camp.inside(self.number, x, y))
