"""The cave under the mountain of map 28, which one enters from the foot of the mountain: rock stands all round, high behind and low in
front so that one can look in. Its line follows the drawing; the heights are made up."""
from changer import Kit
from grotto import rim

PLACE = (28, 1)
ROCK = (0.1, 15.1, 5.9, 18.9)                             # where the drawing shows it
FLOOR = [(10, 30, 11, 33), (9, 32, 10, 35), (5, 35, 10, 37), (5, 37, 8, 38), (7, 38, 8, 41)]
CHEST = (9, 33)
# the foot of the rock, with the cave to the left of the line: x, z, height, how far the rock goes on behind it
EDGES = [[(9.98, 30.0, 1.9, 1.0), (9.97, 31.3, 1.9, 1.5), (9.8, 31.92, 1.9, 1.8), (9.2, 32.0, 1.9, 2.0), (8.98, 32.2, 1.9, 1.6), (8.97, 34.2, 2.0, 1.2), (8.8, 34.9, 2.1, 1.4),
          (8.2, 35.0, 2.1, 2.0), (6.6, 34.95, 2.2, 2.2), (5.4, 35.02, 2.1, 2.0), (5.0, 35.4, 1.9, 1.4), (4.96, 36.4, 1.4, 1.0), (4.97, 37.4, .8, .8), (5.1, 37.96, .5, .7),
          (6.0, 38.03, .4, .7), (6.8, 38.05, .42, .7), (6.98, 38.5, .42, .8), (6.96, 39.6, .42, .8), (6.98, 41.0, .4, .7)],
         [(8.02, 41.0, .4, .7), (8.04, 39.6, .42, .8), (8.02, 38.0, .42, .8), (8.15, 37.1, .42, .7), (9.0, 37.03, .42, .7), (9.8, 37.0, .5, .7), (10.03, 36.5, .7, .8), (10.03, 35.0, 1.2, 1.0),
          (10.03, 33.6, 1.0, 1.0), (10.2, 33.06, .6, .8), (10.8, 33.0, .6, .8), (11.03, 32.5, .9, .9), (11.03, 31.0, 1.4, 1.0), (11.02, 30.0, 1.6, 1.0)],
         [(11.02, 30.03, 1.7, .9), (10.5, 30.0, 1.8, 1.0), (9.98, 30.03, 1.9, 1.0)]]


def ground(place, pad):
    """Where there is a floor. Nothing else of the map is shown."""
    place.own = place.own.copy()
    place.own[...] = False
    for x0, y0, x1, y1 in FLOOR:
        cut = slice(y0 + pad, y1 + pad), slice(x0 + pad, x1 + pad)
        place.own[cut], place.hole[cut] = True, False
    for m in (place.raised, place.cover, place.lone, place.stub, place.hung, place.leaf):
        m[...] = False
    place.kind[...] = 0


def build(place):
    kit = Kit(place)
    for k, line in enumerate(EDGES):
        rim(kit, line, 3 + k, ROCK)
    (x, y), h, e = CHEST, .62, .03
    l, r, b, f = x + e, x + 1 - e, y + .05, y + .97
    kit.face([(l, h, b), (l, h, f), (r, h, f), (r, h, b)], [(x + e, y + .04), (x + e, y + .5), (x + 1 - e, y + .5), (x + 1 - e, y + .04)])
    kit.face([(l, h, f), (l, 0, f), (r, 0, f), (r, h, f)], [(x + e, y + .5), (x + e, y + .97), (x + 1 - e, y + .97), (x + 1 - e, y + .5)])
    kit.face([(l, h, b), (l, 0, b), (l, 0, f), (l, h, f)], [(x + .06, y + .5), (x + .06, y + .97), (x + .3, y + .97), (x + .3, y + .5)])
    kit.face([(r, h, f), (r, 0, f), (r, 0, b), (r, h, b)], [(x + .7, y + .5), (x + .7, y + .97), (x + .94, y + .97), (x + .94, y + .5)])
    return kit.out
