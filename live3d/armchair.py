"""The big blue armchair on the blue carpet, in the raised hall of the island town (map 32). All places are in squares of the map."""
import numpy as np

from changer import Kit

NUMBER = 32
CARPET = (6, 1, 15, 7)                                    # what is blue in here is no water
SQUARES = [(x, y) for y in (2, 3) for x in (9, 10, 11)]    # where the chair is drawn; the upper row belongs to the wall
STONE = (8, 2)                                            # a square of that wall
SEATS = {(10, 3): .5}


def mark(place, kind):
    l, t, r, b = CARPET
    floor = kind[t:b, l:r]
    floor[floor == 1] = 0
    for x, y in SQUARES:
        kind[y, x] = 3 if y == 2 else 0
        if y == 3:
            place.counter[y, x] = place.refloor[y, x] = True


def keep(place):
    for x, y in SQUARES:
        place.kept[x, y] = len(place.kept)
        if y == 2:
            place.plaster[x, y] = STONE


def dry(wet, pad, sq=24):
    l, t, r, b = CARPET
    wet[(t + pad) * sq : (b + pad) * sq, (l + pad) * sq : (r + pad) * sq] = False


def build(place, pad):
    if not place.own[3 + pad, 10 + pad]:
        return []
    kit = Kit(place, lambda x, y: place.kept_at(place.kept[x, y]))
    blue = tuple(np.add(place.kept_at(place.kept[9, 2]), (.5, .8)))
    kit.box(9.85, 11.17, 0, 1.45, 3.0, 3.32, (9.95, 2.07, 11.05, 2.25), (9.85, 2.12, 11.17, 2.96), blue)
    kit.box(9.94, 11.08, 0, .5, 3.3, 3.98, (9.97, 2.95, 11.05, 3.6), (9.97, 3.62, 11.05, 3.95), blue)
    kit.box(9.36, 9.96, 0, .85, 3.05, 4.02, (9.38, 2.56, 9.96, 3.45), (9.38, 3.45, 9.96, 3.95), blue)
    kit.box(11.06, 11.66, 0, .85, 3.05, 4.02, (11.06, 2.56, 11.64, 3.45), (11.06, 3.45, 11.64, 3.95), blue)
    for v in kit.out:
        v.reshape(-1, 8)[:, 1] += place.lift[4 + pad, 10 + pad]
    return kit.out
