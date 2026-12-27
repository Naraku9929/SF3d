"""Places that lie on more than one level: terraces, cliffs, stages, castles on a rock.

The game draws them flat, with a row of rock or wall below each edge and stairs or ladders from one level to the next. A table says how
high the levels are; which squares belong to which is found on the map itself, by walking from one square of each as far as one gets
without its stairs. Rock and woods in between hang like a net from one level to the other.

Everything is first built as if the ground were flat, and then lifted by as much as the square it stands on (as in hillside.py)."""
import numpy as np

import chasm
import icesteps
from abbey import Faces

GROUND, WATERY, TREE, WALL, LOW, ROCK, VOID = range(7)


class Spec:
    def __init__(self, floors, stairs=(), flat=(), falls=(), cliffs=(), stone=None, walls=(), rooms=None, built=(), bare=False, deep=None, doors=(), sea=None, rest=None, crag=None, mason=(), pave=None, light=(), shore=(), gates=(), nooks=()):
        """floors: (x, y, height) of one square of each level. stairs: left, top, right, bottom, height at the top edge, at the bottom edge.
        flat: left, top, right, bottom, height of squares that are set by hand. falls: water that falls, given like stairs.
        crag: left, top, right, bottom of ground that falls off as bare rock, and the first of 4 x 2 squares with the picture of it.
        cliffs: more squares of bare rock. stone: a square whose picture covers the sides nobody has drawn, and perhaps another for those of a pit.
        walls: like flat, for the walls of houses. built: left, top, right, bottom of what looks like rock and is none.
        bare: all that nobody can walk on, and is not built, is rock or sloping wall. deep: how far down black squares lie. sea: how high all other water lies. rest: and all other ground.
        mason: left, top, right, bottom, height of what is built of stone: every square of it lies level and has upright sides, and is not part of the
        net. With a sixth number it stands that much higher than the floor there, as a parapet does, and shows its own picture from above;
        else it has the picture of the square pave, or of a seventh one, which goes on as far as the foot of the wall that is drawn there.
        shore: water behind a house, where the top of its back wall is drawn.
        nooks: like flat, for floor among walls whose house stands higher.
        gates: doors in such a wall: one steps on their squares to go in.
        light: floor that is drawn in the shade of a wall which does not stand there now; it gets the picture of pave too.
        doors: (x, y) of ways into the rock, which stand up. Stairs with an "x" at the end climb sideways: height at the left, at the right. rooms: how high the squares lie from which stairs lead to other rooms."""
        self.floors, self.stairs, self.flat, self.falls = floors, stairs, flat, falls
        self.cliffs, self.stone, self.walls, self.rooms = cliffs, stone, walls, rooms or {}
        self.shore, self.nooks = shore, nooks
        self.crag, self.mason, self.pave, self.light, self.gates = crag, mason, pave, light, gates
        self.built, self.bare, self.deep, self.doors, self.sea, self.rest = built, bare, deep, doors, sea, rest


def _caravans():                                          # the meadow, and the wooded bank round it
    U = 1.3
    return Spec([(20, 7, U), (30, 5, U), (38, 11, U), (20, 14, 0)], [(22, 8, 23, 10, U, 0), (7, 13, 8, 15, U, 0), (38, 12, 39, 14, U, 0)], [(-12, -12, 61, 0, 8.5), (40, 15, 48, 25, 0)], built=[(37, 6, 41, 11), (17, 5, 23, 6), (16, 26, 28, 34), (31, 26, 38, 33)])


def _meadow():                                            # the same once the caravans have left
    U = 1.3
    return Spec([(20, 7, U), (30, 5, U), (38, 11, U), (20, 14, 0)], [(22, 8, 23, 10, U, 0), (7, 13, 8, 15, U, 0), (38, 12, 39, 14, U, 0)], [(-12, -12, 61, 0, 8.5)], built=[(37, 6, 41, 11), (17, 5, 23, 6)])


def _camp():                                              # the caravans' camp below a steep hillside
    return Spec([(20, 14, 0)], flat=[(-12, -12, 48, 0, 8.5)] + [(48, -1 - i, 62, -i, 1.2 * i) for i in range(8)] + [(48, -12, 62, -8, 8.5)], sea=0, rest=0,  # in the east the wood climbs beside the rock
                built=[(25, 4, 35, 13), (36, 5, 43, 12), (8, 8, 12, 13), (14, 9, 23, 20), (26, 15, 43, 25), (8, 20, 17, 31), (19, 26, 28, 33), (0, 7, 50, 41)])


def _falls():                                             # the village above the waterfall
    U, V = 4.0, 8.0
    return Spec([(18, 12, U), (12, 28, U), (22, 36, 0), (30, 38, 0), (20, 23, U), (25, 34, 0), (29, 38, 0), (33, 42, 0), (10, 10, U)], [(21, 30, 22, 35, U, 0)],
                [(8, 2, 10, 4, V), (10, 0, 14, 2, V), (0, 0, 7, 2, V), (20, 41, 24, 45, 1.2)], [(9, 4, 10, 9, V, U), (25, 28, 27, 33, U, 0)])


def _anchors():                                           # the village on the rocks above the sea
    A, B, C, D = 4.4, 5.8, 7.2, 9.2
    return Spec([(28, 39, A), (28, 32, B), (20, 25, B), (34, 25, C), (40, 29, C), (46, 30, C), (30, 14, C), (23, 8, D), (30, 6, D), (20, 5, 0)],
                [(30, 40, 32, 46, A, 0), (29, 36, 31, 38, B, A), (24, 28, 26, 30, C, B), (36, 31, 38, 33, C, B)],
                [(-12, -12, 14, 14, 0), (35, -12, 60, 8, C + 5), (34, 44, 71, 66, 0), (-12, 47, 71, 66, 0), (62, -12, 71, 66, 0)], built=[(15, 24, 19, 30)], rooms={(25, 18): C, (40, 14): C, (16, 26): B})


def _tower():                                             # the stepped tower that comes up out of the ground
    P, A, B, C, D, E = 1.2, 4.6, 7.2, 9.8, 14.6, 17.4
    return Spec([(9, 54, P), (20, 40, A), (10, 33, B), (22, 25, B), (5, 23, C), (12, 27, C), (15, 17, D), (15, 11, E)],
                [(9, 58, 10, 59.33, P, 0), (26, 29, 27, 30, B, A), (5, 27, 6, 28, C, B), (15, 18, 16, 27, D, C)],
                [(0, 45, 34, 46, 2.4), (0, 58, 34, 71, 0), (-12, 55, 5, 71, 0), (14, 55, 34, 71, 0)], built=[(0, 46, 34, 58), (12, 4, 20, 9)], bare=True, sea=0,
                stone=(10, 30), pave=(10, 33), doors=[(15, 16), (15, 37), (16, 37)], light=[(10, 15, 11, 24), (12, 23, 13, 28)], mason=[
                    (11, 4, 21, 17, E), (11, 4, 12, 13, E, .5), (20, 4, 21, 13, E, .5), (12, 4, 20, 5, E, .5),
                    (13, 17, 18, 18, D), (13, 17, 14, 18, D, .5), (17, 17, 18, 18, D, .5), (11, 17, 13, 24, C), (13, 18, 18, 27, C), (18, 17, 20, 25, C), (20, 17, 21, 26, B),
                    (2, 15, 12, 17, C, .5), (7, 15, 8, 19, C, .5), (2, 19, 8, 21, C, .5), (2, 19, 3, 25, C, .5), (2, 25, 7, 28, C), (2, 28, 3, 30, C), (7, 25, 8, 29, C, .5), (19, 22, 20, 29, C, .5), (7, 29, 20, 32, C),
                    (21, 17, 25, 19, B, .5), (24, 17, 25, 21, B, .5), (24, 21, 30, 23, B, .5), (29, 21, 30, 27, B, .5), (24, 27, 30, 30, B), (29, 30, 30, 31, B), (24, 27, 25, 35, B, .5), (3, 27, 4, 35, B, .5), (3, 35, 25, 38, B), (3, 38, 12, 39, B),
                    (28, 28, 29, 42, A, .5), (12, 38, 13, 42, A, .5), (12, 42, 29, 45, A), (9, 39, 12, 46, 2.4), (10, 45, 21, 47, 0, 0), (5, 56, 14, 58, P), (5, 58, 14, 59, 0, None, (2, 57)), (5, 51, 6, 56, P, .4), (13, 51, 14, 56, P, .4)], walls=[(-12, 46, 5, 55, 0), (14, 46, 34, 55, 0), (5, 46, 14, 51, 0)],
                rooms={(15, 16): D, (15, 37): A, (9, 53): P})


def _fort():                                              # the grey fort: its yard lies higher than the land before the broken wall
    G, R, T = 2.2, 3.7, 5.4
    LAWN, SAND = (3, 22), (9, 19)
    return Spec([(8, 20, G), (22, 2, G), (30, 6, G), (45, 12, G), (57, 20, G), (20, 13, R), (6, 12, T), (4, 8, T + 1.8), (18, 7, T), (8, 33, 0), (8, 36, 0), (13, 36, 0)],
                [(4, 10, 5, 12, T + 1.8, T), (20, 9, 21, 11, T, R), (7, 14, 8, 17, T, G), (8, 27, 9, 31, G, 0)],
                [(2, 0, 18, 6, T + 2.4), (12, 13, 17, 17, G), (13, 30, 14, 33, 1.6), (17, 30, 18, 33, 1.6), (13, 26, 19, 28, G)], cliffs=[(2, 4, 24, 21), (2, 24, 20, 35)], stone=(10, 6), pave=(15, 8), gates=[(9, 7), (16, 11)], mason=[
                    (2, 0, 18, 6, T + 2.4, 0), (18, 0, 20, 4, T + 2.4, 0), (8, 6, 18, 8, T), (3, 6, 7, 7, T + 1.8), (2, 11, 8, 12, T), (2, 6, 3, 11, T + 1.8, .4), (7, 6, 8, 11, T + 1.8, .4), (2, 10, 8, 11, T + 1.8, .4),
                    (2, 11, 3, 14, T, .4), (2, 14, 12, 15, T, .4), (11, 9, 12, 15, T, .4), (11, 9, 23, 10, T, .4), (22, 4, 23, 10, T, .4), (18, 4, 23, 5, T, .4), (18, 5, 22, 6, T),
                    (2, 15, 6, 17, G, None, LAWN), (6, 15, 12, 17, G, None, SAND), (12, 10, 18, 12, G, None, LAWN), (19, 10, 22, 11, R),
                    (18, 10, 19, 17, R, .4), (13, 16, 19, 17, R, .4), (13, 16, 14, 20, R, .4), (13, 19, 21, 20, R, .4), (22, 10, 23, 18, R, .4), (13, 20, 19, 21, G, None, LAWN),
                    (4, 24, 5, 28, G, .4), (18, 24, 19, 27, G, .4), (16, 26, 19, 27, G, .4), (12, 26, 13, 27, G, .5), (5, 26, 12, 28, G, 0), (13, 27, 14, 28, G, 0), (15, 27, 16, 28, G, 0), (10, 28, 11, 29, G, 0),
                    (12, 27, 13, 29, 1.6), (13, 28, 15, 30, 1.6), (16, 27, 19, 30, 1.6), (4, 28, 10, 31, 0, None, SAND), (11, 28, 12, 31, 0, None, SAND), (15, 28, 16, 31, 0, None, LAWN),
                    (4, 29, 5, 34, 1.6, .4), (10, 29, 11, 34, 1.6, .4), (12, 29, 13, 34, 1.6, .4), (14, 29, 15, 34, 1.6, .4), (12, 33, 15, 34, 1.6, .4), (16, 29, 17, 34, 1.6, .4), (18, 29, 19, 34, 1.6, .4), (16, 33, 19, 34, 1.6, .4),
                    (4, 34, 11, 35, 0, None, SAND), (12, 34, 15, 35, 0, None, LAWN), (16, 34, 19, 35, 0, None, LAWN)])


def _cave():                                              # the hall of darkness: a pit round the rock on which the enemy waits
    L, M, T = 1.0, 2.6, 4.6
    return Spec([(13, 25, L), (4, 22, L), (4, 12, M), (13, 13, M), (14, 5, T), (8, 21, M), (17, 21, M)], [(13, 20, 15, 22, M, L), (14, 8, 15, 10, T, M), (3, 18, 5, 20, M, L), (13, 30, 15, 32, L, 0)],
                [(-12, 32, 40, 44, 0)], cliffs=[(8, 3, 20, 10), (8, 10, 11, 15), (9, 12, 21, 15), (7, 20, 12, 24), (16, 20, 21, 24), (0, 27, 28, 32)], built=[(0, 0, 28, 27)], deep=-3.0,
                nooks=[(23, 19, 25, 20, L), (25, 17, 26, 20, L)])          # the corner with the skull and the hidden chest


def _mountain():                                          # the fight on the side of a mountain: down five flights of stairs
    A, B, U, T, G = 3.0, 4.0, 6.9, 5.7, 8.8
    return Spec([(8, 5, G), (10, 12, T), (18, 8, U), (19, 12, T), (18, 18, A), (8, 17, B), (10, 24, 0), (3, 26, 0), (2, 24, 0)],
                [(6, 0, 7, 2.67, 12.2, G), (5, 6.67, 7, 9.67, G, T), (19, 9.67, 20, 10.67, U, T), (17, 12.67, 19, 15.67, T, A), (8, 18.67, 9, 22.67, B, 0), (14, 20.67, 15, 23.67, A, 0)],
                [(-12, -12, 36, 0, 12.2), (18, 0, 24, 3, 12.2), (22, 3, 24, 5, 12.2), (0, 0, 2, 2, 12.2), (0, 26, 24, 42, 0), (-12, 26, 36, 54, 0), (-12, 21, 0, 26, 0)], bare=True, doors=[(10, 22)])


def _throne():                                            # the last castle: the throne on its platform, the carpet before it, and two small rooms one climbs into
    C, U, D, H = .7, 2.8, 2.2, 1.6
    return Spec([(12, 24, 0), (12, 15, C), (10, 8, U), (16, 6, U), (20, 9, U), (16, 9, D), (16, 32, H), (20, 32, H)],
                [(6, 17, 22, 18, C, 0), (6, 11, 8, 13, U, C), (21, 11, 22, 13, U, C), (15, 11, 18, 13, D, C), (16, 7, 17, 8, U, D), (16, 34, 17, 36, H, 0), (20, 34, 21, 36, H, 0)],
                cliffs=[(4, 11, 23, 13), (13, 7, 20, 13), (14, 34, 22, 37)], walls=[(4, 0, 23, 7, U), (0, 3, 4, 13, U), (23, 3, 24, 13, U), (14, 30, 15, 34, H), (18, 30, 19, 34, H), (14, 30, 22, 32, H)],
                stone=(9, 12), pave=(10, 26), mason=[(13, 7, 15, 11, U), (18, 7, 20, 11, U), (4, 11, 6, 13, C), (8, 11, 15, 13, C), (18, 11, 21, 13, C), (22, 11, 23, 13, C),
                                                     (14, 34, 16, 35, H, .4), (17, 34, 20, 35, H, .4), (14, 35, 16, 37, 0), (17, 35, 20, 37, 0)])


def _ice():                                               # platforms of ice above nothing
    B, M, T = 1.2, 3.3, 4.5
    return Spec([(25, 38, 0), (25, 32, B), (18, 31, B), (33, 31, B), (24, 23, M), (20, 18, T), (31, 18, T), (25, 12, T)],
                [(25, 34, 26, 37, B, 0), (17, 26, 18, 29, M, B), (24, 26, 27, 29, M, B), (33, 26, 35, 29, M, B), (19, 19, 20, 21, T, M), (31, 19, 32, 21, T, M), (25, 13, 26, 16, T, M), (25, 39, 26, 43, 0, -4)],
                [(-12, 41, 71, 71, -4), (24, 4, 27, 8, T)], deep=-4.0, bare=True)


def _dragon():                                            # the last hall of all
    U = 1.9
    return Spec([(15, 14, U), (8, 14, U), (22, 14, U), (15, 28, 0), (3, 20, 0), (28, 20, 0)], [(9, 16, 10, 19, U, 0), (14, 16, 17, 19, U, 0), (21, 16, 22, 19, U, 0)],
                cliffs=[(4, 13, 28, 19)], walls=[(5, 0, 27, 6, U)], deep=-3.0, stone=(8, 18, 6, 23), pave=(15, 28),
                mason=[(4, 7, 5, 14, U, 0), (5, 13, 6, 15, U, 0), (6, 14, 7, 16, U, 0), (7, 15, 9, 17, U, 0), (10, 15, 14, 17, U, 0), (17, 15, 21, 17, U, 0), (22, 15, 24, 17, U, 0), (24, 14, 25, 16, U, 0), (25, 13, 26, 15, U, 0),
                       (26, 7, 27, 14, U, 0), (4, 14, 5, 17, 0), (5, 15, 6, 18, 0), (6, 16, 7, 19, 0), (7, 17, 9, 19, 0), (10, 17, 14, 19, 0), (17, 17, 21, 19, 0), (22, 17, 24, 19, 0), (24, 16, 25, 19, 0), (25, 15, 26, 18, 0), (26, 14, 27, 17, 0)])


def _bridge():                                            # the path high on the cliff, and the ledges below it
    M, H = 2.6, 3.7
    return Spec([(8, 7, H), (35, 10, H), (30, 13, M), (20, 11, M), (38, 18, 0), (44, 13, 0)], [(31, 9.67, 32, 10.67, H, M), (36, 11.67, 37, 15.67, H, 0)], [(24, 12, 28, 13, M)])


def _hall():                                              # platforms above nothing, before the statue
    M, T = 1.9, 3.8
    return Spec([(15, 8, T), (8, 14, M), (24, 14, M), (16, 23, M), (6, 24, 0), (16, 28, M), (27, 23, M), (22, 21, M)], [(21, 10, 23, 13, T, M), (9, 9, 11, 11, T, M)],
                [(-12, -12, 44, 0, T)], built=[(0, 0, 32, 9)], walls=[(12, 0, 21, 8, T), (7, 5, 13, 9, T), (20, 5, 25, 9, T)], deep=-4.0, bare=True,
                stone=(9, 20), pave=(16, 17), light=[(-12, -12, 0, 52, (3, 2)), (32, -12, 44, 52, (3, 2))],
                mason=[(7, 9, 9, 10, T, 0), (11, 9, 21, 10, T, 0), (23, 9, 25, 10, T, 0), (7, 10, 9, 11, M), (11, 10, 13, 11, M), (13, 10, 15, 15, -4, None, (14, 38)), (15, 10, 18, 11, M), (18, 10, 20, 15, -4, None, (14, 38)),
                       (20, 10, 21, 13, M), (23, 10, 25, 13, M)])


def _stage():                                             # the theatre
    H = .6
    return Spec([], [(9, 24, 10, 26, 0, H, "x"), (16, 25, 17, 27, H, 0, "x"), (11, 26, 12, 27, H, 0), (15, 26, 16, 27, H, 0), (12, 27, 15, 28, H, 0)],
                [(10, 23, 12, 26, H), (12, 24, 16, 26, H), (12, 26, 15, 27, H)], rest=0)


def _porch():                                             # a few steps up into the ruin
    return Spec([(8, 40, .5)], [(6, 51, 10, 52, .5, 0)], rest=0)


def _spring():                                            # the cave with the waterfall: the ledge with the chest
    T = 1.5
    return Spec([(5, 6, T)], [(6, 8, 7, 10.67, T, 0)], sea=0, rest=0, walls=[(2, 1, 7, 8, T), (2, 8, 6, 9, T)])     # and the rock round it


def _islands(dry=False):                                           # the lake within the big island lies far below the sea, which falls down into it
    L, S = -2.8, .8                                       # the houses beside it stand on stilts
    return Spec([(15, 46, L), (22, 44, L), (18, 48, L), (10, 14, 0), (24, 40, 0), (30, 41, 0), (12, 52, 0)],
                [(22, 38.67, 23, 45 if dry else 43, 0, L), (25, 42, 26, 44, 0, L), (27, 23, 28, 25, S, 0), (33, 23.33, 34, 25, S, 0), (41, 18, 42, 20, S, 0), (42, 28, 43, 30, S, 0)], falls=[] if dry else [(18, 37, 19, 42, 0, L), (9, 43, 10, 45, 0, L), (16, 51, 17, 53, L, 0)], flat=[(17, 43, 22, 45, L)] if dry else [], sea=0, rest=0, stone=(25, 23, 14, 40),
                cliffs=[(24, 24, 30, 25), (32, 24, 39, 25), (39, 19, 45, 20), (40, 29, 45, 30)] + ([(9, 44, 11, 49), (24, 45, 26, 49)] if dry else []), walls=[(24, 19.25, 30, 24, S), (33, 18.25, 38, 24, S), (32, 21, 39, 24, S), (39, 14.25, 45, 19, S), (40, 24.25, 45, 29, S)], shore=[(24, 18, 30, 19), (33, 17, 38, 18), (39, 13, 45, 14), (40, 23, 45, 24)])


MAPS = {39: _hall(), 6: _stage(), 17: _porch(), 26: _spring(), 32: _islands(), 35: _bridge(), 37: _throne(), 42: _ice(), -9: _meadow(), -32: _islands(True), 43: _dragon(), 28: _mountain(), 9: _caravans(), 10: _camp(), 30: _falls(), 31: _anchors(), 36: _tower(), 27: _cave(), 29: _fort()}


def height(number, x, y):
    """How high the ground lies where the stairs to another room are."""
    return MAPS[number].rooms.get((x, y), 0.0) if number in MAPS else 0.0


def _flood(free, starts):
    """All squares one gets to from there."""
    seen, todo = np.zeros_like(free), [q for q in starts if free[q]]
    for q in todo:
        seen[q] = True
    while todo:
        y, x = todo.pop()
        for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= q[0] < free.shape[0] and 0 <= q[1] < free.shape[1] and free[q] and not seen[q]:
                seen[q] = True
                todo.append(q)
    return seen


class Levels:
    def __init__(self, number, pad, ground, picture, site=None):
        """ground: what the battles there say of each square, or None. picture: the map as drawn."""
        self.spec, self.pad, self.corner, self.leaks, self.sea = MAPS.get(site) or MAPS[number], pad, None, [], None
        self.fought = np.pad(ground if ground is not None else np.full((picture.shape[0] // 24, picture.shape[1] // 24), -1), pad, constant_values=-1)
        h, w = picture.shape[0] // 24, picture.shape[1] // 24
        self.drawing, self.chasm = picture if number == chasm.NUMBER else None, None
        self.sheet, self.ice = picture if number == icesteps.NUMBER else None, None
        self.dark = np.pad(np.isin(picture, (0, 14)).reshape(h, 24, w, 24).mean((1, 3)) > .93, pad, "edge")

    def dry(self, bank):
        """No standing water where it falls."""
        p = self.pad
        for x0, y0, x1, y1, *_ in self.spec.falls:
            bank[(y0 + p) * 4 : (y1 + p) * 4, (x0 + p) * 4 : (x1 + p) * 4] = 0

    def _find(self, place, town):
        """Which square lies how high: once, when the place is built."""
        p, s, shape = self.pad, self.spec, place.kind.shape
        self.H, self.W = shape
        inner = place.indoors & ~(place.raised | place.cover | place.hung | place.roofed)
        house = place.raised | place.cover | place.hung | place.roofed | place.indoors | place.lone
        walk = np.where(self.fought < 0, place.walk, self.fought >= 2) | np.pad((town.a & 0x0C00) != 0, p) | house & (place.kind == LOW)
        walk &= place.kind != WATERY
        alone = np.pad(place.standing & ((town.a & 0x8000) != 0), p)         # palms and rocks are cut out and stand by themselves: no way through
        walk &= ~alone
        stairs = np.zeros(shape, bool)
        cut = lambda q: np.s_[max(0, int(q[1] // 1) + p) : int(-(-q[3] // 1)) + p, max(0, q[0] + p) : q[2] + p]
        for q in (*s.stairs, *s.falls):
            stairs[cut(q)] = True
        for x, y in s.doors:
            stairs[y + p, x + p] = True
        level = np.full(shape, np.nan)
        for q in s.flat:
            level[cut(q)] = q[4]
        wet = np.zeros(shape, bool)
        wet[p:-p, p:-p] = place.kind[p:-p, p:-p] == WATERY
        if place.number in (31, 36):                      # and past the edge of the map
            wet |= (place.kind == WATERY) & place.own
        for free in (walk & ~stairs & np.pad(np.ones((self.H - 2 * p, self.W - 2 * p), bool), p), wet & ~stairs):
            for x, y, high in s.floors:
                here = _flood(free, [(y + p, x + p)])
                if (np.abs(level[here] - high) > .01).any() and np.isfinite(level[here]).any():
                    if ((np.abs(level[here] - high) > .01) & np.isfinite(level[here])).any():
                        self.leaks.append((x, y))
                level[here] = high
        if s.sea is not None:
            level[wet & np.isnan(level) & ~stairs] = s.sea
        # water nobody has given a height lies as high as the land beside it; so do houses
        for q in s.walls:
            level[cut(q)] = q[4]
        self.nothing = self.dark & ~walk & ~house & ~stairs if s.deep is not None else np.zeros(shape, bool)
        if s.deep is not None:
            level[self.nothing] = s.deep
        rows = place.rows
        for y, x in np.argwhere(place.raised):            # a wall's front stands on the ground before it
            k = int(rows[y, x])
            foot = level[min(y + k + 1, self.H - 1), x]
            if k and np.isfinite(foot):
                part = level[y : y + k + 1, x]
                part[np.isnan(part)] = foot
        stage = np.zeros(shape, bool)                     # a raised floor in a room says nothing of how high its house stands
        if s.rest is not None and not s.floors:
            for q in s.flat:
                stage[cut(q)] = True
        for need in (house, wet, place.kind == LOW, alone):
            for _ in range(40):
                q = np.pad(np.where(stage, np.nan, level) if need is house else level, 1, constant_values=np.nan)
                around = np.stack([q[2:, 1:-1], q[:-2, 1:-1], q[1:-1, 2:], q[1:-1, :-2]])
                best = np.where(np.isfinite(around), around, -99).max(0)
                new = need & np.isnan(level) & (best > -99)
                if not new.any():
                    break
                level[new] = best[new]
        self.cliff = (place.stub | (place.kind == ROCK)) & ~(house & ~inner) & ~stairs
        for k in (1, 2):                                  # the front of a house whose roof is open
            self.cliff &= ~np.roll(place.roofed, k, 0)
        for q in s.built:
            self.cliff[cut(q)] = False
            solid = ~(walk | stairs | wet | (place.kind == LOW) | (place.kind == TREE))[cut(q)] | inner[cut(q)]
            house[cut(q)] |= solid
            inner[cut(q)] &= ~solid
        for q in s.cliffs:
            self.cliff[cut(q)] |= ~(walk | stairs | wet | (place.kind == LOW) | (place.kind == TREE))[cut(q)]
        if s.bare:
            self.cliff |= ~walk & ~stairs & ~wet & (place.kind != LOW) & (place.kind != TREE) & np.isnan(level)
            for q in s.built:
                self.cliff[cut(q)] = False
        for q in s.mason:
            self.cliff[cut(q)] |= ~(walk | stairs | wet | (place.kind == LOW))[cut(q)]
        for x, y in s.gates:
            self.cliff[y + p, x + p] = True
        if s.rest is not None:
            level[np.isnan(level) & ~stairs & ~self.cliff] = s.rest
        chests = [(round(q.foot - 1) + p, q.x + p) for q in place.pieces if q.kind == "chest"]
        for q in chests:
            self.cliff[q] = False
        house &= ~self.cliff
        level[self.cliff] = np.nan
        # a house stands level, with its eaves and all: how high, for what lies up to a square beside it
        from townview import blobs
        self.house = np.full(shape, np.nan)
        for m in blobs(house & ~inner):
            h = level[m & np.isfinite(level) & ~stage]
            if not len(h):
                continue
            v, n = np.unique(np.round(h, 3), return_counts=True)
            level[m & ~walk & ~stage & (place.kind != LOW)] = v[n.argmax()]
            wide = np.zeros_like(m)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    wide |= np.roll(m, (a, b), (0, 1))
            self.house[wide & np.isnan(self.house) | m] = v[n.argmax()]
        for q in s.walls:
            level[cut(q)] = self.house[cut(q)] = q[4]
        for q in s.nooks:
            level[cut(q)] = self.house[cut(q)] = q[4]
        for q in s.shore:
            level[cut(q)] = self.house[cut(q)] = s.sea
        for y, x in chests:                               # a chest stands level, on the floor one opens it from
            near = next((level[q] for q in ((y + 1, x), (y, x - 1), (y, x + 1), (y - 1, x)) if walk[q] and np.isfinite(level[q])), np.nan)
            if np.isfinite(near) and not self.cliff[y, x]:
                level[y, x] = near
        own = (walk | (place.kind == LOW)) & np.isfinite(level) & ~place.raised & ~place.cover & ~place.hung
        self.house[own] = level[own]
        for q in chests:
            self.house[q] = level[q]
        self.fall = np.zeros(shape, bool)
        for q in s.falls:
            self.fall[cut(q)] = True
        # the net
        known = np.isfinite(level)
        z, n = np.zeros((self.H + 1, self.W + 1)), np.zeros((self.H + 1, self.W + 1))
        for a in (0, 1):
            for b in (0, 1):
                z[a : a + self.H, b : b + self.W] += np.where(known, level, 0)
                n[a : a + self.H, b : b + self.W] += known
        fixed = n > 0
        z = np.where(fixed, z / np.maximum(n, 1), 0)
        ramps, self.steps = [], np.zeros(shape, bool)
        self.run = np.tile(np.array([0.0, 1.0]), (*shape, 1))
        for x, y in s.doors:                              # as high as a door, on the floor before it
            low = level[y + p + 1, x + p]
            ramps.append((x, y, x + 1, y + 1, low + 1.9, low))
        for x0, y0, x1, y1, top, low, *across in (*s.stairs, *s.falls, *ramps):
            Y, X = np.mgrid[y0 // 1 : -(-y1 // 1) + 1, x0 : x1 + 1]
            part = np.s_[int(y0 // 1) + p : int(-(-y1 // 1)) + p + 1, x0 + p : x1 + p + 1]
            z[part], fixed[part] = top + (low - top) * np.clip((X - x0) / (x1 - x0) if across else (Y - y0) / (y1 - y0), 0, 1), True
            if (x0, y0, x1, y1, top, low, *across) in s.stairs and abs(top - low) < 1.2 * (x1 - x0 if across else y1 - y0):
                self.steps[cut((x0, y0, x1, y1))] = True
                for y in range(int(y0 // 1), int(-(-y1 // 1))):   # where in its square a flight begins and ends
                    self.run[y + p, x0 + p : x1 + p] = max(0, y0 - y), min(1, y1 - y)
        for y in range(self.H + 1):
            c = np.nonzero(fixed[y])[0]
            if len(c):
                z[y] = np.where(fixed[y], z[y], np.interp(np.arange(self.W + 1), c, z[y][c]))
        soft = np.pad(np.where(self.cliff, .12, 1.0), 1, "edge")       # rock takes most of the drop
        we = (soft[:-1, 1:] + soft[1:, 1:]) / 2           # the edge from a corner to the one on its right: the squares above and below it
        ns = (soft[1:, :-1] + soft[1:, 1:]) / 2
        we, ns = we[:, : self.W + 1].copy(), ns[: self.H + 1, :].copy()
        we[:, -1] = 0
        ns[-1, :] = 0
        E, S = we, ns
        Wt, N = np.pad(E, ((0, 0), (1, 0)))[:, :-1], np.pad(S, ((1, 0), (0, 0)))[:-1]
        total = E + S + Wt + N
        Y, X = np.mgrid[0 : self.H + 1, 0 : self.W + 1]
        for _ in range(500):
            for odd in (0, 1):
                m = ~fixed & ((X + Y) % 2 == odd)
                q = np.pad(z, 1)
                want = (E * q[1:-1, 2:] + Wt * q[1:-1, :-2] + S * q[2:, 1:-1] + N * q[:-2, 1:-1]) / total
                z[m] += 1.8 * (want - z)[m]
        rough = 0.22 * np.sin(X * 2.3 + Y * 1.7) + 0.16 * np.sin(X * 5.1 - Y * 3.1)
        inner = np.pad(~self.cliff, 1, constant_values=True)
        bare = ~(inner[:-1, :-1] | inner[1:, :-1] | inner[:-1, 1:] | inner[1:, 1:])
        z = np.where(~fixed & bare, z + rough, z)
        c = np.stack([z[a : a + self.H, b : b + self.W] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], -1)
        for x0, y0, x1, y1, top, low, *across in (*s.stairs, *s.falls, *ramps):       # they keep their own edges, whatever lies beside them
            for y in range(int(y0 // 1), int(-(-y1 // 1))):
                for x in range(x0, x1):
                    f = lambda a, b: top + (low - top) * min(1, max(0, (x + a - x0) / (x1 - x0) if across else (y + b - y0) / (y1 - y0)))
                    c[y + p, x + p] = f(0, 0), f(0, 1), f(1, 1), f(1, 0)
        c[known & ~stairs] = level[known & ~stairs][:, None]
        for q in s.light:
            place.sx[cut(q)], place.sy[cut(q)] = q[4] if len(q) > 4 else s.pave
        self.face_ = self.cliff.copy()                    # what is drawn as a wall
        self.block, self.edge, self.cover = np.zeros(shape, bool), np.zeros(shape, bool), np.zeros((*shape, 2))
        for q in s.mason:
            m = np.zeros(shape, bool)
            m[cut(q)] = True
            m &= self.cliff
            over = q[5] if len(q) > 5 else None
            c[m] = q[4] + (over or 0)
            self.block |= m
            self.edge[m] = over is not None
            self.cover[m] = q[6] if len(q) > 6 else s.pave or (0, 0)
        self.corner, self.known = c.astype(np.float32), known
        if self.sheet is not None:
            self.blocks = town.a
            self.ice = icesteps.Steps(self, place, walk, level, stairs, house)
            self.cliff = self.cliff | self.ice.squares
        gy, gx = np.gradient(z)
        n = np.dstack([-gx, np.ones_like(gx), -gy])
        self.smooth = n / np.linalg.norm(n, axis=2, keepdims=True)

    def _at(self, i, j, x, z):
        a, b = x - i, z - j
        c = self.corner[np.clip(j + self.pad, 0, self.H - 1), np.clip(i + self.pad, 0, self.W - 1)]
        return (c[..., 0] * (1 - a) + c[..., 3] * a) * (1 - b) + (c[..., 1] * (1 - a) + c[..., 2] * a) * b

    def under(self, x, z):
        return self._at(np.floor(x).astype(int), np.floor(z).astype(int), x, z) if self.corner is not None else np.zeros_like(x)
    soil = under

    def stand(self, x, y):
        if (x, y + 1) in self.spec.doors:                 # one has gone in there
            y += 1
        if (x, y) in self.spec.doors:
            y += .49
        high = float(self.under(np.float64(x + .5), np.float64(y + .5)))
        over = self.nothing[min(max(int(y) + self.pad, 0), self.H - 1), min(max(int(x) + self.pad, 0), self.W - 1)]
        return 0.0 if over and high <= -3 else high       # who flies over nothing keeps to the height of the platforms

    def clear(self, place, town):
        sea = (place.kind == WATERY).tobytes()            # a lake may run dry
        if self.corner is None or sea != self.sea:
            self.sea = sea
            self._find(place, town)
            self.bare = self.cliff
            place.hole = getattr(place, "hole", np.zeros_like(self.cliff)) | self.cliff | self.fall | self.steps | (self.drawing is not None)
            if self.ice:                                  # below the ice there is nothing at all
                place.hole = place.hole | self.ice.air
        for m in (place.stub, place.raised, place.hung, place.cover, place.lone):
            m &= ~self.cliff
        place.rows[self.cliff] = 0
        place.kind[self.cliff | self.fall] = GROUND
        place.built[self.cliff] = False

    def paint(self, *pictures):
        pass

    def lift(self, parts, uv):
        out, p = [], self.pad
        for v in parts:
            v = np.array(v, np.float32).reshape(-1, 3, 8)
            if self.spec.mason and len(v):                # no ground under what is built of stone
                x, z = (np.clip(np.floor(v[:, :, a].mean(1)).astype(int) + p, 0, n - 1) for a, n in ((0, self.W), (2, self.H)))
                v = v[~(self.block[z, x] & (v[:, :, 1].max(1) < .05))]
            q = v.astype(float)
            mid = q[:, :, [0, 2]].mean(1, keepdims=True)
            size = np.linalg.norm(q[:, :, 3:6], axis=2, keepdims=True)
            at = q[:, :, [0, 2]] + 2e-3 * (mid - q[:, :, [0, 2]]) - 2e-3 * q[:, :, [3, 5]] / np.maximum(size, .01)
            i = np.floor(at).astype(int)
            if self.spec.mason:                           # the bank of the water stays below a wall that rises beside it
                low = (q[:, :, 1].max(1) < .05) & (np.ptp(q[:, :, 0], 1) < .3) & (np.ptp(q[:, :, 2], 1) < .3)
                i[low] = np.floor(mid[low]).astype(int)
            up = self._at(i[..., 0], i[..., 1], q[:, :, 0], q[:, :, 2])
            j = np.clip(i + p, 0, (self.W - 1, self.H - 1))
            stands = self.house[j[..., 1], j[..., 0]]
            stands = np.where(np.isfinite(stands).all(1) & (q[:, :, 1].max(1) > .05), stands.max(1), np.nan)[:, None]
            up = np.where(np.isfinite(stands), stands, up)
            bed = (np.abs(up) > .05) & (q[:, :, 1] < -.1) & (size[..., 0] > .7) & (q[:, :, 4] > .3)
            dry = ~bed & (up + q[:, :, 1] < -.05) & (size[..., 0] > .7) & (up < -.05)
            v[:, :, 3:6] *= np.where(bed, 1.5 + np.clip((-.1 - q[:, :, 1]) / .4, 0, 1), np.where(dry, 1.5, 1))[..., None]     # told to the shader: this lies under water, or not
            v[:, :, 1] += up
            if len(self.spec.stone or ()) == 4 and len(v):    # a bank that falls steeply to deep water is rock, not grass pulled long
                steep = (np.ptp(q[:, :, 1], 1) < .8) & (np.ptp(q[:, :, 0], 1) < .3) & (np.ptp(q[:, :, 2], 1) < .3) & (np.ptp(v[:, :, 1], 1) > 1) & (v[:, :, 1].min(1) < -1)
                out.append(self._rock(v[steep], uv))
                v = v[~steep]
            out.append(v.reshape(-1, 8))
        return out

    def _rock(self, tris, uv):
        """The same triangles with the picture of rock, cut where it begins anew: once in every unit of height."""
        out, (s, t) = [], self.spec.stone[-2:]
        for tri in tris.astype(float):
            way = 0 if abs(tri[:, 5].sum()) > abs(tri[:, 3].sum()) else 2
            left = np.floor(tri[:, way].mean())
            for k in range(int(np.floor(tri[:, 1].min())), int(np.ceil(tri[:, 1].max()))):
                part = list(tri)
                for sign, edge in ((1, k), (-1, -k - 1)):
                    new = []
                    for a, b in zip(part, part[1:] + part[:1]):
                        da, db = sign * a[1] - edge, sign * b[1] - edge
                        if da >= 0:
                            new.append(a)
                        if da * db < 0:
                            new.append(a + (b - a) * da / (da - db))
                    part = new
                if len(part) < 3:
                    continue
                part = [c.copy() for c in part]
                for c in part:
                    c[6:8] = uv(np.float32(s + .02 + .96 * np.clip(c[way] - left, 0, 1)), np.float32(t + .02 + .96 * np.clip(k + 1 - c[1], 0, 1)))
                for n in range(1, len(part) - 1):
                    out += [part[0], part[n], part[n + 1]]
        return np.array(out, np.float32).reshape(-1, 8)

    def float(self, v):
        """The surface of the water."""
        if self.corner is None or not len(v) or self.drawing is not None:
            return v
        q = v.reshape(-1, 3, 8).astype(float)
        i = np.floor(q[:, :, [0, 2]].mean(1, keepdims=True)).astype(int)
        c = self.corner[np.clip(i[..., 1] + self.pad, 0, self.H - 1), np.clip(i[..., 0] + self.pad, 0, self.W - 1)]
        low, sea = c.min(-1), self.spec.sea               # it lies level, also where the bank rises in it
        q[:, :, 1] += low if sea is None else np.where(c.max(-1) > sea - .05, sea, low)
        return q.reshape(-1, 8).astype(np.float32)

    def build(self, place):
        p, C = self.pad, self.corner
        if self.drawing is not None:
            if self.chasm is None:
                self.chasm = chasm.build(place, self, self.drawing)
            return [self.chasm] + self._treads(place)
        P, T, N = [], [], []
        e = .02
        quad = lambda q, a, b: (q[0] * (1 - a) + q[3] * a) * (1 - b) + (q[1] * (1 - a) + q[2] * a) * b
        for y, x in np.argwhere((self.cliff & ~self.block & (self.ice is None) | self.fall) & place.own):
            X, Y, c, u, v = x - p, y - p, C[y, x], float(place.sx[y, x]), float(place.sy[y, x])
            water = self.fall[y, x]
            s = np.array([self.smooth[y, x], self.smooth[y + 1, x], self.smooth[y + 1, x + 1], self.smooth[y, x + 1]]) * (.3 if water else 1.5 if c.min() < -.05 else 1)
            n = 1 if water else 2
            for j in range(n):
                for i in range(n):
                    at = [((i + a) / n, (j + b) / n) for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))]
                    P.append([(X + a, quad(c, a, b), Y + b) for a, b in at])
                    T.append([(u + e + a * (1 - 2 * e), v + e + b * (1 - 2 * e)) for a, b in at])
                    N.append([quad(s, a, b) for a, b in at])
        out = []
        if P:
            P, T, N = (np.array(a, np.float32) for a in (P, T, N))
            k = [0, 1, 2, 0, 2, 3]
            out.append(np.concatenate([P[:, k], N[:, k], place.uv(T[..., 0], T[..., 1])[:, k]], -1).reshape(-1, 8).astype(np.float32))
        return out + self._tops(place) + (self.ice.build(place) if self.ice else self._sides(place)) + self._treads(place)

    def _tops(self, place):
        """The level tops of what is built of stone."""
        k, p = Faces(place), self.pad
        for y, x in np.argwhere(self.block & place.own):
            X, Y, h = x - p, y - p, self.corner[y, x, 0]
            u, v = (float(place.sx[y, x]), float(place.sy[y, x])) if self.edge[y, x] else self.cover[y, x]
            k.face([(X, h, Y), (X, h, Y + 1), (X + 1, h, Y + 1), (X + 1, h, Y)], [(u + .02, v + .02), (u + .02, v + .98), (u + .98, v + .98), (u + .98, v + .02)], (0, 1, 0), 1)
        return k.done()

    def _drawn(self, y, x):
        """The rows of the drawing that show the wall below the front edge of this square."""
        if not self.face_[y, x] or self.edge[y, x]:
            y += 1
        if y >= self.H or not self.face_[y, x] or self.edge[y, x]:
            return []
        a = b = y
        while a > 0 and self.face_[a - 1, x] and not self.edge[a - 1, x] and self.corner[a - 1, x, 0] <= self.corner[y, x, 0] + .01 and self.block[a - 1, x]:
            a -= 1
        while b < self.H - 1 and self.face_[b + 1, x] and not self.edge[b + 1, x]:
            b += 1
        return list(range(a, b + 1))

    def _treads(self, place):
        """Stairs one walks up, step by step."""
        k, C, p = Faces(place), self.corner, self.pad
        for y, x in np.argwhere(self.steps & place.own):
            X, Y, c, u, v = x - p, y - p, C[y, x], float(place.sx[y, x]) + place.w, float(place.sy[y, x])
            side = abs(c[3] - c[0]) > abs(c[1] - c[0])
            first, last = (c[0], c[3]) if side else (c[0], c[1])
            b0, b1 = self.run[y, x]
            n = max(1, round((b1 - b0) * 3))              # three steps are drawn on a square
            e = lambda a: .02 + .96 * a
            dim = 1.5 if c.min() < -.05 else 1
            side_ = (icesteps.PLAIN[0] + .5, icesteps.PLAIN[1] + .4) if self.ice else None
            for a, b, h in ((0, b0, first), (b1, 1, last)):       # level ground before and after them
                if b > a:
                    k.face([(X, h, Y + a), (X, h, Y + b), (X + 1, h, Y + b), (X + 1, h, Y + a)], [(u + .02, v + e(a)), (u + .02, v + e(b)), (u + .98, v + e(b)), (u + .98, v + e(a))], (0, 1, 0), dim)
            for i in range(n):
                n0, n1 = first + (last - first) * i / n, first + (last - first) * (i + 1) / n
                a, b = b0 + (b1 - b0) * i / n, b0 + (b1 - b0) * (i + 1) / n
                h = n0 if last < first else n1
                m = a + (b - a) * .62                     # the light edge of a step, and the dark below it
                if side:
                    k.face([(X + a, h, Y), (X + a, h, Y + 1), (X + b, h, Y + 1), (X + b, h, Y)], [(u + e(a), v + .02), (u + e(a), v + .98), (u + e(m), v + .98), (u + e(m), v + .02)], (0, 1, 0), dim)
                    w, low, way = (b, n1, (1, 0, 0)) if last < first else (a, n0, (-1, 0, 0))
                    k.face([(X + w, h, Y), (X + w, low, Y), (X + w, low, Y + 1), (X + w, h, Y + 1)], [(u + e(m), v + .02), (u + e(b), v + .02), (u + e(b), v + .98), (u + e(m), v + .98)], way, dim)
                    for z, d in ((Y, -1), (Y + 1, 1)):
                        k.face([(X + a, h, z), (X + a, n0, z), (X + b, n1, z), (X + b, h, z)], side_ or (u + e(m), v + .5), (0, 0, d), dim)
                else:
                    k.face([(X, h, Y + a), (X, h, Y + b), (X + 1, h, Y + b), (X + 1, h, Y + a)], [(u + .02, v + e(a)), (u + .02, v + e(m)), (u + .98, v + e(m)), (u + .98, v + e(a))], (0, 1, 0), dim)
                    w, low, way = (b, n1, (0, 0, 1)) if last < first else (a, n0, (0, 0, -1))
                    k.face([(X, h, Y + w), (X, low, Y + w), (X + 1, low, Y + w), (X + 1, h, Y + w)], [(u + .02, v + e(m)), (u + .02, v + e(b)), (u + .98, v + e(b)), (u + .98, v + e(m))], way, dim)
                    for z, d in ((X, -1), (X + 1, 1)):
                        k.face([(z, h, Y + a), (z, n0, Y + a), (z, n1, Y + b), (z, h, Y + b)], side_ or (u + .5, v + e(m)), (d, 0, 0), dim)
        return k.done()

    def _sides(self, place):
        """Where the square beside it lies lower, its side shows."""
        k, C, p = Faces(place), self.corner, self.pad
        for d, (g, h), across in (((0, 1), (1, 2), (0, 3)), ((0, -1), (3, 0), (2, 1)), ((1, 0), (2, 3), (1, 0)), ((-1, 0), (0, 1), (3, 2))):
            other = np.roll(C, (-d[1], -d[0]), (0, 1))[..., list(across)]
            mine = C[..., [g, h]]
            m = ((mine - other).max(-1) > .03) & place.own
            m[[0, -1]] = m[:, [0, -1]] = False
            for y, x in np.argwhere(m):
                X, Y, hi = x - p, y - p, mine[y, x]
                lo = np.minimum(other[y, x], hi)
                f = [(X, Y), (X, Y + 1), (X + 1, Y + 1), (X + 1, Y)]
                (ax, az), (bx, bz) = f[g], f[h]
                g_ = self.spec.crag
                if g_ and g_[0] <= X < g_[2] and g_[1] <= Y < g_[3] and self.known[y, x] and (hi - lo).max() > .6:
                    n = 4
                    out = lambda q: (0, .16, .24, .36, .5)[q]
                    for q in range(n):                    # it leans out, and its ends go round the corners
                        o0, o1 = out(q), out(q + 1)
                        t, s = (g_[4] + (Y if d[0] else X) % 4, g_[5] + q // 2), .5 * (q % 2)
                        w = np.sign([bx - ax, bz - az])
                        at = lambda px, pz, e, o: (px + d[0] * o + w[0] * e * o, pz + d[1] * o + w[1] * e * o)
                        a0, a1 = hi + (lo - .4 - hi) * q / n, hi + (lo - .4 - hi) * (q + 1) / n
                        P0, P1, P2, P3 = at(ax, az, -1, o0), at(ax, az, -1, o1), at(bx, bz, 1, o1), at(bx, bz, 1, o0)
                        k.face([(P0[0], a0[0], P0[1]), (P1[0], a1[0], P1[1]), (P2[0], a1[1], P2[1]), (P3[0], a0[1], P3[1])],
                               [(t[0] + .02, t[1] + s + .02), (t[0] + .02, t[1] + s + .48), (t[0] + .98, t[1] + s + .48), (t[0] + .98, t[1] + s + .02)], (d[0], .3, d[1]))
                    continue
                if self.spec.mason and (self.block[y, x] or self.known[y, x]) and not self.steps[y, x]:
                    drop, rows = float((hi - lo).max()), self._drawn(y, x) if d == (0, 1) else []
                    r = max(1, round(drop))
                    if len(rows) > 1.7 * r:               # more rows than fit: the first ones, and the last ones above the foot
                        rows = rows[: r - r // 2] + rows[len(rows) - r // 2 :]
                    n = len(rows) or r
                    for q in range(n):
                        a0, a1 = hi + (lo - hi) * q / n, hi + (lo - hi) * (q + 1) / n
                        s, t = (float(place.sx[rows[q], x]), float(place.sy[rows[q], x])) if rows else self.spec.stone[-2:] if lo.min() < -.05 else self.spec.stone[:2]
                        k.face([(ax, a0[0], az), (ax, a1[0], az), (bx, a1[1], bz), (bx, a0[1], bz)], [(s + .02, t + .02), (s + .02, t + .98), (s + .98, t + .98), (s + .98, t + .02)],
                               (d[0], 0, d[1]), 1.5 if lo.min() < -.05 else 1)
                    continue
                sx, sy = ((self.spec.stone or ())[-2:] if lo.min() < -.05 else (self.spec.stone or ())[:2]) or (int(place.sx[y, x]), int(place.sy[y, x]))
                r = max(1, round(float((hi - lo).max())))
                for q in range(r):
                    a0, a1 = hi + (lo - hi) * q / r, hi + (lo - hi) * (q + 1) / r
                    k.face([(ax, a0[0], az), (ax, a1[0], az), (bx, a1[1], bz), (bx, a0[1], bz)],
                           [(sx + .02, sy + .02), (sx + .02, sy + .98), (sx + .98, sy + .98), (sx + .98, sy + .02)], (d[0], 0, d[1]), 1.5 if lo.min() < -.05 else 1)
        return k.done()
