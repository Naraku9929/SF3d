"""Bustoke (map 7), the village on the side of a mountain. The game draws it as a wall of rock with ledges, ladders and houses, seen
from the front. Here every ledge has its height, the rock between two ledges is a steep slope, and the ladders lie on it.

The ledges are read from the map; how high each lies is made up, about one square up for every row of rock drawn below it. Everything
else, houses and people included, is built as if the ground were flat and then lifted by as much as the ground below it."""
import numpy as np

import quarry
from abbey import Faces

NUMBER = 7
LOW, MAIN, UPPER, TOP = 5.5, 8.5, 13.5, 16.5              # the ledges from the signpost up to the house of the king
SIDE, SMALL, PATCH = 10.7, 10.8, 12.5                     # the house on the right, the ledge with the grating, a bit of sand in the cliff
PORCH = 0.6                                               # that much lower than the houses on top is the yard before them
YARD = TOP - PORCH
CREST, SUMMIT, PEAK = 21.5, 25.0, (25, -9, 31.0)
HOUSE, ROOM = 2, [(67, 32, 68, 38), (68, 30, 73, 38), (73, 36, 75, 38)]   # the house on the summit is drawn beside the map: its room, its ledge
ABOVE = SUMMIT - TOP - 1.9                               # so much higher than the cave below it than one floor
MORE = 14                                                # the mountain goes on so many squares beyond what the map's own picture is padded with
# squares that lie level: left, top, right, bottom, height
LEDGES = [(10, 6, 18, 13, TOP), (9, 7, 10, 13, TOP), (8, 8, 9, 13, TOP), (7, 9, 8, 13, TOP), (6, 10, 7, 13, TOP), (5, 11, 6, 11, TOP), (17, 7, 21, 9, TOP), (10, 16, 21, 17, YARD), (11, 20, 27, 21, UPPER), (11, 21, 21, 22, UPPER), (22, 19, 28, 21, UPPER),
          (11, 27, 29, 28, MAIN), (20, 28, 28, 29, MAIN), (22, 26, 28, 27, MAIN), (30, 23, 35, 24, SIDE), (5, 22, 9, 24, SMALL), (3, 16, 6, 18, PATCH),
          (6, 30, 9, 33, LOW), (6, 32, 15, 33, LOW), (8, 33, 13, 34, LOW), (21, 32, 28, 33, LOW), (22, 33, 26, 34, LOW), (30, 31, 33, 32, LOW),
          (29, 11, 34, 13, TOP), (16, -12, 23, -4, SUMMIT), (23, -6, 24, -4, SUMMIT)]
BRINK = {(9, 6), (8, 7), (7, 8), (6, 9), (5, 10)}         # where the ground ends in the middle of a square, from its left front to its right back corner
# what climbs, corner by corner: columns, then the height at each row
CLIMBS = [((8, 9), {12: TOP, 23: SMALL}), ((13, 14), {17: YARD, 20: UPPER}), ((21, 22), {21: UPPER, 27: MAIN}), ((23, 24), {29: MAIN, 32: LOW}), ((30, 31), {25: SIDE, 31: LOW}),
          ((27, 28, 29), {13: TOP - .3, 19: UPPER}), ((28,), {24: SIDE - .2, 26: MAIN}), ((29,), {24: SIDE, 26: MAIN + .5}), ((35, 36), {23: SIDE, 26: MAIN + .6}),
          ((37, 38), {25: SIDE - .8, 28: MAIN}), ((33, 34), {9: TOP + 1.2, 11: TOP}), ((35, 36), {-14: 0.0, 5: TOP + 3.5, 8: TOP + 1.8}), ((34,), {8: TOP + 1.6, 9: TOP + 1.2})]
HOUSES = [((10, 8, 17, 16), TOP), ((17, 9, 21, 16), TOP), ((22, 11, 27, 19), UPPER), ((30, 17, 35, 23), SIDE)]
STAIRS = ((13, 16), (18, 16))
SIGN = (25, 33)
# the road out of the village climbs on to the stairs of the quarry: its squares past the edge of the map, the drawing for each, quarter turns
ROAD, BEND = 28, quarry.AT[0] + quarry.STAIRS             # its row; the column where it turns south
ONWARD = {(x, ROAD): (38 + x % 4, ROAD, 0) for x in range(42, BEND)} | {(BEND, ROAD): (37, ROAD, 2), (BEND, ROAD + 1): (39, ROAD, 1)}
CAVES = {(17, 6): TOP, (18, 19): UPPER, (13, 26): MAIN, (17, 26): MAIN, (25, 25): MAIN, (13, 31): LOW, (32, 30): LOW, (6, 21): SMALL}
MASONRY = (0x303, 0x304)
HOLLOW, LINTEL = 2.6, 2.0
RANGE = -8                                               # so far east do the mountains on the horizon reach
SNOW, GREY, BLUE, MOSS = (.6, 26.35), (.62, 26.39), (.5, 27.5), (1.6, 26.63)   # their colours, as they are drawn there
FOREST = (1, 34)                                          # a square of the forest below
ROCK = (36, 38)                                           # plain rock, two squares by two
EAST, SOUTH, NORTH = 82, 41, -24                          # where the mountain ends
TREAD, RISER = (0, 5), (5, 8)                              # rows of one step as it is drawn
STONE = (14.1, 14.08, 14.9, 14.5)


def _range(x, y):
    """How high the mountains in the west are: one peak after the other, in three rows that overlap."""
    high = 0
    for k in range(-6, 12):
        px, py, top = -17 + 2.2 * np.sin(k * 2.4), 8.5 * k + 2 * np.sin(k * 5.1), 10 + 2.5 * np.sin(k * 3.7)
        for a, b, c in ((px, py, top), (px + 2.5, py + 4.2, top * .62)):
            d = np.hypot((x - a) * 1.05, (y - b) * .8)
            high = max(high, c - 1.35 * d + .5 * np.sin(x * 2.3 + y * 1.7) + .35 * np.sin(y * 4.1 - x))
    return max(high, 0)


class Hills:
    def __init__(self, base, sky, wood, pad):
        """base: the block of every square. sky, wood: which squares of the padded map show the open sky and the forest below."""
        self.pad, (h, w) = pad + MORE, base.shape
        sky, wood, pad = np.pad(sky, MORE, "edge"), np.pad(wood, MORE, "edge"), self.pad
        sky[:, 42 + pad :] = wood[:, 42 + pad :] = False      # the rooms drawn over there are not part of the view
        self.H, self.W, self.w = h + 2 * pad, w + 2 * pad, w
        far = sky | wood
        for k in range(5):                                # the cliff goes down over that many squares
            p = np.pad(far, 1, "edge")
            far = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
            if k == 0:
                near_wood = far & wood
        far |= near_wood
        z, fixed = np.zeros((self.H + 1, self.W + 1)), np.zeros((self.H + 1, self.W + 1), bool)
        for a in (0, 1):
            for b in (0, 1):
                fixed[a : a + self.H, b : b + self.W] |= far
        Y, X = np.mgrid[0 : self.H + 1, 0 : self.W + 1] - pad
        fixed |= (X >= EAST) | (Y >= self.foot(X)) | (Y <= NORTH)

        def pin(x, y, high):
            z[y + pad, x + pad], fixed[y + pad, x + pad] = high, True

        for y in range(-self.pad, self.H + 1 - self.pad):  # the range on the horizon in the west
            for x in range(-self.pad, RANGE + 1):
                pin(x, y, _range(x, y) if x > -self.pad else 0)
        for x in range(11, 34):
            pin(x, 0, min(CREST, CREST - 1.6 * (13 - x)))
        for y in range(-3, 4):                            # the very top, beside the house
            for x in range(-2, 4):
                far_ = np.hypot(x, y)
                if far_ < 3.7:
                    pin(PEAK[0] + x, PEAK[1] + y, PEAK[2] - 1.75 * far_)
        for x0, y0, x1, y1, high in [(*r, high) for r, high in HOUSES] + LEDGES:
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if not far[y + pad, x + pad] or not sky[y + pad, x + pad]:
                        pin(x, y, high)
        for xs, rows in CLIMBS:
            for y in range(min(rows), max(rows) + 1):
                for x in xs:
                    pin(x, y, np.interp(y, list(rows), list(rows.values())))
        for x, y, high in quarry.edge():
            pin(x, y, high)
        for x in range(37, BEND + 2):
            for y in (ROAD, ROAD + 1):
                pin(x, y, np.interp(x, (38, BEND), (MAIN, quarry.TOP)))
        self.flat = {}
        for (x, y), high in CAVES.items():
            for u in (x, x + 1):
                pin(u, y - 1, high + HOLLOW)
            self.flat[x, y - 1], self.flat[x, y] = high + HOLLOW, high
        self.masonry = {(int(x), int(y)) for y, x in np.argwhere(np.isin(base, MASONRY))}
        for x, y in self.masonry:
            high = min(CAVES.items(), key=lambda c: abs(c[0][0] - x) + 9 * abs(c[0][1] - y))[1]
            self.flat[x, y] = high + 1.0
            for u in (x, x + 1):
                if not any((u - k, y) in CAVES for k in (0, 1)) or (u, y) not in self.flat:
                    pin(u, y, high + 1.0)
        for (x0, y0, x1, y1), high in HOUSES:
            self.flat.update({(x, y): high for y in range(y0, y1) for x in range(x0, x1)})
        # the rock in between hangs like a net between what is fixed
        free, odd = ~fixed, (X + Y) % 2 == 0
        free[[0, -1]] = free[:, [0, -1]] = False
        for y in range(1, self.H):                        # a first guess: straight lines from row to row
            c = np.nonzero(fixed[y])[0]
            z[y] = np.where(fixed[y], z[y], np.interp(np.arange(self.W + 1), c, z[y][c]) if len(c) else 0)
        one, two = np.nonzero(free & odd), np.nonzero(free & ~odd)
        for _ in range(260):
            for r, c in (one, two):
                z[r, c] += 1.75 * ((z[r - 1, c] + z[r + 1, c] + z[r, c - 1] + z[r, c + 1]) / 4 - z[r, c])
        rough = 0.30 * np.sin(X * 2.3 + Y * 1.7) + 0.22 * np.sin(X * 5.1 - Y * 3.1)
        self.z = np.maximum(np.where(free & (z > .6), z + rough, z), 0).astype(np.float32)
        c = np.stack([self.z[a : a + self.H, b : b + self.W] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], -1)
        for (x, y), high in self.flat.items():
            c[y + pad, x + pad] = high
        self.corner = c                                   # of every square: back left, front left, front right, back right
        self.mine = (c.max(-1) > .02) | (np.pad(np.ones((h, w), bool), pad) & (X[:-1, :-1] < 42) & ~sky & ~wood)
        x, y = X[:-1, :-1], Y[:-1, :-1]
        self.mine &= (y < self.foot(x)) & (x < EAST) & ~quarry.inside(x - quarry.AT[0], y - quarry.AT[1])
        self.woods = np.ones(self.mine.shape, bool)       # the forest past what the map is padded with
        self.woods[MORE:-MORE, MORE:-MORE] = False
        self.woods |= sky | (x < 0)
        self.woods |= x >= 42                             # and in place of the rooms drawn over there
        self.woods &= ~quarry.inside(x - quarry.AT[0], y - quarry.AT[1]) & (y >= NORTH) & ((x < 42) | (y >= SOUTH) | (x >= EAST)) & ~self.mine
        self.wild = sky | wood | (X[:-1, :-1] >= 42) | (Y[:-1, :-1] < 0) | (np.pad(base, pad, "edge") == 5)
        self.shut, self.ready = set(), None
        inner = np.s_[MORE:-MORE, MORE:-MORE]
        self.mine |= self.woods
        self.here, self.bare = self.mine[inner], (self.mine & self.wild)[inner]   # for the squares of the padded map alone

    @staticmethod
    def foot(x):
        """The row where the mountain ends: further south under the quarry."""
        return np.where(x < -5, 999, np.where(x < 38, SOUTH, np.where(x < quarry.AT[0] + quarry.WIDE, quarry.AT[1] + 21, quarry.AT[1] + 27)))

    def soil(self, x, z):
        """How high the ground lies at a spot, or at many."""
        i, j = np.floor(x).astype(int), np.floor(z).astype(int)
        a, b = x - i, z - j
        c = self.corner[np.clip(j + self.pad, 0, self.H - 1), np.clip(i + self.pad, 0, self.W - 1)]
        return (c[..., 0] * (1 - a) + c[..., 3] * a) * (1 - b) + (c[..., 1] * (1 - a) + c[..., 2] * a) * b

    def under(self, x, z):
        """The same for what is built there: a house stands level, with its eaves and all."""
        out = self.soil(x, z)
        for (x0, y0, x1, y1), high in reversed(HOUSES):
            m = (x > x0 - .75) & (x < x1 + .75) & (z > y0 - 1.0) & (z < y1 + .75)
            out = np.where(m, high, out)
        return out

    def stand(self, x, y):
        return TOP - PORCH / 2 if (x, y) in STAIRS else float(self.soil(np.float64(x + .5), np.float64(y + .5)))

    def clear(self, place, town):
        """All the rock is ground now, and only the houses still have walls."""
        p = self.pad - MORE
        house = np.zeros(self.here.shape, bool)
        for (x0, y0, x1, y1), _ in HOUSES:
            house[y0 + p : y1 + p, x0 + p : x1 + p] = True
        self.shut = {(x, y) for x, y in CAVES if place.leaf[y + p, x + p] or town.a[y, x] & 0x8000}
        trees = np.zeros_like(house)
        trees[p : SOUTH + p, 9 + p : 24 + p] = place.kind[p : SOUTH + p, 9 + p : 24 + p] == 2
        for m in (place.raised, place.cover, place.lone, place.stub, place.hung, place.leaf, place.roofed, place.indoors):
            m &= house
        place.rows[~house] = 0
        off = self.here & ~house & ~trees
        place.kind[off] = 0
        Y, X = np.mgrid[0 : house.shape[0], 0 : house.shape[1]] - p
        wood = ~self.here & ((X >= 40) | (Y >= SOUTH) & (X >= 0)) & ~quarry.inside(X - quarry.AT[0], Y - quarry.AT[1])
        place.kind[wood], place.built[wood] = 2, True     # beyond its foot: the forest
        place.built[self.here] = False

    @staticmethod
    def shade(x, z, high):
        """The colour of a bit of the far mountains: snow on top, then bare rock, and woods here and there."""
        high += .9 * np.sin(x * 5.3 + z * 2.9) + .7 * np.sin(z * 7.7 - x * 3.1)
        return SNOW if high > 7.6 else GREY if high > 6 else MOSS if np.sin(x * .7 + z * .45) > .25 else BLUE

    def more_trees(self):
        return [(x - self.pad + .5, y - self.pad + .97) for y, x in np.argwhere(self.woods)]

    def lift(self, parts, uv=None):
        out = []
        for v in parts:
            v = np.array(v, np.float32)
            v[:, 1] += self.under(v[:, 0].astype(float), v[:, 2].astype(float))
            out.append(v)
        return out

    def art(self, x, y):
        """The picture of a square of ground: left and top edge."""
        p = self.pad
        if (x, y) in ONWARD:
            return ONWARD[x, y][:2]
        if self.woods[y + p, x + p]:
            return FOREST
        if self.wild[y + p, x + p]:
            if x == 35 and y < 5:
                return 35, 5
            return ROCK[0] + x % 2, ROCK[1] + y % 2
        if x == 3 and y >= 26:                            # where the drawing has the forest showing past the cliff
            return ROCK[0] + x % 2, ROCK[1] + y % 2
        return x, y

    def build(self, place):
        k = Faces(place)
        self._caves(place, k)
        if self.ready is None:                            # the rest never changes
            self.ready = self._rock(place)
        return self.ready + k.done()

    def _rock(self, place):
        p, w = self.pad, self.w
        k, C = Faces(place), self.corner
        gy, gx = np.gradient(self.z)
        smooth = np.dstack([-gx, np.ones_like(gx), -gy])
        smooth /= np.linalg.norm(smooth, axis=2, keepdims=True)
        blocked = place.first_kind != 0
        P, T, N = [], [], []
        e = .02
        sand = (place.art_now == 10).reshape(place.h, 24, place.w, 24).mean((1, 3))
        sandy = {(int(x), int(y)) for y, x in np.argwhere(sand > .08)}
        for y, x in np.argwhere(self.mine):
            X, Y, c = x - p, y - p, C[y, x]
            u, v = self.art(X, Y)
            plain = (X, Y) in self.masonry or any((X, Y + d) in CAVES for d in (0, 1))
            if (X, Y) in CAVES:
                pass
            elif plain:
                u, v = ROCK[0] + X % 2, ROCK[1] + Y % 2
            stone = plain and (X, Y) not in CAVES or self.wild[y, x] or 0 <= Y < blocked.shape[0] and 0 <= X < blocked.shape[1] and blocked[Y, X] and (X, Y) not in self.flat and (X, Y) != SIGN
            stone &= not self.woods[y, x] and (X, Y) not in ONWARD
            turn = ONWARD.get((X, Y), (0, 0, 0))[2]
            u += 0 if stone else w
            level = (X, Y) in self.flat
            down, over = max(abs(c[1] - c[0]), abs(c[2] - c[3])), max(abs(c[3] - c[0]), abs(c[2] - c[1]))
            brink = (X, Y) in BRINK
            m, n = (max(1, round(min(down, 6) / 1.3)), max(1, round(min(over, 6) / 1.3))) if stone and not level and not brink else (1, 1)
            quad = lambda q, a, b: (q[0] * (1 - a) + q[3] * a) * (1 - b) + (q[1] * (1 - a) + q[2] * a) * b
            s = np.array([smooth[y, x], smooth[y + 1, x], smooth[y + 1, x + 1], smooth[y, x + 1]])
            for j in range(m):
                for i in range(n):
                    at = [((i + a) / n, (j + b) / m) for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))]
                    P.append([(X + a, quad(c, a, b), Y + b) for a, b in at])
                    if X <= RANGE and not self.woods[y, x]:
                        T.append([self.shade(X + (i + .5) / n, Y + (j + .5) / m, float(quad(c, (i + .5) / n, (j + .5) / m)))] * 4)
                    else:
                        if j and stone and (X, Y) in sandy:   # the edge of a ledge is drawn once, not over and over down the cliff
                            u, v = ROCK[0] + X % 2, ROCK[1] + (Y + j) % 2
                        T.append([(u + e + a * (1 - 2 * e), v + e + b * (1 - 2 * e)) for a, b in np.roll(((0, 0), (0, 1), (1, 1), (1, 0)), turn, 0)])
                    N.append([(0, 1, 0) if level else quad(s, a, b) for a, b in at])
                    if brink:                             # folded along that line
                        for q in (P, T, N):
                            q[-1] = q[-1][1:] + q[-1][:1]
            # where the square beside it lies lower, its side shows
            for d, (g, h), across in (((0, 1), (1, 2), (0, 3)), ((0, -1), (3, 0), (2, 1)), ((1, 0), (2, 3), (1, 0)), ((-1, 0), (0, 1), (3, 2))):
                j, i = y + d[1], x + d[0]
                if not (0 <= j < self.H and 0 <= i < self.W):
                    continue
                o = C[j, i][list(across)]
                hi = c[[g, h]]
                if (hi - o).max() < .03 or (X, Y + 1) in CAVES and d == (0, 1):
                    continue
                f = [(X, Y), (X, Y + 1), (X + 1, Y + 1), (X + 1, Y)]
                (ax, az), (bx, bz) = f[g], f[h]
                if (X, Y) in self.masonry:
                    t = (X + e, Y + e, X + 1 - e, Y + 1 - e)
                elif level and (X, Y) not in CAVES and not plain:
                    t = STONE
                else:
                    t = (ROCK[0] + X % 2 + e, ROCK[1] + e, ROCK[0] + X % 2 + 1 - e, ROCK[1] + 1 - e)
                lo = np.minimum(o, hi)
                r = max(1, round(float((hi - lo).max()) / 1.2)) if t is not STONE else 1
                for q in range(r):
                    a0, a1 = hi + (lo - hi) * q / r, hi + (lo - hi) * (q + 1) / r
                    k.face([(ax, a0[0], az), (ax, a1[0], az), (bx, a1[1], bz), (bx, a0[1], bz)], [(t[0], t[1]), (t[0], t[3]), (t[2], t[3]), (t[2], t[1])], (d[0], 0, d[1]))
        P, T, N = (np.array(a, np.float32) for a in (P, T, N))
        order = [0, 1, 2, 0, 2, 3]
        ground = np.concatenate([P[:, order], N[:, order], place.uv(T[..., 0], T[..., 1])[:, order]], -1).reshape(-1, 8)
        for at in STAIRS:
            self._steps(k, *at)
        self._sign(k)
        return [ground.astype(np.float32)] + k.done()

    def _caves(self, place, k):
        """A way into the rock: a stone lintel over a hollow, or the door that shuts it."""
        black = (2 * self.w + .5, 15.5)
        for (x, y), low in CAVES.items():
            top, z = low + HOLLOW, y + 1
            rock = (ROCK[0] + .02, ROCK[1] + .02, ROCK[0] + .98, ROCK[1] + .98)
            sq = lambda l, t, r, d: [(l, t), (l, d), (r, d), (r, t)]
            k.face([(x, top, y), (x, top, z), (x + 1, top, z), (x + 1, top, y)], sq(*rock), (0, 1, 0))
            for u, way in ((x, -1), (x + 1, 1)):          # its sides, where the rock beside it is lower
                k.face([(u, top, y), (u, low, y), (u, low, z), (u, top, z)], sq(*rock), (way, 0, 0))
            if (x, y) in self.shut:
                k.face([(x, low + LINTEL, z), (x, low, z), (x + 1, low, z), (x + 1, low + LINTEL, z)], sq(x + .02, y + .02, x + .98, y + .98), (0, 0, 1))
                k.face([(x, top, z), (x, low + LINTEL, z), (x + 1, low + LINTEL, z), (x + 1, top, z)], sq(x + .02, y - .98, x + .98, y - .45), (0, 0, 1))
                continue
            k.face([(x, top, z), (x, low + LINTEL, z), (x + 1, low + LINTEL, z), (x + 1, top, z)], sq(x + .02, y - .98, x + .98, y - .45), (0, 0, 1))
            k.face([(x, low + LINTEL, y), (x, low + LINTEL, z), (x + 1, low + LINTEL, z), (x + 1, low + LINTEL, y)], sq(*rock), (0, -1, 0))
            k.face([(x, low + LINTEL, y + .02), (x, low, y + .02), (x + 1, low, y + .02), (x + 1, low + LINTEL, y + .02)], black, (0, 0, 1))
            for u, way in ((x + .01, 1), (x + .99, -1)):
                k.face([(u, low + LINTEL, y), (u, low, y), (u, low, z), (u, low + LINTEL, z)], sq(*rock), (way, 0, 0))

    def _steps(self, k, x, z, n=3):
        """From the yard up to the door of a house."""
        u0 = STAIRS[0][0] - x
        for i in range(n):
            h, a = YARD + PORCH * (n - i) / (n + 1), z + i / n
            sq = lambda t, d: [(x + u0 + .04, t), (x + u0 + .04, d), (x + u0 + .96, d), (x + u0 + .96, t)]
            v = 15 + .25 * (i % 4)
            k.face([(x, h, a), (x, h, a + 1 / n), (x + 1, h, a + 1 / n), (x + 1, h, a)], sq(v + .03, v + .14), (0, 1, 0))
            k.face([(x, h, a + 1 / n), (x, h - PORCH / (n + 1), a + 1 / n), (x + 1, h - PORCH / (n + 1), a + 1 / n), (x + 1, h, a + 1 / n)], sq(v + .15, v + .23), (0, 0, 1))
            for u, way in ((x, -1), (x + 1, 1)):
                k.face([(u, h, a), (u, YARD, a), (u, YARD, a + 1 / n), (u, h, a + 1 / n)], [(STONE[0], STONE[1]), (STONE[0], STONE[3]), (STONE[0] + .2, STONE[3]), (STONE[0] + .2, STONE[1])], (way, 0, 0))

    def _sign(self, k):
        x, y = SIGN
        a = lambda l, t, r, d: [(x + l, y + t), (x + l, y + d), (x + r, y + d), (x + r, y + t)]
        wood = (x + .3, y + .4)
        k.box(x + .45, x + .55, LOW, LOW + .5, y + .45, y + .53, wood, wood, wood)
        k.box(x + .12, x + .88, LOW + .4, LOW + .95, y + .53, y + .6, wood, a(.04, .12, .66, .56), wood)

    def paint(self, *pictures, sq=24):
        """The sky beside a ledge is rock from here on, and the signpost is off the ground: right is the picture of that."""
        x, y = SIGN
        pictures[1][y * sq : y * sq + 19, x * sq : x * sq + 20] = 10
        p, rock = self.pad, pictures[0][ROCK[1] * sq : (ROCK[1] + 2) * sq, ROCK[0] * sq : (ROCK[0] + 2) * sq].copy()
        for y, x in np.argwhere((self.mine & ~self.wild)[p : p + SOUTH, p : p + 12]):
            for part in (q[y * sq : (y + 1) * sq, x * sq : (x + 1) * sq] for q in pictures):
                m = np.isin(part, (11, 12))
                part[m] = rock[(y % 2) * sq :, (x % 2) * sq :][:sq, :sq][m]


def alone(place, pad):
    """The house on the summit with its ledge: the rock round it belongs to the mountain."""
    keep = np.zeros_like(place.own)
    for x0, y0, x1, y1 in ROOM:
        keep[y0 + pad : y1 + pad, x0 + pad : x1 + pad] = True
    house = np.zeros_like(keep)
    house[pad : 37 + pad, 68 + pad : 73 + pad] = True
    place.own = place.own & keep
    for m in (place.raised, place.cover, place.lone, place.stub, place.hung, place.leaf):
        m &= house & keep
    place.kind[~keep] = 0


class Climb:
    """The long staircase inside the mountain, from the cave behind the king up to the house on the summit (room 1). The room is built
    level and then leans up along its stairs, walls and all."""
    ROOM, COLUMN, TOP_ROW, FOOT_ROW, PER_ROW = 1, 56, 29, 39, 3

    def __init__(self, place, pad):
        self.pad = pad
        place.hole = np.zeros((place.H, place.W), bool)
        place.hole[self.TOP_ROW + pad : self.FOOT_ROW + pad, self.COLUMN + pad] = True
        self.bare = np.zeros_like(place.hole)

    def under(self, x, z):
        return ABOVE * np.clip((self.FOOT_ROW - np.asarray(z, float)) / (self.FOOT_ROW - self.TOP_ROW), 0, 1)
    soil = under

    def stand(self, x, y):
        return float(self.under(x, y + .5))

    def clear(self, place, town):
        pass

    def paint(self, *pictures):
        pass

    def lift(self, parts, uv=None):
        out = []
        for v in parts:
            v = np.array(v, np.float32)
            v[:, 1] += self.under(v[:, 0], v[:, 2])
            out.append(v)
        return out

    def build(self, place):
        k, x, n = Faces(place), self.COLUMN, self.PER_ROW
        for i in range((self.FOOT_ROW - self.TOP_ROW) * n):
            z0 = self.TOP_ROW + i / n
            z1, h, low = z0 + 1 / n, float(self.under(x, z0)), float(self.under(x, z0 + 1 / n))
            v = self.TOP_ROW + (i % n) / n
            art = lambda t, d: [(x + .01, v + t / 24), (x + .01, v + d / 24), (x + .99, v + d / 24), (x + .99, v + t / 24)]
            k.face([(x, h, z0), (x, h, z1), (x + 1, h, z1), (x + 1, h, z0)], art(*TREAD), (0, 1, 0))
            k.face([(x, h, z1), (x, low, z1), (x + 1, low, z1), (x + 1, h, z1)], art(*RISER), (0, 0, 1))
        return k.done()
