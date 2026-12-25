"""The land round the woodcutter's cabin.

The cabin's map is a small piece of coast, and the console shows nothing beyond its edge. Here it lies in the land the
overworld shows round its little red roof: the grey mountain and the brown hills to the west, the road that comes out
between them, forest, and sea on the other sides. One square of the overworld is SCALE squares here. It is scenery made
for this view: nobody can walk there, and nothing about the game is read from it.
"""
import numpy as np
from overland import FOREST, HILL, MOUNTAIN, PLAIN, SAND, SEA, Overland, AT, X0, Y0
from sf1state import draw_words
from townview import BED, GROUND, PAD, ROCK, SQ, TREE, WATER, WATERY, Place, depth_in, soften

SCALE = 9
HOME = {12: ((18, 30, 24), (11.0, 7.0))}                 # a small map: where the overworld has it (map, x, y), and its house
WEST, NORTH, EAST, SOUTH = 48, 42, 40, 42                 # squares of land beyond each edge
ROAD = [(4.5, 20), (3.5, 23), (-3, 25), (-10, 21), (-19, 15), (-29, 14), (-37, 21), (-40, 32), (-62, 37)]
FAR = 600                                                # how far the open sea goes on
CRAG = 9                                                 # low rocks along the shore
SLATE = 10


def smooth(n, m, cells, seed):
    """Smooth noise from -1 to 1 on n x m squares."""
    g = np.random.RandomState(seed).uniform(-1, 1, (n // cells + 3, m // cells + 3))
    y, x = np.arange(n) / cells, np.arange(m) / cells
    j, i, v, u = y.astype(int), x.astype(int), y % 1, x % 1
    v, u = (v * v * (3 - 2 * v))[:, None], (u * u * (3 - 2 * u))[None]
    at = lambda a, b: g[(j + a)[:, None], (i + b)[None]]
    return (at(0, 0) * (1 - u) + at(0, 1) * u) * (1 - v) + (at(1, 0) * (1 - u) + at(1, 1) * u) * v


class Outlands(Place):
    """Everything round a small map. Its square (0, 0) is the map's square `corner`."""

    def __init__(self, atlas, number, pal):
        t, tiles = atlas.town(number), atlas.tiles(number)
        words = atlas.words(number)
        self.number, self.joined, self.room = number, False, 0
        home = Place(t, words, tiles)
        home.set_state(t)
        hh, hw = home.h, home.w
        self.corner = -WEST, -NORTH
        self.h, self.w = NORTH + hh + SOUTH, WEST + hw + EAST
        self.H, self.W = self.h + 2 * PAD, self.w + 2 * PAD
        self.sx, self.sy = np.meshgrid(np.clip(np.arange(self.W) - PAD, 0, self.w - 1), np.clip(np.arange(self.H) - PAD, 0, self.h - 1))
        y, x = np.mgrid[0 : self.h, 0 : self.w] + np.array([-NORTH, -WEST])[:, None, None]    # in squares of the small map
        inner = (y >= 0) & (y < hh) & (x >= 0) & (x < hw)
        gap = np.maximum(np.maximum(-x, x - hw + 1), np.maximum(-y, y - hh + 1)).clip(0)       # how far from the small map
        # what lies there: the overworld's kinds of ground, its borders bent a little
        land = Overland(atlas)
        (k, a, b), (cx, cy) = HOME[number]
        a, b = a + AT[k][0] - X0, b + AT[k][1] - Y0
        n = 20
        kinds, art = land.window(a - n, b - n, 2 * n, 2 * n)
        slate = np.isin(art, (12, 13)).reshape(2 * n, SQ, 2 * n, SQ).mean((1, 3)) > 0.25
        kinds = np.where(kinds == MOUNTAIN, np.where(slate, SLATE, CRAG), np.where(np.isin(kinds, (0, 3, 4)), PLAIN, kinds))
        u = n + 0.5 + (x + 0.5 - cx) / SCALE + 0.55 * smooth(self.h, self.w, 8, 1)
        v = n + 0.5 + (y + 0.5 - cy) / SCALE + 0.55 * smooth(self.h, self.w, 8, 2)
        what = kinds[np.clip(v.astype(int), 0, 2 * n - 1), np.clip(u.astype(int), 0, 2 * n - 1)]
        what = np.where((what == PLAIN) & (x < 3) & (y < 9), HILL, what)
        what[(x >= 15) & (y < hh + 1) | (x >= 3) & (y < 0)] = SEA
        # the road out, with open ground on both sides of it
        way = np.full(what.shape, 99.0)
        for (x0, y0), (x1, y1) in zip(ROAD, ROAD[1:]):
            s = np.clip(((x + .5 - x0) * (x1 - x0) + (y + .5 - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1)
            way = np.minimum(way, np.hypot(x + .5 - x0 - s * (x1 - x0), y + .5 - y0 - s * (y1 - y0)))
        what[(way < 4.5) & (what != SEA)] = PLAIN
        # the first squares go on as the small map ends
        base = np.where(home.base_kind == WATERY, SEA, np.where(home.base_kind == ROCK, HILL, PLAIN))
        ring = gap <= 2
        edge = base[np.clip(y, 0, hh - 1), np.clip(x, 0, hw - 1)]
        what[ring] = edge[ring]
        road = (way < 1.5) & (what == PLAIN) & ~ring
        rng = np.random.RandomState(4)
        wood = smooth(self.h, self.w, 5, 3) + rng.uniform(-0.5, 0.5, what.shape)
        tree = ((what == FOREST) & (wood > -0.55) | (what == PLAIN) & (wood > 0.42)) & (way > 2.4) & (gap > 1)
        kind = np.full(what.shape, GROUND)
        kind[np.isin(what, (HILL, SLATE, CRAG))], kind[what == SEA], kind[tree] = ROCK, WATERY, TREE
        kind[inner] = home.base_kind.ravel()
        self.kind = np.pad(kind, PAD, "edge")
        self.base_kind, self.what = kind, np.pad(what, PAD, "edge")
        E = np.pad(inner, PAD)
        self.own, self.inside = ~E, np.ones_like(E)
        self.built, self.lift, self.steps = np.zeros_like(E), np.zeros(E.shape, np.float32), ()
        self.raised = self.cover = self.porch = self.arch = np.zeros_like(E)
        self.low, self.flights, self.high = np.zeros(E.shape, np.float32), [], home.high
        self.home, self.gap = home, gap
        self._picture(home, t, tiles, words, land, what, road, inner, pal)
        self.tree_index, self.tree_mask = home.tree_index, home.tree_mask
        self._mesh(None)
        self.trees = [(i + 0.5, j + 0.97) for j, i in np.argwhere(tree & ~inner)]
        self._sea()
        # the water of the small map, which moves, takes the banks from here
        j, i = NORTH * 4, WEST * 4
        self.shore = self.bank[j : j + home.H * 4, i : i + home.W * 4].copy()
        self.covered = np.zeros_like(E)                   # squares whose water is drawn with the small map
        self.covered[NORTH : NORTH + home.H, WEST : WEST + home.W] = True
        del self.home, self.wet

    def _picture(self, home, t, tiles, words, land, what, road, inner, pal):
        """The ground, with ragged borders like the game's own, and where the water is."""
        block = lambda k: draw_words(words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
        K = lambda m: np.repeat(np.repeat(m, SQ, 0), SQ, 1)
        hh, hw = home.h, home.w
        cls = K(np.where(road, SAND, np.where(what == FOREST, PLAIN, what)).astype(np.uint8))
        # its last row of pixels says where the paths go on
        drawn = home.drawing(t, tiles, pal)[:, home.w * SQ : 2 * home.w * SQ]
        sand = soften(drawn == 10, 3) > 0.45
        own = np.where(sand & (K(home.base_kind) == GROUND), SAND, cls[NORTH * SQ : (NORTH + hh) * SQ, WEST * SQ : (WEST + hw) * SQ])
        py, px = np.arange(self.h * SQ), np.arange(self.w * SQ)
        cy, cx = np.clip(py - NORTH * SQ, 2, hh * SQ - 3), np.clip(px - WEST * SQ, 2, hw * SQ - 3)
        far = np.maximum(np.maximum(NORTH * SQ - py, py - (NORTH + hh) * SQ + 1).clip(0)[:, None], np.maximum(WEST * SQ - px, px - (WEST + hw) * SQ + 1).clip(0)[None])
        near = far <= 2 * SQ
        cls = np.where(near, own[cy[:, None], cx[None]], cls)
        rng = np.random.RandomState(6)
        sway = [Overland._noise(rng) for _ in range(2)]
        m = sway[0].shape[0]
        bend = np.minimum(far / SQ, 1.0)
        qy = np.clip(py[:, None] + (1.1 * sway[0][py[:, None] % m, px[None] % m] * bend).astype(int), 0, len(py) - 1)
        qx = np.clip(px[None] + (1.1 * sway[1][py[:, None] % m, px[None] % m] * bend).astype(int), 0, len(px) - 1)
        cls = cls[qy, qx]
        even = lambda q: int(np.bincount(q.ravel()).argmax())
        grass, path = block(0x3C), block(0x3E)
        rock = np.block([[block(0x294), block(0x295)], [block(0x295), block(0x294)]])
        # the overworld's grey mountain in this map's colours, twice as large
        grey = np.repeat(np.repeat(land.art[MOUNTAIN], 2, 0), 2, 1)
        near_ = lambda c: int(((pal[:16, :3].astype(int) - np.asarray(c[:3], int)) ** 2).sum(1).argmin())
        grey = np.array([near_(c) for c in land.pal[:16]], np.uint8)[grey]
        img = np.full(cls.shape, even(grass), np.uint8)
        full = lambda a: a[py % a.shape[0]][:, px % a.shape[1]]
        for c, a in ((PLAIN, grass), (SAND, np.full((1, 1), even(path), np.uint8)), (HILL, rock), (CRAG, rock), (SLATE, grey)):
            q = cls == c
            img[q] = full(a.astype(np.uint8))[q]
        # brown specks where sand and grass meet
        s = cls == SAND
        rim = np.zeros_like(s)
        for d in (1, 2):
            for ax in (0, 1):
                rim |= (s != np.roll(s, d, ax)) & (rng.rand(*s.shape) < 0.55 / d)
        img[rim & np.isin(cls, (SAND, PLAIN))] = 13
        img[cls == SEA] = 3
        self.wet = np.pad(cls == SEA, PAD * SQ, "edge")
        a, b = (PAD + NORTH) * SQ, (PAD + WEST) * SQ
        self.wet[a : a + hh * SQ, b : b + hw * SQ] = home.wet[PAD * SQ : -PAD * SQ, PAD * SQ : -PAD * SQ]
        small = self.wet.reshape(self.H * 4, 6, self.W * 4, 6).mean((1, 3))
        self.bank = np.clip((soften(small, 1) - 0.35) / 0.5, 0, 1)
        # along the border the banks are the small map's own, so that the two meet without a gap
        j, i, e = (PAD + NORTH) * 4 - 1, (PAD + WEST) * 4 - 1, PAD * 4 - 1
        self.bank[j : j + hh * 4 + 2, i : i + hw * 4 + 2] = home.bank[e : e + hh * 4 + 2, e : e + hw * 4 + 2]
        self.img = img

    def uv(self, X, Y):
        """There are no fronts here, so the picture holds the ground alone."""
        return np.stack([(X - self.w) / self.w, Y / self.h], -1)

    def _nodes(self):
        """The hills start as high as the small map's own cliffs, which they carry on."""
        def deep(m, most):
            p, c = np.pad(m, 1, "edge"), np.ones((self.H + 1, self.W + 1), bool)
            for a in (0, 1):
                for b in (0, 1):
                    c &= p[a : a + self.H + 1, b : b + self.W + 1]
            return depth_in(c, most).astype(np.float32)
        Y, X = np.mgrid[0 : self.H + 1, 0 : self.W + 1]
        Y, X = Y + self.corner[1], X + self.corner[0]
        rough = 0.35 * np.sin(X * 2.3 + Y * 1.7) + 0.25 * np.sin(X * 5.1 - Y * 3.1)
        d, g = deep(self.kind == ROCK, 8), deep(self.what == SLATE, 12)
        crag = deep(self.what == CRAG, 2) > 0
        z = np.where(d > 0, np.where(crag & (g == 0), np.minimum(d, 2) * 0.7, d * 0.62) + rough + g * 0.85 + (g > 1) * 2 * rough, 0)
        home, (cx, cy) = self.home, self.corner
        x, y = X - PAD, Y - PAD
        off = np.hypot(np.maximum(-x, x - home.w).clip(0), np.maximum(-y, y - home.h).clip(0))
        same = home.rock[np.clip(y, 0, home.h) + PAD, np.clip(x, 0, home.w) + PAD]
        w = np.clip(1 - off / 7, 0, 1)
        z = np.where(d > 0, w * same + (1 - w) * z, 0)
        z = np.where(off == 0, same, z)
        return np.zeros_like(z, np.float32), z.clip(0).astype(np.float32)

    def _walls(self, foot):
        return []

    def _boxes(self, foot):
        return []

    def _sea(self):
        """The open sea beyond the land: its bed, and squares for its surface."""
        x0, z0, x1, z1 = -PAD, -PAD, self.w + PAD, self.h + PAD
        ring = [(x0 - FAR, z0 - FAR, x1 + FAR, z0), (x0 - FAR, z1, x1 + FAR, z1 + FAR), (x0 - FAR, z0, x0, z1), (x1, z0, x1 + FAR, z1)]
        j, i = next((j, i) for j, i in np.argwhere(self.base_kind == WATERY) if self.bank[(j + PAD) * 4 : (j + PAD) * 4 + 4, (i + PAD) * 4 : (i + PAD) * 4 + 4].min() > 0.99)
        flat = lambda y, u, v: np.array([(x, y, z, 0, 1, 0, u, v) for a, b, c, d in ring for x, z in ((a, b), (a, d), (c, d), (a, b), (c, d), (c, b))], np.float32)
        self.solid = np.concatenate([self.solid, flat(BED, *self.uv(self.w + i + 0.5, j + 0.5))])
        self.open_sea = flat(WATER, (i + PAD + 0.5) / self.W, (j + PAD + 0.5) / self.H)

    # what the camera needs
    def ground(self, x, z):
        j, i = int(np.floor(z)) + PAD, int(np.floor(x)) + PAD
        return float(self.rock[j : j + 2, i : i + 2].mean()) if 0 <= j < self.H and 0 <= i < self.W and self.kind[j, i] == ROCK and self.own[j, i] else 0.0

    def blocks(self, x, y, z):
        return False

    def stand(self, x, y):
        return 0.0

    def hidden(self, x, y):
        return False


def build(atlas, number):
    """-> the land, its picture, its tree"""
    pal = np.asarray(atlas.palette(number))
    p = Outlands(atlas, number, pal)
    picture = pal[p.img]
    del p.img
    return p, picture, p.tree_picture(pal)
