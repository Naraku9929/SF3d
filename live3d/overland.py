"""The whole overworld as one land.

The game cuts it into seven maps (18-24) that never touch on the console. They are laid out here to match the
Rune map; 23 and 24 share the great wall and fit exactly. The squares in between are scenery invented for this view
(`overland.npz`, one kind of ground per square): nobody can walk there, and nothing about the game is read from it.
"""
from pathlib import Path
import numpy as np
from sf1state import draw_words

SQ = 24
AT = {18: (0, 0), 19: (7, -35), 21: (7, -69), 20: (43, -71), 22: (158, -62), 23: (162, -26), 24: (136, 4)}
TERRAIN = {18: (1, 0), 19: (2, 1), 21: (3, 0), 20: (4, 0), 22: (6, 0), 23: (7, 0), 24: (8, 0)}  # chapter, region
X0, Y0, STEP = -16, -90, 32            # the land is drawn in tiles of 32 x 32 squares
NX, NY = 7, 4
MOUNTAIN, PLAIN, FOREST, SEA, HILL, SAND = 1, 2, 5, 6, 7, 8
GRASS = 18, 9, 13                      # map, x, y of a plain meadow square
# buildings: map, left, top, squares across, pixel row where the front starts, height, depth
BOXES = [(18, 21, 5, 2, 25, 1.15, 1.0), (18, 8, 21, 2, 25, 1.15, 1.0), (18, 27, 24, 1, 15, 0.6, 0.6), (18, 30, 24, 1, 12, 0.5, 0.55),
         (20, 44, 1, 2, 25, 1.15, 1.0), (24, 30, 9, 2, 25, 1.15, 1.0), (24, 27, 8, 1, 15, 0.6, 0.6)]
# drawings cut out and stood up: map, left, top, squares across
CUTS = [(19, 3, 2, 1), (19, 4, 2, 1), (19, 3, 3, 1), (19, 27, 9, 1), (19, 27, 27, 1), (19, 28, 27, 1), (19, 27, 28, 1), (20, 2, 4, 1),
        (21, 19, 28, 1), (21, 20, 28, 1), (22, 1, 14, 1), (22, 2, 14, 1), (22, 1, 15, 1), (22, 29, 2, 1), (22, 30, 2, 1), (22, 13, 29, 2),
        (23, 2, 4, 1), (23, 3, 4, 1), (23, 24, 15, 2), (24, 32, 9, 1), (24, 32, 10, 1), (24, 33, 9, 1)]


class Overland:
    def __init__(self, atlas):
        self.H, self.W = NY * STEP, NX * STEP
        store = Path(__file__).with_name("overland.npz")
        self.fill = np.load(store)["ground"].astype(int) if store.exists() else self.invent(atlas)
        self.pics, self.kinds, self.pal = {}, {}, atlas.palette(18)[:16]
        for k in AT:
            t = atlas.terrain(*TERRAIN[k])
            h, w = t.shape
            a, b = atlas.layout(k)
            words = atlas.words(k)(a[:h, :w], b[:h, :w] * 0, 0)
            self.pics[k], self.kinds[k] = (draw_words(words, atlas.tiles(k)) & 15).astype(np.uint8), self.edge(t)
        self.art = {}
        k, x, y = GRASS
        self.art[PLAIN] = self.pics[k][y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
        for c, k in ((SEA, 18), (FOREST, 18), (MOUNTAIN, 19), (HILL, 21), (SAND, 19)):
            self.art[c] = self._plain(k, c)
        rng = np.random.RandomState(5)
        self.sway = [self._noise(rng) for _ in range(2)]
        self.kind = self.fill.copy()
        for k in AT:
            self._lay(k)

    def invent(self, atlas):
        """Without overland.npz: the ground along each map's edge runs on for a few squares, raggedly, and beyond that lies the sea."""
        F, own = np.full((self.H, self.W), -1), np.zeros((self.H, self.W), bool)
        for k, (x, y) in AT.items():
            t = self.edge(atlas.terrain(*TERRAIN[k]))
            t = np.where(np.isin(t, (0, 3, 4)), PLAIN, np.where(t == 9, MOUNTAIN, t))
            at = slice(y - Y0, y - Y0 + t.shape[0]), slice(x - X0, x - X0 + t.shape[1])
            F[at], own[at] = t, True
        rng = np.random.RandomState(2)
        for chance in (1, 1, 0.7, 0.5, 0.25):
            G = F.copy()
            for y, x in np.argwhere(F < 0):
                near = F[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                near = near[near >= 0]
                if len(near) and rng.rand() < chance:
                    G[y, x] = rng.choice(near)
            F = G
        return np.where(F < 0, SEA, F)

    @staticmethod
    def edge(t):
        """The outermost squares have no terrain of their own: take the kind of the square beside them."""
        return np.pad(t[1:-1, 1:-1], 1, "edge")

    def _plain(self, k, c):
        """The commonest picture on a map well inside ground of one kind; for mountains, the commonest sunlit one."""
        t, count = self.kinds[k] == c, {}
        deep = t.copy()
        for ax in (0, 1):
            for d in (1, -1):
                deep &= np.roll(t, d, ax)
        for y, x in np.argwhere(deep):
            q = self.pics[k][y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
            if c != MOUNTAIN or (q == 13).mean() > 0.5:
                n, _ = count.get(q.tobytes(), (0, q))
                count[q.tobytes()] = n + 1, q
        return max(count.values(), key=lambda v: v[0])[1]

    @staticmethod
    def _noise(rng, n=768):
        """Smooth noise that repeats after n pixels, in pixels."""
        out = np.zeros((n, n), np.float32)
        for cells, size in ((32, 11.0), (96, 5.0)):
            g = rng.uniform(-1, 1, (cells, cells))
            u = np.arange(n) * cells / n
            i, f = u.astype(int), u % 1
            f = f * f * (3 - 2 * f)
            j = (i + 1) % cells
            row = g[i] * (1 - f)[:, None] + g[j] * f[:, None]
            out += size * (row[:, i] * (1 - f) + row[:, j] * f)
        return out.astype(int)

    def _lay(self, k):
        x, y = AT[k][0] - X0, AT[k][1] - Y0
        t = self.kinds[k]
        self.kind[y : y + t.shape[0], x : x + t.shape[1]] = t

    def live(self, k, pic, t):
        """Lays the map the game has loaded over the one from the ROM; -> the tiles that changed."""
        t = self.edge(t)
        diff = (self.kinds[k] != t) | (self.pics[k] != pic).reshape(t.shape[0], SQ, t.shape[1], SQ).any((1, 3))
        if not diff.any():
            return set()
        self.pics[k], self.kinds[k] = pic.astype(np.uint8), t
        self._lay(k)
        out = set()
        for y, x in np.argwhere(diff) + (AT[k][1] - Y0, AT[k][0] - X0):
            for dy in (-6, 6):
                for dx in (-6, 6):
                    out.add((max(0, min(NX - 1, (x + dx) // STEP)), max(0, min(NY - 1, (y + dy) // STEP))))
        return out

    def window(self, x, y, w, h):
        """-> kinds (h, w) and picture (h*24, w*24) for squares counted from the land's corner; sea beyond it."""
        iy, ix = np.arange(y, y + h), np.arange(x, x + w)
        out = ((iy < 0) | (iy >= self.H))[:, None] | ((ix < 0) | (ix >= self.W))[None]
        t = np.where(out, SEA, self.kind[np.clip(iy, 0, self.H - 1)[:, None], np.clip(ix, 0, self.W - 1)[None]])
        # invented ground: pixels take the kind of a square a few pixels away, which makes ragged edges like the game's
        py, px = np.arange(y * SQ, (y + h) * SQ), np.arange(x * SQ, (x + w) * SQ)
        n = self.sway[0].shape[0]
        a, b = self.sway[0][py[:, None] % n, px[None] % n], self.sway[1][py[:, None] % n, px[None] % n]
        simple = np.where(np.isin(t, (0, 3, 4)), PLAIN, np.where(t == 9, MOUNTAIN, t))
        qy, qx = np.clip((py[:, None] + a) // SQ - y, 0, h - 1), np.clip((px[None] + b) // SQ - x, 0, w - 1)
        want = simple[qy, qx]
        img = np.zeros(want.shape, np.uint8)
        for c, art in self.art.items():
            m = want == c
            if m.any():
                full = art[py % art.shape[0]][:, px % art.shape[1]]
                img[m] = full[m]
        for k in AT:
            q = self.pics[k]
            ax, ay = (AT[k][0] - X0 - x) * SQ, (AT[k][1] - Y0 - y) * SQ
            u0, v0, u1, v1 = max(0, ax), max(0, ay), min(w * SQ, ax + q.shape[1]), min(h * SQ, ay + q.shape[0])
            if u0 < u1 and v0 < v1:
                img[v0:v1, u0:u1] = q[v0 - ay : v1 - ay, u0 - ax : u1 - ax]
        return t, img
