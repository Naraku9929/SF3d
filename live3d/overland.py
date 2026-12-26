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
MOUNTAIN, PLAIN, BUSHES, FOREST, SEA, HILL, SAND = 1, 2, 4, 5, 6, 7, 8
GRASS = 18, 9, 13                      # map, x, y of a plain meadow square
# invented ground put right by hand: the range west of the village on map 19 goes on until it meets the coast (left, top, right, bottom)
RANGES = [(3, -30, 7, -28), (4, -28, 7, -27), (10, -37, 39, -35)]    # the last one: the range between maps 21 and 19
# buildings: map, left, top, squares across, pixel row where the front starts, height, depth
BOXES = [(18, 21, 5, 2, 25, 1.15, 1.0), (18, 8, 21, 2, 25, 1.15, 1.0), (18, 27, 24, 1, 15, 0.6, 0.6), (18, 30, 24, 1, 12, 0.5, 0.55),
         (20, 44, 1, 2, 25, 1.15, 1.0), (24, 30, 9, 2, 25, 1.15, 1.0), (24, 27, 8, 1, 15, 0.6, 0.6)]
# drawings cut out and stood up: map, left, top, squares across
CUTS = [(19, 3, 2, 1), (19, 4, 2, 1), (19, 3, 3, 1), (19, 27, 9, 1), (19, 27, 27, 1), (19, 28, 27, 1), (19, 27, 28, 1), (20, 2, 4, 1),
        (21, 19, 28, 1), (21, 20, 28, 1), (22, 1, 14, 1), (22, 2, 14, 1), (22, 1, 15, 1), (22, 29, 2, 1), (22, 30, 2, 1), (22, 13, 29, 2),
        (23, 2, 4, 1), (23, 3, 4, 1), (23, 24, 15, 2), (24, 32, 9, 1), (24, 32, 10, 1), (24, 33, 9, 1)]


def simple(t):
    """The kinds of ground that are drawn alike count as one."""
    return np.where(np.isin(t, (0, 3)), PLAIN, np.where(t == 9, MOUNTAIN, t))


class Overland:
    def __init__(self, atlas):
        self.H, self.W = NY * STEP, NX * STEP
        store = Path(__file__).with_name("overland.npz")
        self.fill = np.load(store)["ground"].astype(int) if store.exists() else self.invent(atlas)
        for x0, y0, x1, y1 in RANGES:
            self.fill[y0 - Y0 : y1 - Y0, x0 - X0 : x1 - X0] = MOUNTAIN
        self.pics, self.kinds, self.pal = {}, {}, atlas.palette(18)[:16]
        for k in AT:
            t = atlas.terrain(*TERRAIN[k])
            h, w = t.shape
            a, b = atlas.layout(k)
            words = atlas.words(k)(a[:h, :w], b[:h, :w] * 0, 0)
            self.pics[k], self.kinds[k] = (draw_words(words, atlas.tiles(k)) & 15).astype(np.uint8), None
            self.kinds[k] = self.edge(t, self.pics[k])
        self.first = self.pics[19].copy()                 # as in the ROM, for the palisade
        self.stakes = sorted(set(np.unique(self.first[30 * SQ : 31 * SQ, 26 * SQ : 27 * SQ]).tolist()) - {0, 1, 5, 6})
        self.art = {}
        k, x, y = GRASS
        self.art[PLAIN] = self.pics[k][y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
        for c, k in ((BUSHES, 19), (SEA, 18), (FOREST, 18), (MOUNTAIN, 19), (HILL, 21), (SAND, 19)):
            self.art[c] = self._plain(k, c)
        self.inks = {c: set(np.unique(q).tolist()) for c, q in self.art.items()}
        self.rims = self._rims()
        rng = np.random.RandomState(5)
        self.sway = [self._noise(rng) for _ in range(2)]
        self.kind = self.fill.copy()
        for k in AT:
            self._run_on(k)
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
    def edge(t, pic=None):
        """The outermost squares have no terrain of their own: take the kind of the square beside them, or mountain where one is drawn."""
        out = np.pad(t[1:-1, 1:-1], 1, "edge")
        if pic is not None:
            slate = np.isin(pic, (12, 13)).reshape(t.shape[0], SQ, t.shape[1], SQ).mean((1, 3)) > 0.5
            slate[1:-1, 1:-1] = False
            out[slate & np.isin(out, (PLAIN, SAND, FOREST, HILL))] = MOUNTAIN
            ink = lambda *c: np.isin(pic, c).reshape(t.shape[0], SQ, t.shape[1], SQ).mean((1, 3))
            rim = np.ones(t.shape, bool)
            rim[1:-1, 1:-1] = False
            meadow = rim & np.isin(out, (PLAIN, 0, 3))    # trees or rocks drawn on it
            out[meadow & (ink(14) > .2) & (ink(7) > .2) & (ink(5) < .3)] = FOREST
            out[meadow & (ink(3, 4) > .45)] = HILL
        return out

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

    def _rims(self):
        """How the game draws the line between two kinds of ground: -> (this kind, that kind, side) -> the picture of this square beside it,
        first index = pixels away from the line, second = along it. Sides: 0 above, 1 below, 2 left, 3 right. The commonest drawing wins."""
        seen, inks = {}, self.inks
        for k in AT:
            t, pic = np.where(np.isin(self.kinds[k], (0, 3)), -1, simple(self.kinds[k])), self.pics[k]    # not beside walls or paths
            for y in range(2, t.shape[0] - 2):
                for x in range(2, t.shape[1] - 2):
                    for side, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                        a, b = t[y, x], t[y + dy, x + dx]
                        if a == b or SEA in (a, b) or -1 in (a, b) or any(t[y + s * dx, x + s * dy] != a or t[y + dy + s * dx, x + dx + s * dy] != b for s in (-1, 1)):
                            continue      # only where the line runs straight on
                        q = pic[y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
                        if set(np.unique(q).tolist()) - inks[a] - inks[b] - inks[PLAIN] - {7, 14} - ({3, 4} if SAND in (a, b) else set()):
                            continue      # a fence, a path or a building stands on it
                        q = (q, q[::-1], q.T, q.T[::-1])[side]
                        c = seen.setdefault((int(a), int(b), side), {})
                        c[q.tobytes()] = c.get(q.tobytes(), (0, q))[0] + 1, q
        out = {k: max(c.values(), key=lambda v: v[0])[1] for k, c in seen.items()}
        for a, b, _ in list(out):         # a side the game never shows: the drawing of the side across from it, or of any other
            for side in range(4):
                other = next(s for s in (side, side ^ 1, side ^ 2, side ^ 3) if (a, b, s) in out)
                out.setdefault((a, b, side), out[a, b, other])
        return out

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

    def _run_on(self, k):
        """Woods and hills drawn along a map's edge go on over invented meadow for a few squares."""
        t, (x, y) = self.kinds[k], AT[k]
        h, w = t.shape
        for j, i, dy, dx in [(0, i, -1, 0) for i in range(w)] + [(h - 1, i, 1, 0) for i in range(w)] + [(j, 0, 0, -1) for j in range(h)] + [(j, w - 1, 0, 1) for j in range(h)]:
            if t[j, i] in (FOREST, HILL):
                for n in range(1, 4 + (i + j) // 2 % 2 + (i + j) // 5 % 2):
                    v, u = y - Y0 + j + dy * n, x - X0 + i + dx * n
                    if not (0 <= v < self.H and 0 <= u < self.W) or self.fill[v, u] not in (PLAIN, BUSHES):
                        break
                    self.kind[v, u] = t[j, i]

    def _lay(self, k):
        x, y = AT[k][0] - X0, AT[k][1] - Y0
        t = self.kinds[k]
        self.kind[y : y + t.shape[0], x : x + t.shape[1]] = t

    def live(self, k, pic, t):
        """Lays the map the game has loaded over the one from the ROM; -> the tiles that changed."""
        t = self.edge(t, pic)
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
        # invented ground: coasts wander a little, but not where they meet the game's own maps; other lines run along the squares, like the game's
        py, px = np.arange(y * SQ, (y + h) * SQ), np.arange(x * SQ, (x + w) * SQ)
        n = self.sway[0].shape[0]
        off = np.full((len(py), len(px)), 99.0, np.float32)
        for k in AT:
            u, v = (AT[k][0] - X0) * SQ, (AT[k][1] - Y0) * SQ
            H, W = self.pics[k].shape
            dy, dx = np.maximum(v - py, py - (v + H - 1)).clip(0), np.maximum(u - px, px - (u + W - 1)).clip(0)
            off = np.minimum(off, np.maximum(dy[:, None], dx[None]))
        ours = off > 0                                    # the game's own maps are laid over the rest further down
        off = (off / 48).clip(0, 1)
        a, b = ((q[py[:, None] % n, px[None] % n] * off).astype(int) for q in self.sway)
        kind = simple(t)
        my, mx = np.broadcast_arrays(py[:, None] - y * SQ, px[None] - x * SQ)
        sy, sx = np.clip(my + a, 0, h * SQ - 1), np.clip(mx + b, 0, w * SQ - 1)
        coast = (kind[my // SQ, mx // SQ] == SEA) != (kind[sy // SQ, sx // SQ] == SEA)
        my, mx = np.where(coast, sy, my), np.where(coast, sx, mx)
        qy, qx, fy, fx = my // SQ, mx // SQ, my % SQ, mx % SQ
        want = kind[qy, qx]
        img = np.zeros(want.shape, np.uint8)
        for c, art in self.art.items():
            m = want == c
            if m.any():
                full = art[py % art.shape[0]][:, px % art.shape[1]]
                img[m] = full[m]
        spot = want, qy, qx, fy, fx, py, px
        self._edges(img, kind, ours, None, *spot)
        for k in AT:
            q = self.pics[k]
            ax, ay = (AT[k][0] - X0 - x) * SQ, (AT[k][1] - Y0 - y) * SQ
            u0, v0, u1, v1 = max(0, ax), max(0, ay), min(w * SQ, ax + q.shape[1]), min(h * SQ, ay + q.shape[0])
            if u0 < u1 and v0 < v1:
                img[v0:v1, u0:u1] = q[v0 - ay : v1 - ay, u0 - ax : u1 - ax]
        # the outermost squares of the game's maps get such an edge too where other ground was put beside them, if nothing but plain ground is drawn there
        inner, ring = np.zeros((h + 2, w + 2), bool), []
        for k in AT:
            H, W = self.kinds[k].shape
            ax, ay = AT[k][0] - X0 - x, AT[k][1] - Y0 - y
            inner[max(0, ay + 1) : max(0, ay + H + 1), max(0, ax + 1) : max(0, ax + W + 1)] = True
            ring += [(yy, xx) for yy in range(max(0, ay), min(h, ay + H)) for xx in range(max(0, ax), min(w, ax + W)) if yy - ay in (0, H - 1) or xx - ax in (0, W - 1)]
        for yy, xx in ring:
            c = int(kind[yy, xx])
            if c in (SEA, MOUNTAIN) or inner[yy : yy + 3, xx : xx + 3].all():
                continue
            at = slice(yy * SQ, (yy + 1) * SQ), slice(xx * SQ, (xx + 1) * SQ)
            if set(np.unique(img[at]).tolist()) == self.inks[c]:
                self._edges(img[at], kind, ours[at] | True, ~inner, *(q[at] for q in spot[:5]), py[at[0]], px[at[1]])
        return t, img

    def _edges(self, img, kind, ours, outside, want, qy, qx, fy, fx, py, px):
        """Beside another kind of ground: the game's own drawing of that edge, taken from the nearest line. Only pixels in `ours`; with `outside`, only
        lines towards those squares."""
        best = np.full(want.shape, SQ)
        p = np.pad(kind, 1, "edge")
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                there = p[qy + 1 + dy, qx + 1 + dx]
                ey = fy if dy < 0 else SQ - 1 - fy if dy > 0 else np.full_like(fy, -1)
                ex = fx if dx < 0 else SQ - 1 - fx if dx > 0 else np.full_like(fx, -1)
                far = np.maximum(ey, ex)
                close = (there != want) & (far < best) & ours
                if outside is not None:
                    close &= outside[qy + 1 + dy, qx + 1 + dx]
                if not close.any():
                    continue
                upright = ey >= ex
                for one, side in ((True, 0 if dy < 0 else 1), (False, 2 if dx < 0 else 3)):
                    part = close & (upright == one)
                    for code in np.flatnonzero(np.bincount(want[part] * 16 + there[part])).tolist():
                        A, B = code // 16, code % 16
                        rim = self.rims.get((A, B, side))
                        m = part & (want == A) & (there == B)
                        best[m] = far[m]
                        if rim is not None:
                            along = (px[None] + 0 * qy if one else py[:, None] + 0 * qx) % SQ
                            img[m] = rim[far[m], along[m]]
