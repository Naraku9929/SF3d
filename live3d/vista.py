"""The country round a town, as the overworld shows it: forest, hills, mountains, plains and sea, going on from the edge of the town's own map.

The console shows nothing beyond that edge. On the overworld a town is one or two squares; what lies round those squares is built here, SCALE
squares for each. It is scenery made for this view: nobody can walk there, and nothing about the game is read from it."""
import numpy as np
from overland import AT, BUSHES, FOREST, HILL, MOUNTAIN, PLAIN, SAND, SEA, X0, Y0
from townview import BED, GROUND, PAD, RIM, ROCK, SQ, TREE, WATER, WATERY, soften

# the towns whose maps are shown together, and where the overworld has them: map, left, top, right, bottom
HOMES = {0: ((0, 2), (18, 21, 5, 23, 7)), 4: ((4, 5), (18, 8, 21, 10, 23)), 6: ((6,), (19, 26, 26, 29, 29)), 8: ((8,), (19, 3, 2, 5, 4)),
         9: ((9,), (20, 1, 4, 4, 5)), 10: ((10,), (20, 1, 4, 4, 5)), 13: ((13,), (19, 27, 9, 28, 10)), 14: ((14,), (24, 30, 9, 32, 11)),
         29: ((29,), (20, 44, 1, 46, 3)), 30: ((30,), (23, 2, 4, 4, 6)), 31: ((31,), (22, 29, 2, 31, 4)), 33: ((33,), (22, 1, 14, 3, 16)),
         36: ((36,), (23, 24, 15, 26, 17))}
OF = {0: 0, 2: 0, 3: 0, 4: 4, 5: 4} | {k: k for k in HOMES if k not in (0, 4)}
SCALE, REACH, STEP = 9, 112, 2                            # squares for one of the overworld, how far it goes on, and how wide the pieces of ground are
MEADOW = {2: 0x3C, 13: 0x3C, 31: None, 36: None}          # its plain grass, where that is not the commonest green square; None: the green of its trees' feet
NEAR = 16                                                 # so far the trees are single ones
HAZE = (45.0, 210.0)
PEAK = {0: 7.0}                                           # towns with a hill of their own at the edge: the hills round them are as high
CRAG = 20                                                 # rock as the town itself is built on
TILES = {PLAIN: 0, FOREST: 1, HILL: 2, MOUNTAIN: 3, SAND: 4, SEA: 5, BUSHES: 6, CRAG: 7}
T = SQ * STEP                                             # dots of one tile of the picture
EDGE = 4                                                  # dots round it, so that nothing shines in from the next


def smooth(n, m, cells, seed):
    """Smooth noise from -1 to 1."""
    g = np.random.RandomState(seed).uniform(-1, 1, (n // cells + 3, m // cells + 3))
    y, x = np.arange(n) / cells, np.arange(m) / cells
    j, i, v, u = y.astype(int), x.astype(int), y % 1, x % 1
    v, u = (v * v * (3 - 2 * v))[:, None], (u * u * (3 - 2 * u))[None]
    at = lambda a, b: g[(j + a)[:, None], (i + b)[None]]
    return (at(0, 0) * (1 - u) + at(0, 1) * u) * (1 - v) + (at(1, 0) * (1 - u) + at(1, 1) * u) * v


def deep(m, most):
    """How many pieces of ground one is from the edge of it."""
    out, now = np.zeros(m.shape, np.float32), m.copy()
    for k in range(most):
        out += now
        p = np.pad(now, 1, constant_values=True)
        now = now & p[2:, 1:-1] & p[:-2, 1:-1] & p[1:-1, 2:] & p[1:-1, :-2]
        if k % 2:
            now &= p[2:, 2:] & p[:-2, :-2] & p[2:, :-2] & p[:-2, 2:]
    return out


class Vista:
    """What townscene.Part wants to know of a place."""

    def __init__(self, land, places, at, icon, number):
        """places: the maps shown together, built. at: how far each is moved (x, z). land: the overworld (overland.py)."""
        self.number, self.joined, self.room, self.low_, self.flights, self.cuts = number, False, 0, None, [], []
        rects = [(x - RIM, z - RIM, x + p.w + RIM, z + p.h + RIM) for p, (x, z) in zip(places, at)]
        rects = [tuple(int(v) for v in q) for q in rects]
        r = min(q[0] for q in rects), min(q[1] for q in rects), max(q[2] for q in rects), max(q[3] for q in rects)
        self.corner = x0, z0 = int(r[0] - REACH), int(r[1] - REACH)
        self.w, self.h = -(-(r[2] + REACH - x0) // STEP) * STEP, -(-(r[3] + REACH - z0) // STEP) * STEP
        nx, nz = self.w // STEP, self.h // STEP
        X, Z = np.meshgrid(x0 + (np.arange(nx) + .5) * STEP, z0 + (np.arange(nz) + .5) * STEP)
        # which square of the town's edge is nearest, and how far that is
        far, kind, high = np.full(X.shape, 1e9), np.full(X.shape, PLAIN), np.zeros((nz + 1, nx + 1))
        CX, CZ = np.meshgrid(x0 + np.arange(nx + 1) * STEP, z0 + np.arange(nz + 1) * STEP)
        cfar = np.full(CX.shape, 1e9)
        self.hole = np.zeros(X.shape, bool)
        for p, (a, b), q in zip(places, at, rects):
            d = np.hypot(np.maximum(q[0] - X, X - q[2]).clip(0), np.maximum(q[1] - Z, Z - q[3]).clip(0))
            i = np.clip(np.floor(X - a).astype(int), 0, p.w - 1) + PAD
            j = np.clip(np.floor(Z - b).astype(int), 0, p.h - 1) + PAD
            k = p.kind[j, i]
            wet = np.pad(np.zeros((p.h, p.w), bool), PAD)
            wet[:] = p.bank.reshape(p.H, 4, p.W, 4).mean((1, 3)) > .5
            k = np.where((k == WATERY) & wet[j, i], SEA, np.where(k == TREE, FOREST, np.where(k == ROCK, HILL, PLAIN)))
            if hasattr(p.hills, "cliff") and p.number != 36:
                k = np.where(p.hills.cliff[j, i] & (k == PLAIN), CRAG, k)
            m = d < far
            far[m], kind[m] = d[m], k[m]
            c = np.hypot(np.maximum(q[0] - CX, CX - q[2]).clip(0), np.maximum(q[1] - CZ, CZ - q[3]).clip(0))
            for v, u in np.argwhere((c < cfar) & (c < 40)):
                high[v, u] = p.ground(min(max(CX[v, u] - a, .05 - RIM), p.w + RIM - .05), min(max(CZ[v, u] - b, .05 - RIM), p.h + RIM - .05))
                if p.number in PEAK and c[v, u] < .01:       # exactly as high as the hill that ends there
                    e = p.rock[int(round(CZ[v, u] - b)) + PAD, int(round(CX[v, u] - a)) + PAD]
                    high[v, u] = e if e else high[v, u]
                g, f = (int(np.clip((q - o + PAD) * 4, 0, n * 4 - 1)) for q, o, n in ((CZ[v, u], b, p.H), (CX[v, u], a, p.W)))
                if p.bank[g, f] > .5:
                    high[v, u] = min(high[v, u], BED + float(p.low[g // 4, f // 4]))
            cfar = np.minimum(cfar, c)
            n = np.clip(np.floor(Z - b).astype(int) + PAD, 0, p.H - 1), np.clip(np.floor(X - a).astype(int) + PAD, 0, p.W - 1)
            self.hole |= p.own[n] & (X - STEP / 2 >= q[0] - .01) & (X + STEP / 2 <= q[2] + .01) & (Z - STEP / 2 >= q[1] - .01) & (Z + STEP / 2 <= q[3] + .01)
        # what the overworld has there
        k, a0, b0, a1, b1 = icon
        ox, oy = AT[k][0] - X0, AT[k][1] - Y0
        core = r[0] + RIM, r[1] + RIM, r[2] - RIM, r[3] - RIM
        def out(v, lo, hi, a, b):
            return np.where(v < lo, a + (v - lo) / SCALE, np.where(v > hi, b + (v - hi) / SCALE, a + (v - lo) / (hi - lo) * (b - a)))
        u = ox + out(X, core[0], core[2], a0, a1) + .3 * smooth(nz, nx, 5, 1)
        v = oy + out(Z, core[1], core[3], b0, b1) + .3 * smooth(nz, nx, 5, 2)
        U, V = np.floor(u).astype(int), np.floor(v).astype(int)
        off = (U < 0) | (V < 0) | (U >= land.W) | (V >= land.H)
        what = land.kind[np.clip(V, 0, land.H - 1), np.clip(U, 0, land.W - 1)]
        what = np.where(off, SEA, what)
        what = np.where(what == 9, MOUNTAIN, np.where(np.isin(what, tuple(q for q in TILES if q != CRAG)), what, PLAIN))
        # beside the town the ground goes on as the map ends
        near = far + 4 * smooth(nz, nx, 4, 3) < 9
        what[near | (far <= STEP)] = kind[near | (far <= STEP)]
        self.what = what
        # how high it lies
        big, hill, wood = (deep(np.isin(what, q), n) for q, n in (((MOUNTAIN,), 14), ((HILL, MOUNTAIN, CRAG), 7), ((FOREST,), 3)))
        rough, wide = smooth(nz, nx, 2, 4), smooth(nz, nx, 6, 5)
        z = np.where(hill > 0, hill * .8 + .6 * rough, 0) + np.where(big > 0, big * 1.7 * (1 + .35 * wide) + 1.6 * rough * np.minimum(big, 3) / 3, 0)
        steep = np.zeros((nz + 1, nx + 1), bool)
        if number in PEAK:
            inside = far < .01
            hill = deep(np.isin(what, (HILL, MOUNTAIN)) | inside, 4)
            z = np.where(np.isin(what, (HILL, MOUNTAIN)), np.maximum(z, PEAK[number] * np.minimum(hill / 3, 1) ** .8 + .9 * rough + .8 * wide), z)
            q = np.pad(np.isin(what, (HILL, MOUNTAIN)), 1)
            steep = q[1:, 1:] | q[:-1, 1:] | q[1:, :-1] | q[:-1, :-1]
        z = np.where(what == SEA, BED - .3, z)
        p = np.pad(z, 1, "edge")
        corner = (p[1:, 1:] + p[:-1, 1:] + p[1:, :-1] + p[:-1, :-1]) / 4
        wet = np.pad(what == SEA, 1, "edge")
        shore = wet[1:, 1:] | wet[:-1, 1:] | wet[1:, :-1] | wet[:-1, :-1]
        dry = ~(wet[1:, 1:] & wet[:-1, 1:] & wet[1:, :-1] & wet[:-1, :-1])
        corner = np.where(shore & dry, np.minimum(corner, WATER - .1), corner)
        f = np.clip(cfar / np.where(steep, 7, 14), 0, 1)
        f = f * f * (3 - 2 * f)
        corner = np.where(shore, np.where(cfar < .01, high, corner), f * corner + (1 - f) * high)
        self.corner_y = corner
        # trees by themselves near the town, a roof of leaves further away
        roof = np.where((what == FOREST) & (far > NEAR - 6), 1.15 + .25 * rough, 0)
        q = np.pad(what == FOREST, 1, "edge")
        leaves = (q[1:, 1:] & q[:-1, 1:] & q[1:, :-1] & q[:-1, :-1])
        q = np.pad(roof, 1, "edge")
        self.leaf = np.where(leaves, np.minimum(np.minimum(q[1:, 1:], q[:-1, 1:]), np.minimum(q[1:, :-1], q[:-1, :-1])), 0)
        self._solid(what, nx, nz)
        self._trees(what, far, X, Z)
        self._water(what, nx, nz)

    def _solid(self, what, nx, nz):
        y = self.corner_y + self.leaf
        big = np.pad(y, 1, "edge")
        N = np.stack([(big[1:-1, :-2] - big[1:-1, 2:]) / (2 * STEP), np.ones_like(y), (big[:-2, 1:-1] - big[2:, 1:-1]) / (2 * STEP)], -1)
        N /= np.linalg.norm(N, axis=-1, keepdims=True)
        j, i = np.nonzero(~self.hole)
        tile = np.vectorize(TILES.get)(what[j, i])
        rng = np.random.RandomState(3)
        turn = rng.randint(0, 2, len(j)) * np.isin(tile, (2, 3, 7))             # rock is not the same everywhere
        v = []
        n = len(TILES)
        for a, b in ((0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)):
            s = np.where(turn, 1 - a, a)
            U = (tile * (T + 2 * EDGE) + EDGE + s * T) / (n * (T + 2 * EDGE))
            V = (EDGE + b * T) / (T + 2 * EDGE)
            v.append(np.concatenate([np.stack([(i + a) * STEP, y[j + b, i + a], (j + b) * STEP], -1), N[j + b, i + a], np.stack([U, np.full(len(j), V)], -1)], -1))
        self.solid = np.stack(v, 1).astype(np.float32).reshape(-1, 8)

    def _trees(self, what, far, X, Z):
        """The first rows of a wood, and its edge further on."""
        wood = (what == FOREST) & ~self.hole
        out = []
        rng = np.random.RandomState(8)
        front = wood & (np.roll(what, -1, 0) != FOREST) & (far < 60)
        for j, i in np.argwhere(wood & (far <= NEAR) | front):
            for a in range(STEP):
                for b in range(STEP):
                    out.append(((i + (a + .5) / STEP) * STEP + rng.uniform(-.22, .22), (j + (b + .85) / STEP) * STEP + rng.uniform(-.2, .1)))
        for j, i in np.argwhere((what == BUSHES) & ~self.hole & (far < 50)):
            if rng.rand() < .5:
                out.append(((i + rng.rand()) * STEP, (j + rng.rand()) * STEP))
        self.trees = out

    def _water(self, what, nx, nz):
        self.W, self.H = self.w + 2 * PAD, self.h + 2 * PAD
        wet = (what == SEA) & ~self.hole
        fine = lambda n: np.repeat(np.repeat(wet, STEP * n, 0), STEP * n, 1)
        self.bank = np.pad(np.clip(soften(fine(4).astype(np.float32), 2) * 1.6, 0, 1), PAD * 4, "edge")
        self.own = np.pad(fine(1), PAD)
        self.own = self.own | np.roll(self.own, 1, 0) | np.roll(self.own, 1, 1)
        self.own &= ~np.pad(np.repeat(np.repeat(self.hole, STEP, 0), STEP, 1), PAD)
        self.low = np.zeros((self.H, self.W), np.float32)

    def soil(self, x, z):
        i, j = min(max(x / STEP, 0), self.w // STEP - 1e-3), min(max(z / STEP, 0), self.h // STEP - 1e-3)
        a, b, y = int(i), int(j), self.corner_y
        u, v = i - a, j - b
        return float((y[b, a] * (1 - u) + y[b, a + 1] * u) * (1 - v) + (y[b + 1, a] * (1 - u) + y[b + 1, a + 1] * u) * v)

    def ground(self, x, z):
        return self.soil(x, z) if 0 <= x < self.w and 0 <= z < self.h and not self.hole[int(z // STEP), int(x // STEP)] else 0.0

    def stand(self, x, y):
        return 0.0

    def blocks(self, x, y, z):
        return False

    hidden = lambda self, x, y: False


def picture(land, place, town_, tiles, pal):
    """One tile for each kind of ground: grass and trees as the town has them, the rest from the overworld."""
    from sf1state import draw_words
    block = lambda k: draw_words(place.words(np.array([[k]], np.uint16), np.zeros((1, 1), np.uint16), 0), tiles)
    pal = np.asarray(pal)
    size = T + 2 * EDGE
    def tile(rgb, zoom=1):
        rgb = np.repeat(np.repeat(rgb, zoom, 0), zoom, 1)
        i = (np.arange(size) - EDGE) % rgb.shape[0]
        j = (np.arange(size) - EDGE) % rgb.shape[1]
        return rgb[i][:, j]
    out = np.zeros((size, size * len(TILES), pal.shape[1]), np.uint8)
    town = {}
    img = pal[place.words_picture(town_)].astype(int)[..., :3].reshape(place.h, SQ, place.w, SQ, 3).mean((1, 3))
    green = (img[..., 1] > img[..., 0] * 1.15) & (img[..., 1] > img[..., 2] * 1.15)
    for k in (PLAIN, FOREST):
        m = {PLAIN: GROUND, FOREST: TREE}[k]
        edge = np.zeros(place.base_kind.shape, bool)
        edge[:2] = edge[-2:] = edge[:, :2] = edge[:, -2:] = True
        for where in (edge, np.ones_like(edge)):
            at = np.argwhere((place.base_kind == m) & where & ~place.standing & green)
            if len(at):
                names = place.base[at[:, 0], at[:, 1]]
                town[k] = int(np.bincount(names).argmax())
                break
    full = lambda q: np.dstack([q[..., :3]] + ([np.full(q.shape[:2], 255, np.uint8)] if pal.shape[1] == 4 else [])).astype(np.uint8)
    over = {k: full(np.asarray(land.pal)[land.art[k]]) for k in (HILL, MOUNTAIN, SAND, FOREST, PLAIN, BUSHES)}
    if place.number in MEADOW and MEADOW[place.number]:
        town[PLAIN] = MEADOW[place.number]
    foot = np.full((SQ, SQ), 3) if PLAIN not in town or place.number in MEADOW and MEADOW[place.number] is None else None
    grass = pal[foot] if foot is not None else pal[block(town[PLAIN])]
    crag = over[HILL]
    if hasattr(place.hills, "cliff"):
        at = place.hills.cliff[PAD:-PAD, PAD:-PAD] & (place.base_kind != WATERY) & (img.max(2) > 45) & ~green
        if at.any():
            crag = pal[block(int(np.bincount(place.base[at]).argmax()))]
    wood = pal[block(town[FOREST])] if FOREST in town else over[FOREST]
    sea = np.zeros((SQ, SQ, pal.shape[1]), np.uint8) + np.uint8([40, 90, 150, 255][: pal.shape[1]])
    for k, rgb, zoom in ((PLAIN, grass, 1), (FOREST, wood, 1), (HILL, over[HILL], 2), (MOUNTAIN, over[MOUNTAIN], 2), (SAND, over[SAND], 1), (SEA, sea, 1), (BUSHES, over[BUSHES], 1), (CRAG, crag, 1)):
        out[:, TILES[k] * size : (TILES[k] + 1) * size] = tile(rgb, zoom)
    return out


def build(atlas, number, land=None):
    """-> the land, its picture, its tree"""
    import joined
    from overland import Overland
    from townview import Place
    members, icon = HOMES[number]
    places, towns = [], []
    for k in members:
        t, tiles = atlas.town(k), atlas.tiles(k)
        t = joined.outdoors(t)
        p = Place(t, atlas.words(k), tiles, k if len(members) > 1 else None, atlas.ground(k))
        p.set_state(t)
        places.append(p)
        towns.append(t)
    land = land or Overland(atlas)
    v = Vista(land, places, [joined.offset(k) for k in members], icon, number)
    pal = atlas.palette(members[-1])
    return v, picture(land, places[-1], towns[-1], atlas.tiles(members[-1]), pal), places[-1].tree_picture(pal)

