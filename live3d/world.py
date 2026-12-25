"""Turns the battle map in the console's memory into 3D scenery.

The art is the game's own map tiles. The game holds no heights, so the plan below says how
tall each square is. It was drawn by hand for the first battle only, and it affects looks,
never where anything stands.
"""
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()

SQ = 24               # pixels per square
W, H = 16, 22         # squares, including the game's one-square blank border
PLAN = """
ccccWWWGGWWWcccc
ccccWBBBBBBWcccc
ccccWBBBBBBWcccc
ccWWWffffffWWWcc
ccWBBffffffBBWcc
ccWBBffffffBBWcc
ccWffffffffffWcc
ccWWfffffffWWWcc
..WBfffffffBBW..
..WBfffffffBBW..
..RffffffffffW..
..RffffffffffW..
..fffffffffffW..
..WWffffffWWWW..
..BBffffffBBBB..
..BBffffffBBBB..
..BBffssssBBBB..
................
................
................
................
................
""".split()
# c cliff   W wall   G gate   f raised floor   s steps   R rubble   . grass
# B square on which the map draws the front of the wall above it: the front stands upright at the foot of that
# wall, straight below its white trim, and the square itself is floor (inside the ruin) or grass (in front of it)
AFTER = PLAN
BEFORE = list(PLAN)  # the ruin before the earthquake: the west wall and the south-west corner still stand
BEFORE[7], BEFORE[8], BEFORE[9] = "ccWWWWfffffWWWcc", "..WBBBfffffBBW..", "..WBBBfffffBBW.."
BEFORE[10], BEFORE[11], BEFORE[12] = "..WfffffffffffW..".replace("fffffffffff", "ffffffffff"), "..WffffffffffW..", "..WffffffffffW.."
BEFORE[13], BEFORE[14], BEFORE[15], BEFORE[16] = "..WWWWffffWWWW..", "..BBBBffffBBBB..", "..BBBBffffBBBB..", "..BBBBssssBBBB.."
FLOOR, WALL, GATE, RUBBLE = 1.0, 3.0, 4.0, 1.7
BED, WATER = -2.6, -1.25
# outline of the chasm as drawn on the map, in squares
CHASM = [(-1, 12.0), (2, 11.8), (3.4, 11.6), (4.6, 10.6), (4.9, 9.95), (7, 9.95), (7.4, 11.1), (6.7, 12.1), (6.35, 13), (6.6, 14.5),
         (6.2, 15.9), (5.7, 16.9), (4.6, 17.6), (3.2, 18.9), (2.1, 19.6), (1.0, 19.1), (-1, 19.7), (-1, 18), (0.9, 17.4), (2.6, 17.4),
         (4.2, 17), (4.2, 12.9), (2, 12.9), (2, 13.8), (-1, 15.6)]


def code(x, y):
    x, y = min(max(x, 0), W - 1), min(max(y, 0), H - 1)
    return PLAN[y][x]


def cliff(x, z):
    return max(0.0, (7.75 - z) * 0.95) + (0.28 * np.sin(x * 2.3 + z * 1.7) + 0.2 * np.sin(x * 5.1 - z * 3.1)) * min(1, max(0.0, 7.4 - z))


def level(x, y):
    """Ground level of a square before the chasm is cut into it."""
    c = code(x, y)
    if c == "W":
        return WALL
    if c == "B":
        return FLOOR if y < 13 else 0.0
    return {"G": WALL, "R": RUBBLE, "f": FLOOR, "s": FLOOR / 2}.get(c, 0.0)


def blur(a, r):
    k = np.ones(2 * r + 1) / (2 * r + 1)
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, "edge"), k, "valid"), 0, a.astype(float))
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, "edge"), k, "valid"), 1, a)


class World:
    def __init__(self, rgb, terrain):
        """rgb: the whole map drawn from memory at full brightness, 528 x 384."""
        self.rgb, self.terrain, self.broken = rgb, terrain, self.is_broken(rgb)
        self.activate()
        self._chasm()
        self._trees()
        self._remap()
        self._shape()

    SHAPES = {}

    def _shape(self):
        key = (self.broken, self.terrain.tobytes())
        if key not in self.SHAPES:
            # building it takes a second, so it is kept on disk beside this file until this file changes
            name = hashlib.md5(HERE.read_bytes() + repr(key).encode()).hexdigest()
            store = HERE.with_name("first_battle_%s.npz" % ("after" if self.broken else "before"))
            try:
                with np.load(store) as kept:
                    if str(kept["name"]) == name:
                        self.SHAPES[key] = kept["solid"], [tuple(q) for q in kept["extra"].tolist()]
            except (OSError, KeyError, ValueError):
                pass
            if key not in self.SHAPES:
                self.SHAPES[key] = np.array(self._solid(), np.float32).reshape(-1, 8), self.extra
                try:
                    np.savez(store, name=name, solid=self.SHAPES[key][0], extra=np.array(self.extra))
                except OSError:
                    pass
        self.solid, self.extra = self.SHAPES[key]

    @classmethod
    def prepare(cls, terrain):
        """Work out the ruin's shape after the earthquake ahead of time. The picture is not needed for that."""
        global PLAN
        kept, w = PLAN, cls.__new__(cls)
        w.terrain, w.broken = terrain, True
        w.activate()
        w._chasm()
        w._shape()
        PLAN = kept

    def activate(self):
        global PLAN
        PLAN = AFTER if self.broken else BEFORE

    @staticmethod
    def is_broken(rgb):
        """Has the earthquake opened the floor? Read off the map's own tiles: they are black there afterwards."""
        return bool((rgb[12 * SQ : 16 * SQ, 4 * SQ : 6 * SQ].sum(2) == 0).mean() > 0.65)  # 0.38 before (dark brick joints), 0.93 after

    # chasm -----------------------------------
    def _chasm(self):
        from PIL import Image, ImageDraw
        im = Image.new("L", (W * SQ, H * SQ))
        ImageDraw.Draw(im).polygon([(x * SQ, y * SQ) for x, y in CHASM], fill=1)
        hole = np.array(im).astype(bool)
        if not self.broken:
            hole[:, 2 * SQ :] = False  # only the old gully west of the ruin
        for y in range(H):
            for x in range(W):
                # squares the game lets walkers stand on stay solid ground
                if code(x, y) in "WBGRs" or self.terrain[y, x] in (2, 3, 4, 5):
                    hole[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = False
        self.depth = np.clip((blur(blur(hole, 5), 4) - 0.5) / 0.42, 0, 1)

    def drop(self, x, z):
        px = min(max(int(x * SQ), 0), W * SQ - 1), min(max(int(z * SQ), 0), H * SQ - 1)
        return self.depth[px[1], px[0]] if 0 <= x <= W and 0 <= z <= H else 0.0

    # trees: find each copy of the lone tree at square (1,16) ----------------------
    def _trees(self):
        g = self.rgb
        self.grass = g[17 * SQ + 12, 8 * SQ + 2].astype(int)
        t = g[16 * SQ : 17 * SQ, 1 * SQ : 2 * SQ]
        self.tree_art = t.copy()
        solid = (t.astype(int) != self.grass).any(2)
        self.tree_mask = solid
        top = solid[:13]
        self.trees = []
        for y in range(0, H * SQ - 12, 4):
            for x in range(-12, W * SQ - 11, 4):
                x0, x1 = max(x, 0), min(x + SQ, W * SQ)
                y1 = min(y + 13, H * SQ)
                a, b, m = g[y:y1, x0:x1], t[: y1 - y, x0 - x : x1 - x], top[: y1 - y, x0 - x : x1 - x]
                if m.sum() > 60 and (a[m] == b[m]).all(1).mean() > 0.97:
                    self.trees.append(((x + 12) / SQ, (y + 21) / SQ))

    # ground art with trees, pillars and wall fronts taken out ----------------------
    def _remap(self):
        ph, pw = H * SQ, W * SQ
        src = np.arange(ph * pw).reshape(ph, pw)
        idx = src.copy()
        out = src.copy()

        def patch(cx, cy, fx, fy, w=1, h=1):
            """Fill square(s) from the art of another square."""
            for j in range(h):
                for i in range(w):
                    out[(cy + j) * SQ : (cy + j + 1) * SQ, (cx + i) * SQ : (cx + i + 1) * SQ] = idx[fy * SQ : (fy + 1) * SQ, fx * SQ : (fx + 1) * SQ]

        # tree pixels become grass
        lone = self.rgb.astype(int)
        green = idx[17 * SQ + 12, 8 * SQ + 2]
        area = np.zeros((ph, pw), bool)
        for tx, tz in self.trees:
            x, y = int(tx * SQ) - 12, int(tz * SQ) - 21
            area[max(y, 0) : y + SQ, max(x, 0) : max(x + SQ, 0)] = True
        out[area] = green
        # where the map draws a wall's front, lay the ground that front stands on
        for y in range(H):
            for x in range(W):
                if code(x, y) == "B":
                    out[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = green if y > 13 else idx[8 * SQ : 9 * SQ, 7 * SQ : 8 * SQ] if y > 2 else idx[3 * SQ : 4 * SQ, 8 * SQ : 9 * SQ]
        for x in (5, 6, 9, 10):           # pillars off the floor
            patch(x, 3, 7, 3)
            patch(x, 4, 7, 5)
        out[SQ : 3 * SQ, 5 * SQ : 11 * SQ] = idx[3 * SQ + 12, 8 * SQ + 12]  # one landing, not a band for every row
        for y, x in ((3, 5), (3, 6), (3, 9), (3, 10)):    # its cracks, where no pillar hides them
            out[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ] = idx[3 * SQ : 4 * SQ, 8 * SQ : 9 * SQ]
        out[3 * SQ : 3 * SQ + 3, 5 * SQ : 11 * SQ] = idx[3 * SQ + 12, 8 * SQ + 12]
        out[3 * SQ + 3 : 4 * SQ, 6 * SQ + 9 : 7 * SQ] = idx[3 * SQ + 3 : 4 * SQ, 6 * SQ + 9 : 7 * SQ]
        out[3 * SQ + 3 : 4 * SQ, 9 * SQ : 9 * SQ + 14] = idx[3 * SQ + 3 : 4 * SQ, 9 * SQ : 9 * SQ + 14]
        # chasm sides get the cliff art instead of plain black
        ry, rx = (int(10.25 * SQ), int(5.1 * SQ)) if self.broken else (int(12.35 * SQ), 2)
        rock = idx[ry : ry + 20, rx : rx + 44]
        rock = np.concatenate([rock, rock[:, ::-1]], 1)
        rock = np.concatenate([rock, rock[::-1]], 0)
        rock = np.tile(rock, (ph // 40 + 1, pw // 88 + 1))[:ph, :pw]
        dark = (self.rgb.sum(2) == 0) & (self.depth > 0.02)
        if self.broken:
            dark[13 * SQ : 17 * SQ, 4 * SQ : 5 * SQ + 8] |= self.depth[13 * SQ : 17 * SQ, 4 * SQ : 5 * SQ + 8] > 0.02  # torn ends of the fallen wall
        out[dark] = rock[dark]
        # what is solid black on the map but lies outside the hole is its brink
        black = blur((self.rgb.sum(2) == 0).astype(float), 3) > 0.999
        black = blur(black.astype(float), 3) > 0.001
        codes = np.array([[code(x, y) in ".f" and x < 8 and y > 9 for x in range(W)] for y in range(H)])
        black &= np.repeat(np.repeat(codes, SQ, 0), SQ, 1) & (self.rgb.sum(2) == 0)
        out[black] = rock[black]
        self.rock = rock.reshape(-1)
        self.remap = out.reshape(-1)

    def texture(self, rgb):
        """The map as drawn, the ground with standing objects removed, and bare rock."""
        flat = rgb.reshape(-1, 3)
        return np.concatenate([rgb, flat[self.remap].reshape(rgb.shape), flat[self.rock].reshape(rgb.shape)], 1)

    # meshes -----------------------------------------------------------------------
    @staticmethod
    def uv(x, y, ground=True):
        return ((min(max(x, 0.02), W - 0.02) + W * int(ground)) / (3 * W), min(max(y, 0.02), H - 0.02) / H)

    def height(self, x, y, u, v):
        """Height inside square (x, y) at fractions u, v."""
        c = code(x, y)
        if c == "c":
            return cliff(x + u, y + v)
        if c == "s":
            return FLOOR * (1 - (np.floor(min(v, 0.999) * 3) + 1) / 4)
        base = level(x, y)
        if c in "WBG":
            return base
        if c == "R":
            return base - 0.5 + 0.35 * np.sin((x + u) * 9) * np.sin((y + v) * 7)
        d = self.drop(x + u, y + v)
        return base + (BED - base) * (d * d * (3 - 2 * d))

    def stand(self, x, y):
        """Where a unit's feet go. Flyers over the chasm stay at floor level."""
        c = code(int(x), int(y))
        if c == "s":
            return FLOOR / 2
        return level(int(x), int(y)) if c not in "c" else 0.0

    def _solid(self):
        out = []

        def quad(a, b, c, d, n, ta, tb, tc, td):
            for p, t in ((a, ta), (b, tb), (c, tc), (a, ta), (c, tc), (d, td)):
                out.extend((*p, *n, *t))

        def floor_patch(x, y, n, hfun, uvf):
            hs = [[hfun(i / n, j / n) for i in range(n + 1)] for j in range(n + 1)]
            nr = np.zeros((n + 1, n + 1, 3))
            e = 0.04
            for j in range(n + 1):
                for i in range(n + 1):
                    u, v = i / n, j / n
                    dx = (hfun(min(u + e, 1), v) - hfun(max(u - e, 0), v)) / (min(u + e, 1) - max(u - e, 0))
                    dz = (hfun(u, min(v + e, 1)) - hfun(u, max(v - e, 0))) / (min(v + e, 1) - max(v - e, 0))
                    q = np.array([-dx, 1, -dz])
                    nr[j, i] = q / np.linalg.norm(q)
            for j in range(n):
                for i in range(n):
                    pts = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                    for k3 in ((0, 1, 2), (0, 2, 3)):
                        tri = [pts[k] for k in k3]
                        bare = steep([(x + a / n, hs[b][a], y + b / n) for a, b in tri]) if n >= 8 else None
                        for k, (a, b) in enumerate(tri):
                            out.extend((x + a / n, hs[b][a], y + b / n, *nr[b, a], *(bare[k] if bare else uvf(x + a / n, y + b / n))))

        def steep(p):
            """A steep piece of ground shows the rock beneath it, as far down as it goes, not the ground drawn out long."""
            (ax, ah, az), (bx, bh, bz), (cx, ch, cz) = p
            n = np.cross((bx - ax, bh - ah, bz - az), (cx - ax, ch - ah, cz - az))
            if max(ah, bh, ch) - min(ah, bh, ch) < 0.12 or abs(n[1]) > 0.75 * np.linalg.norm(n):
                return None
            k = (lambda q: q[2]) if abs(n[0]) > abs(n[2]) else (lambda q: q[0])
            o = 2 * np.floor(min(map(k, p)) / 2)
            return [self.uv(k(q) - o + 6, 6 - q[1], 2) for q in p]

        def skirt(x, y, dx, dy):
            """Closes the upright gap between two neighbours along their common edge."""
            k = 12
            for i in range(k):
                hs = []
                for f in ((i + 0.02) / k, (i + 0.98) / k):
                    u, v = (0.9999 if dx > 0 else 0.0, f) if dx else (f, 0.9999 if dy > 0 else 0.0)
                    hs.append((self.at(x, y, u, v), self.at(x + dx, y + dy, 1 - u if dx else u, v if dx else 1 - v)))
                if max(a - b for a, b in hs) < 0.015:
                    continue
                X, Z = x + (dx > 0), y + (dy > 0)
                a, b = ((X, y + i / k), (X, y + (i + 1) / k)) if dx else ((x + i / k, Z), (x + (i + 1) / k, Z))
                if dx > 0 or dy < 0:
                    a, b, hs = b, a, hs[::-1]
                c, orange = self.kind(x, y), self.kind(x, y) == "c"
                def t(p, h):
                    along = p[1] if dx else p[0]
                    along = along % 1 if (along % 1 or p == a) else 0.0 if min(a, b) == p else 1.0
                    if orange:
                        return self.uv(1 + along * 0.96 + 0.02, 0.1 + (12 - h) % 5.0, False)
                    if c == "R":
                        return self.uv(2 + along * 0.96 + 0.02, 10.1 + min(max(1.7 - h, 0), 1.7), False)
                    return self.uv(6 + along, 6 - h, 2)
                (ta, la), (tb, lb) = hs
                la, lb = min(la, ta), min(lb, tb)
                rows = int(np.ceil(max(ta - la, tb - lb) / 2.5)) if orange else 1
                for r in range(rows):
                    q = lambda top, low, r=r: top + (low - top) * r / rows
                    p = [(a, q(ta, la)), (a, q(ta, la, r + 1)), (b, q(tb, lb, r + 1)), (b, q(tb, lb))]
                    if orange:                            # the picture must not wrap round inside one piece
                        top = max(p[0][1], p[3][1])
                        tt = [self.uv(1.02 + 0.96 * (abs((e[1] if dx else e[0]) - (y if dx else x))), 0.1 + (top - h), False) for e, h in p]
                    else:
                        tt = [t(e, h) for e, h in p]
                    quad(*((e[0], h, e[1]) for e, h in p), (dx, 0, dy), *tt)

        def side(x, y, dx, dy, top, bottom, art):
            """Upright face of square (x, y) towards (dx, dy)."""
            if dx:
                X = x + (dx > 0)
                e0, e1 = ((X, y + 1), (X, y)) if dx > 0 else ((X, y), (X, y + 1))
            else:
                Z = y + (dy > 0)
                e0, e1 = ((x, Z), (x + 1, Z)) if dy > 0 else ((x + 1, Z), (x, Z))
            t = top
            while t > bottom + 1e-6:
                b = max(bottom, np.ceil(t - 1 - 1e-6) if t % 1 else t - 1)
                ax, ay = art(top - t)
                r = t - b
                q = lambda fx, fy: self.uv(ax + 0.02 + fx * 0.96, ay + 0.02 + fy * 0.96, False)
                quad((e0[0], t, e0[1]), (e0[0], b, e0[1]), (e1[0], b, e1[1]), (e1[0], t, e1[1]), (dx, 0, dy), q(0, 0), q(0, r), q(1, r), q(1, 0))
                t = b

        brick = lambda k: (12, 15 if int(k) % 2 else 14)
        rock = lambda k: (1, 3 + int(k) % 3)
        for y in range(H):
            for x in range(W):
                c = code(x, y)
                near_chasm = c in ".fs" and self.depth[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ].max() > 0
                if c == "s":
                    for k in range(3):
                        h, z0, z1 = FLOOR * (1 - (k + 1) / 4), y + k / 3, y + (k + 1) / 3
                        quad((x, h, z0), (x, h, z1), (x + 1, h, z1), (x + 1, h, z0), (0, 1, 0), *(self.uv(*q) for q in ((x, z0), (x, z0 + 0.2), (x + 1, z0 + 0.2), (x + 1, z0))))
                        quad((x, h + .25, z0), (x, h, z0), (x + 1, h, z0), (x + 1, h + .25, z0), (0, 0, 1), *(self.uv(*q, False) for q in ((x, z0 + .2), (x, z1), (x + 1, z1), (x + 1, z0 + .2))))
                    quad((x, .25, y + 1), (x, 0, y + 1), (x + 1, 0, y + 1), (x + 1, .25, y + 1), (0, 0, 1), *(self.uv(*q, False) for q in ((x, y + .87), (x, y + 1), (x + 1, y + 1), (x + 1, y + .87))))
                else:
                    n = 12 if near_chasm else 6 if c in "cR" else 1
                    floor_patch(x, y, n, lambda u, v: self.height(x, y, u, v), self.uv)
                top = level(x, y)
                if c == "G" and y == 0:
                    self._arch(x, quad)
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    nx, ny = x + dx, y + dy
                    if not (0 <= ny < H and 0 <= nx < W):
                        if c in "c.f":
                            skirt(x, y, dx, dy)
                        continue
                    o = code(nx, ny)
                    if c in "cRs" or c in ".f" and (near_chasm or o == "R"):
                        skirt(x, y, dx, dy)
                        continue
                    low = -0.1 if o == "c" else 0.6 if o == "R" else 0.0 if o == "s" else level(nx, ny)
                    if o in ".fs" and self.depth[ny * SQ : ny * SQ + SQ, nx * SQ : nx * SQ + SQ].max() > 0:
                        low = BED
                    if low >= top - 1e-6 or (low == BED and top < 1.5 and near_chasm and top == level(nx, ny)):
                        continue
                    if c in "WG" and dy == 1 and o == "B":
                        y0 = y1 = y + 1
                        while code(x, y1 + 1) == "B":
                            y1 += 1
                        art = lambda k, y0=y0, y1=1 if y1 == 2 and c == "W" else y1: (x, min(y0 + int(k), y1))  # row 2 has the pillars' heads drawn on it
                    elif c in ".fsB" and low < 0:
                        if near_chasm:
                            continue  # the ground slope already reaches the bed
                        art = rock
                    else:
                        art = rock if c == "R" else brick
                    side(x, y, dx, dy, top, low, art)
        self._pillars(out)
        self._outside(floor_patch, skirt)
        return out

    def _arch(self, x, quad):
        """The arched head of the gate, leaning back over the door, as wide as its square."""
        t = lambda u, v: self.uv(x + 0.01 + 0.98 * u, v, False)
        a, b, c = (WALL, 1.0), (GATE, 0.72), (GATE, 0.3)
        quad((x, b[0], b[1]), (x, a[0], a[1]), (x + 1, a[0], a[1]), (x + 1, b[0], b[1]), (0, .3, .95), t(0, .02), t(0, .98), t(1, .98), t(1, .02))
        quad((x, c[0], c[1]), (x, b[0], b[1]), (x + 1, b[0], b[1]), (x + 1, c[0], c[1]), (0, 1, 0), t(0, .02), t(0, .08), t(1, .08), t(1, .02))
        quad((x + 1, c[0], c[1]), (x + 1, WALL, c[1]), (x, WALL, c[1]), (x, c[0], c[1]), (0, 0, -1), t(0, .02), t(0, .08), t(1, .08), t(1, .02))
        for X, d in ((7, -1), (9, 1)):
            if X == x + (d > 0):
                p = [(X, *c), (X, WALL, c[1]), (X, *a), (X, *b)]
                p = p if d < 0 else p[::-1]
                quad(*p, (d, 0, 0), *[self.uv(5.4, 0.5, False)] * 4)

    def kind(self, x, y):
        """Like code, but past the map's edge it says what is laid out there."""
        return code(x, y) if 0 <= x < W and 0 <= y < H else "c" if y < 8 else "."

    def at(self, x, y, u, v):
        return self.height(x, y, u, v) if 0 <= x < W and 0 <= y < H else self.far(x + u, y + v)

    def far(self, x, z):
        """The ground past the map's edge."""
        if z < 7.75:
            return cliff(x, z)
        if -6 < x <= 0 and 0 <= z < H:                    # let the chasm run on a little way west
            d = self.depth[min(int(z * SQ), H * SQ - 1), 0] * np.clip((x + 5) / 2.5, 0, 1)
            return BED * d * d * (3 - 2 * d)
        return 0.0

    def _pillars(self, out):
        """The two pillars, wrapped in their own art."""
        for px0, cx in ((129, 5.84), (233, 10.18)):
            cz, r, top, n = 4.35, 0.44, FLOOR + 2.45, 20
            uv = lambda a, t: self.uv((px0 + 1 + 20 * (0.5 + 0.5 * np.sin(a))) / SQ, (68 + 48 * t) / SQ, False)
            for k in range(n):
                a0, a1 = 2 * np.pi * k / n, 2 * np.pi * (k + 1) / n
                p = lambda a, y, rr=r: (cx + rr * np.sin(a), y, cz + rr * np.cos(a))
                nn = lambda a: (np.sin(a), 0, np.cos(a))
                for a, t in ((a0, 0), (a0, 1), (a1, 1), (a0, 0), (a1, 1), (a1, 0)):
                    out.extend((*p(a, top if t == 0 else FLOOR), *nn(a), *uv(a, t)))
                cap = lambda q: self.uv((px0 + 11 + 8 * q[0]) / SQ, (63 + 3 * q[1]) / SQ, False)
                for q, w in (((cx, top, cz), (0, 0)), (p(a0, top), (np.sin(a0), np.cos(a0))), (p(a1, top), (np.sin(a1), np.cos(a1)))):
                    out.extend((*q, 0, 1, 0, *cap(w)))

    def _outside(self, patch, skirt):
        """Plain surroundings past the map edge so the view does not end in a void."""
        self.extra = []
        rng = np.random.RandomState(5)
        for y in range(-8, H + 12):
            for x in range(-14, W + 14):
                if 0 <= x < W and 0 <= y < H:
                    continue
                rocky = y < 8
                art = (lambda a, b, x=x, y=y: self.uv((a - x) * 0.96 + (x % 2) + 0.02, (b - y) * 0.96 + 1 + (y % 4) + 0.02, False)) if rocky else (lambda a, b: self.uv(8.1, 17.6))
                pit = -6 <= x < 0 and 11 <= y <= 20
                if pit and self.depth[y * SQ : y * SQ + SQ, 0].max() > 0:
                    art = lambda a, b, x=x, y=y: self.uv((a - x) * 0.9 + 0.05, b, True)
                patch(x, y, 8 if pit else 3 if rocky else 1, lambda u, v, x=x, y=y: self.far(x + u, y + v), art)
                for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    if 0 <= x + dx < W and 0 <= y + dy < H:
                        skirt(x, y, dx, dy)
                if not rocky and rng.rand() < 0.8 and not (pit and self.depth[y * SQ : y * SQ + SQ, 0].max() > 0):
                    self.extra.append((x + rng.rand(), y + 0.3 + 0.6 * rng.rand()))
