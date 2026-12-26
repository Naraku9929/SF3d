"""The overworld in 3D: seven maps of the game drawn as one land (see overland.py).

The art and the kind of ground on every square (mountain, hill, forest, water ...) are the game's own; the map being
played comes from its memory. The game holds no heights: how tall each kind of ground is, and the shape of the
buildings, is chosen here and only decides how things look, never where Max is.
"""
import threading
import time
import numpy as np
import castle
import gl
import palisade
from overland import AT, BOXES, CUTS, FOREST, GRASS, HILL, MOUNTAIN, PLAIN, NX, NY, SEA, STEP, X0, Y0, Overland
from scene import FS_SPRITE, VS_SPRITE, Scene
from sf1state import draw_words, unpack_tiles
from townscene import CELL, COMMON, FS_RIPPLE, FS_TOWN, VS, Part, TownScene
from townview import BED, WATER, GROUND, PAD, SQ, TREE, WATERY, Place, grow, quads, soften
from water import Ripples

I = np.s_[PAD:-PAD, PAD:-PAD]
LONE = 15, 15                                     # a square of map 18 with a single tree on it


class Tract(Place):
    """One tile of the land, 32 x 32 squares, with the ground around it known, so that tiles meet without a seam."""

    def __init__(self, land, i, j):
        self.number, self.at = 18, (X0 + i * STEP, Y0 + j * STEP)
        self.h = self.w = STEP
        self.H = self.W = STEP + 2 * PAD
        t, img = land.window(i * STEP - PAD, j * STEP - PAD, self.W, self.H)
        self.stakes, self.stake_art = palisade.here(land, self), palisade.wood(land)
        for _, (x, y) in self.stakes:                     # they stand on level grass
            t[y + PAD, x + PAD] = PLAIN
        self.img = img[PAD * SQ : -PAD * SQ, PAD * SQ : -PAD * SQ]
        self.sx, self.sy = np.meshgrid(np.clip(np.arange(self.W) - PAD, 0, self.w - 1), np.clip(np.arange(self.H) - PAD, 0, self.h - 1))
        self.own = np.zeros((self.H, self.W), bool)
        self.own[I] = True
        self.inside, self.joined = np.ones((self.H, self.W), bool), False
        sq = lambda m: m.reshape(self.H, SQ, self.W, SQ).mean((1, 3))
        big = lambda m: np.repeat(np.repeat(m, SQ, 0), SQ, 1)
        blue = np.isin(img, (9, 10))
        wet_part = sq(blue)
        t = np.where((t == 0) & (wet_part > 0.4), SEA, t)
        self.grass = int(np.bincount(land.art[2].ravel()).argmax())
        slate = sq(np.isin(img, (12, 13))) > 0.25
        kind = np.full(t.shape, GROUND)
        kind[t == FOREST], kind[t == SEA] = TREE, WATERY
        self.terrain, self.kind, self.base_kind = t[I], kind, kind[I]
        self.built, self.lift, self.steps = np.zeros((self.H, self.W), bool), np.zeros((self.H, self.W), np.float32), ()
        # water, from the blue pixels of water squares (foam and small rocks belong to it)
        high = np.isin(t, (MOUNTAIN, 9))
        wet = blue & big(np.isin(t, (SEA, MOUNTAIN)) | (wet_part > 0.1))
        full = big((t == SEA) & (wet_part > 0.6))
        self.wet = (soften(wet, 2) > 0.45) | full & (soften(wet, 5) > 0.5)
        small = self.wet.reshape(self.H * 4, 6, self.W * 4, 6).mean((1, 3))
        self.bank = np.clip((soften(small, 1) - 0.35) / 0.5, 0, 1)
        self.low = np.zeros((self.H, self.W), np.float32)
        # high ground at quarter squares: deeper inside a range means higher
        E = lambda m: np.repeat(np.repeat(m, 4, 0), 4, 1)
        dry = self.bank < 0.05
        peak, hill, crag, wall = E(high & slate), E(t == HILL), E(high & ~slate), E((t == 0) & (sq(np.isin(img, (12, 13, 11, 1))) > 0.3))

        def inside(m, most):
            p = np.pad(m & dry, 1, "edge")
            c = p[:-1, :-1] & p[1:, :-1] & p[:-1, 1:] & p[1:, 1:]
            d, q = np.zeros(c.shape, np.float32), c
            for k in range(most):
                d += q
                n = np.pad(q, 1, "edge")
                q = n[1:-1, 1:-1] & n[:-2, 1:-1] & n[2:, 1:-1] & n[1:-1, :-2] & n[1:-1, 2:]
                if k % 2:  # every other step also from the corners, so slopes come out round
                    q = q & n[:-2, :-2] & n[2:, 2:] & n[:-2, 2:] & n[2:, :-2]
            return d
        Y, X = np.mgrid[0 : self.H * 4 + 1, 0 : self.W * 4 + 1] / 4.0
        X, Y = X + self.at[0], Y + self.at[1]     # bumps are placed by the land, not by the tile
        bumps = 0.5 + 0.28 * np.sin(X * 4.4 + Y * 1.3) * np.sin(Y * 5.0 - X * 0.8) + 0.18 * np.sin(X * 7.3 - Y * 6.1)
        foot = np.minimum(inside(peak | hill | crag, 3), 3) / 3
        d = inside(peak, 16)
        rise = foot * (0.16 + 0.34 * bumps) + d * 0.27 + np.minimum(d, 4) / 4 * (0.30 * np.sin(X * 2.6 + Y * 1.1) + 0.16 * np.sin(X * 5.3 - Y * 3.7))
        self.rise = np.maximum(rise, np.minimum(inside(wall, 1), 1) * 0.45).clip(0).astype(np.float32)
        # trees: four on every forest square, cut out of the lone tree
        x, y = LONE
        art = land.pics[18][y * SQ : (y + 1) * SQ, x * SQ : (x + 1) * SQ]
        self.tree_index, self.tree_mask = art, cut_out(art)
        self.trees = []
        for y, x in np.argwhere(self.base_kind == TREE):
            j = np.random.RandomState((x + self.at[0]) * 977 + (y + self.at[1]) * 131 + 90000).uniform(-0.06, 0.06, 8)
            self.trees += [(x + a + j[k], y + b + j[k + 4]) for k, (a, b) in enumerate(((0.75, 0.22), (0.27, 0.45), (0.75, 0.70), (0.27, 0.93)))]
        here = lambda k, x, y: (AT[k][0] + x - self.at[0], AT[k][1] + y - self.at[1])
        ours = lambda q: 0 <= q[0] < STEP and 0 <= q[1] < STEP
        self.boxes = [here(*b[:3]) + b[3:] + (b[:3] == (18, 30, 24),) for b in BOXES if ours(here(*b[:3]))]
        self.cuts = [here(*c[:3]) + c[3:] for c in CUTS if ours(here(*c[:3]))]
        self.taken = [(*here(*b[:3]), b[3]) for b in BOXES + CUTS]    # also what stands on the next tile and reaches over to this one
        k, x, y = castle.DRAWN
        self.fort = land.pics[k][y * SQ : (y + 2) * SQ, x * SQ : (x + 2) * SQ]
        self.meadow = np.tile(land.art[2], (self.h, self.w))
        self._mesh(None)
        self.picture = self.texture(self.img, land.pal)

    def uv(self, X, Y):
        """The picture is as wide as two tiles and the castle's own drawing, which may lie across the edge of a tile."""
        return np.stack([X / (2 * self.w + 2), Y / self.h], -1)

    def _nodes(self):
        z = np.zeros((self.H + 1, self.W + 1), np.float32)
        return z, z

    def _walls(self, foot):
        return []

    def _boxes(self, foot):
        """The castles, the small forts and the cabin: the lower part of the drawing is the front, the upper part the top."""
        out = palisade.build(self, self.stakes, lambda q: 0 <= q[0] < STEP and 0 <= q[1] < STEP, (2 * self.w, 2))
        for x, y, n, split, high, deep, cabin in self.boxes:
            if n == 2:
                out += castle.build(self, x, y)
                continue
            e = 0.03
            x0, x1, z1 = x + e, x + n - e, y + n - 0.12
            z0, a, b, c = z1 - deep, y + e, y + split / SQ, y + n - e
            at = lambda px, py: self.uv(np.float32(px), np.float32(py))
            face = lambda p, t: out.append(self._facing(np.array([p], np.float32), np.array([[at(*q) for q in t]], np.float32)))
            xm = (x0 + x1) / 2
            if cabin:  # a pitched roof over a log front
                x0, x1, b, xm = x + 0.2, x + 0.82, y + 13 / SQ, x + 0.51
                top, eave = high + 0.38, high - 0.12
                face([(x0, eave, z1), (x0, 0, z1), (x1, 0, z1), (x1, eave, z1)], [(x0, b), (x0, y + .84), (x1, y + .84), (x1, b)])
                face([(xm - .005, top, z1), (x0, eave, z1), (x1, eave, z1), (xm + .005, top, z1)], [(xm, y + .05), (x0, b), (x1, b), (xm, y + .05)])
                red = [(x + .42, y + .30), (x + .42, y + .34), (x + .56, y + .34), (x + .56, y + .30)]
                face([(xm, top, z0), (x0 - .06, eave - .05, z0), (x0 - .06, eave - .05, z1 + .06), (xm, top, z1 + .06)], red)
                face([(xm, top, z1 + .06), (x1 + .06, eave - .05, z1 + .06), (x1 + .06, eave - .05, z0), (xm, top, z0)], red)
                log = [(x + .22, y + .58), (x + .22, y + .8), (x + .36, y + .8), (x + .36, y + .58)]
                h = eave
            else:
                face([(x0, high, z0), (x0, high, z1), (x1, high, z1), (x1, high, z0)], [(x0, a), (x0, b), (x1, b), (x1, a)])
                face([(x0, high, z1), (x0, 0, z1), (x1, 0, z1), (x1, high, z1)], [(x0, b), (x0, c), (x1, c), (x1, b)])
                s = 9 / SQ
                log, h = [(x0, b + .02), (x0, c - .06), (x0 + s, c - .06), (x0 + s, b + .02)], high
            face([(x0, h, z0), (x0, 0, z0), (x0, 0, z1), (x0, h, z1)], log)
            face([(x1, h, z1), (x1, 0, z1), (x1, 0, z0), (x1, h, z0)], log)
            face([(x1, h, z0), (x1, 0, z0), (x0, 0, z0), (x0, h, z0)], log)
        return out

    def texture(self, img, pal):
        """As drawn | ground with water and buildings taken out | the castle. Under the trees lies the forest as drawn: dark, with the game's edges."""
        K = lambda m: np.repeat(np.repeat(m, SQ, 0), SQ, 1)
        right = img.copy()
        gone = np.zeros(img.shape, bool)
        for x, y, n in self.taken:
            gone[max(0, y * SQ) : max(0, (y + n) * SQ), max(0, x * SQ) : max(0, (x + n) * SQ)] = True
        for q, (x, y) in self.stakes:
            l, a, r, d = palisade.TAKEN[q]
            gone[max(0, y * SQ + a) : max(0, y * SQ + d), max(0, x * SQ + l) : max(0, x * SQ + r)] = True
        gone |= self.wet[PAD * SQ : -PAD * SQ, PAD * SQ : -PAD * SQ] | K(self.terrain == SEA)
        right[gone] = self.meadow[gone]
        # banks: strips of blue left over beside the water
        left_over = np.isin(right, (9, 10))
        right[left_over] = self.meadow[left_over]
        extra = np.zeros((self.h * SQ, 2 * SQ), img.dtype)
        extra[: 2 * SQ] = self.fort
        extra[2 * SQ : 3 * SQ, :SQ] = self.stake_art
        return pal[np.concatenate([img, right, extra], 1)]

    # what the camera and the people need
    def ground(self, x, z):
        j, i = int(round((z + PAD) * 4)), int(round((x + PAD) * 4))
        if not (0 <= j < self.rise.shape[0] and 0 <= i < self.rise.shape[1]):
            return 0.0
        return float(self.rise[j, i])

    def stand(self, x, y):
        return self.ground(x + 0.5, y + 0.5)

    def hidden(self, x, y):
        return False


def cut_out(art):
    """The drawing on a square of meadow: everything the grass does not reach from the edges."""
    out = np.pad(np.isin(art, (5, 6)), 1, constant_values=True)
    seen = np.zeros_like(out)
    seen[0], seen[-1], seen[:, 0], seen[:, -1] = True, True, True, True
    for _ in range(art.shape[0] * 3):
        seen = grow(seen, 1) & out
    return ~seen[1:-1, 1:-1]


EDGE = 600         # how far the open sea goes on past the land, in squares
FS_RIPPLE_WIDE, FS_WORLD_WIDE, FS_SPRITE_WIDE = (
    s.replace("smoothstep(16.0,46.0,d)", "smoothstep(28.0,75.0,d*clear_)*0.85").replace("smoothstep(28.0,75.0,d)*0.85", "smoothstep(28.0,75.0,d*clear_)*0.85")
    .replace("uniform mat4 view_proj", "uniform float clear_; uniform mat4 view_proj", 1) for s in (FS_RIPPLE, FS_TOWN, FS_SPRITE))
FS_RIPPLE_WIDE = FS_RIPPLE_WIDE.replace("(1.0-smoothstep(0.9,1.0,max(q.x,q.y)))", "(1.0-smoothstep(0.55,1.0,max(q.x,q.y)))*clear_")
assert all(s.count("clear_") >= 2 for s in (FS_RIPPLE_WIDE, FS_WORLD_WIDE, FS_SPRITE_WIDE))
REACH = 52         # tiles this many squares away are drawn; more when the camera is pulled back
POOL = 56          # squares across the piece of water that is simulated, around whatever the camera looks at


class LandScene(TownScene):
    """Draws the overworld. Max's square comes from the same memory as a walker's in battle."""
    see_in, farthest = False, 150
    tree_size, tree_uv = (0.80, 0.85), (0.01, 0.01, 0.99, 0.95)

    def __init__(self, reader, towns):
        super().__init__(reader, towns)
        self.dist, self.pitch = 12.0, 50.0
        self.p_world, self.p_ripple, self.p_sprite = (gl.program(v, s) for v, s in ((VS, FS_WORLD_WIDE), (VS, FS_RIPPLE_WIDE), (VS_SPRITE, FS_SPRITE_WIDE)))
        self.land, self.tiles, self.map, self.loaded = Overland(self.atlas), {}, None, None
        self.made, self.edition, self.look_at = {}, 0, (20.0, 10.0)
        self.thread, self.news = None, []
        self.m_sea, self.m_deep, self.t_deep, self.t_full = gl.Mesh((3, 3, 2)), gl.Mesh((3, 3, 2)), gl.Texture(), gl.Texture()
        x0, z0, x1, z1 = X0, Y0, X0 + NX * STEP, Y0 + NY * STEP
        ring = [(x0 - EDGE, z0 - EDGE, x1 + EDGE, z0), (x0 - EDGE, z1, x1 + EDGE, z1 + EDGE), (x0 - EDGE, z0, x0, z1), (x1, z0, x1 + EDGE, z1)]
        for m, y in ((self.m_sea, WATER), (self.m_deep, BED)):
            m.set([(x, y, z, 0, 1, 0, 0.5, 0.5) for a, b, c, d in ring for x, z in ((a, b), (a, d), (c, d), (a, b), (c, d), (c, b))])
        self.t_full.set(np.full((1, 1, 1), 255, np.uint8))
        self.t_wave, self.pool, self.corner, self.t_cuts = gl.Texture(smooth=True), None, None, {}

    # -- per emulated frame ----------------------------------------------------
    def update(self, bt):
        rd = self.rd
        tiles, words = unpack_tiles(bt.vram), rd.map_tiles(bt)
        base, now = rd.palettes("PALETTE_1_BASE"), rd.palettes("PALETTE_1_CURRENT")
        self.fade = float(min(1, now[:16].astype(int).sum() / max(1, base[:16].astype(int).sum())))
        if self.map is None:
            self.t_deep.set(self.land.pal[self.land.art[2]].mean((0, 1)).astype(np.uint8)[None, None])
        k = rd.b("byte_FFF807")
        key = k, (words & 0x1FFF).tobytes()  # without the palette bits, which mark the squares a unit can reach
        if key != self.loaded:
            # the sea moves by changing its tiles; one still picture is enough, the water here is simulated
            changed = self.land.live(k, draw_words(words, tiles) & 15, bt.terrain)
            self.edition += len(changed) > 0
            if changed:
                self.news.append((k, draw_words(words, tiles) & 15, bt.terrain))
            for q in changed:
                self.tiles.pop(q, None)
                self.made.pop(q, None)
            if k != self.map:
                self.shown = {}
            self.loaded, self.map, self.reach = key, k, None
            self.base = np.array([AT[k][0], 0, AT[k][1]], float)
        self.bt = bt
        bt.units = [u for u in bt.units if 0 <= u.x < bt.width and 0 <= u.y < bt.height]
        x, y = np.array(bt.cursor) + self.base[[0, 2]]
        self.near((x, y), 26)
        self.world = self.part.place
        self.flash(bt, words, (k, self.edition))
        Scene._units(self, bt, tiles, np.concatenate([base[:32], base[32:]]))
        Scene._hud(self, bt, tiles, now)

    def stand(self, x, y):
        """The land is drawn in tiles, each with squares of its own: look the height up where the square lies in the whole land."""
        return self.ground(x + 0.5 + self.base[0], y + 0.5 + self.base[2])

    def tend(self):
        """Has a helper process work out the tiles, nearest first; without one a thread does it, once they are needed."""
        if not self.crew:
            if self.thread is None and self.map is not None:
                self.thread = threading.Thread(target=self.prepare, daemon=True)
                self.thread.start()
            return
        h = self.crew[0]
        got = h.take()
        if got and got[1] is not None and got[0][1][2] == self.edition:
            self.made.setdefault(got[0][1][:2], got[1])
        if h.dead:
            self.crew = []
        elif not h.busy:
            q = self.nearest()
            if q:
                h.give("tile", (*q, self.edition), *q, self.news)
                self.news = []

    def nearest(self):
        left = [(i, j) for i in range(NX) for j in range(NY) if (i, j) not in self.made]
        x, y = self.look_at
        return min(left, key=lambda q: np.hypot(X0 + (q[0] + 0.5) * STEP - x, Y0 + (q[1] + 0.5) * STEP - y)) if left else None

    def prepare(self):
        """Works out all the tiles in the background, nearest first, while the game is already running."""
        while True:
            q = self.nearest()
            if q is None:
                time.sleep(0.5)
                continue
            edition = self.edition
            tract = Tract(self.land, *q)
            if edition == self.edition:           # else the game's map changed meanwhile: do it again
                self.made[q] = tract
            time.sleep(0.03)

    def tile(self, i, j):
        if (i, j) not in self.tiles:
            p = self.made.get((i, j)) or Tract(self.land, i, j)
            self.made[i, j] = p
            q = Part(p, p.at, moving=False)
            q.fill(p.picture, p.tree_picture(self.land.pal), [(x, p.ground(x, z) - 0.03, z) for x, z in p.trees])
            q.cuts = []
            for x, y, n in p.cuts:
                art = p.img[y * SQ : (y + n) * SQ, x * SQ : (x + n) * SQ]
                t = gl.Texture()
                t.set(np.dstack([self.land.pal[art], cut_out(art) * np.uint8(255)]))
                spot = np.array([x + n / 2 + p.at[0], p.ground(x + n / 2, y + n - 0.2) - 0.02, y + n - 0.2 + p.at[1]])
                q.cuts.append((t, gl.Mesh((3, 3, 2)), spot, n))
            q.sun_cuts = [gl.Mesh((3, 3, 2)) for _ in q.cuts]
            p.picture = p.img = None              # kept on the graphics card from here on
            self.tiles[i, j] = q
        return self.tiles[i, j]

    def near(self, at, reach, most=99):
        """Chooses the tiles to draw. Those that are not prepared yet are left out for now, unless there is no limit."""
        self.look_at = tuple(at)
        want = []
        for j in range(NY):
            for i in range(NX):
                x, y = X0 + i * STEP, Y0 + j * STEP
                d = np.hypot(max(x - at[0], 0, at[0] - x - STEP), max(y - at[1], 0, at[1] - y - STEP))
                if d < reach:
                    want.append((d, i, j))
        now = []
        for d, i, j in sorted(want):
            if (i, j) not in self.tiles:
                if most <= 0 or most < 99 and (i, j) not in self.made:
                    continue
                most -= 1
            now.append(self.tile(i, j))
        if now:
            self.now, self.part = now, now[0]

    def rest(self):
        """What the camera looks at: Max on a walk, whoever is at the cursor in battle."""
        return super().rest() if len(self.bt.units) == 1 else Scene.rest(self) + (0, 0.3, 0)

    def glides(self):
        return len(self.bt.units) > 1

    def snap(self):
        self.focus = np.array(self.rest(), float)

    # -- drawing -------------------------------------------------------------------
    def draw(self, size, dt, fbo=0):
        self.near(self.focus[[0, 2]], max(REACH, self.dist * 1.6), 1)
        clear = min(1.0, 22.0 / max(self.dist, 1e-3))
        for p in (self.p_world, self.p_ripple, self.p_sprite):
            p.use(clear_=clear)
        if self.water:
            self.swell(dt)
        super().draw(size, dt, fbo)

    def swell(self, dt):
        """One piece of moving water that follows the camera across the tiles."""
        c = np.floor(self.focus[[0, 2]] / 8 + 0.5).astype(int) * 8 - POOL // 2
        if self.pool is None or (c != self.corner).any() or self.pool.tiles != len(self.now):
            mask = np.zeros((POOL * CELL, POOL * CELL), bool)
            for q in self.now:
                x, y = np.array(q.place.at) - c
                a0, b0, a1, b1 = max(0, x), max(0, y), min(POOL, x + STEP), min(POOL, y + STEP)
                if a0 < a1 and b0 < b1:
                    part = q.place.bank[PAD * CELL : -PAD * CELL, PAD * CELL : -PAD * CELL] > 0.22
                    mask[b0 * CELL : b1 * CELL, a0 * CELL : a1 * CELL] = part[(b0 - y) * CELL : (b1 - y) * CELL, (a0 - x) * CELL : (a1 - x) * CELL]
            new = Ripples(mask, CELL)
            if self.pool is not None:
                dx, dy = (c - self.corner) * CELL
                n = POOL * CELL
                if abs(dx) < n and abs(dy) < n:
                    to = np.s_[max(0, -dy) : n - max(0, dy), max(0, -dx) : n - max(0, dx)]
                    of = np.s_[max(0, dy) : n - max(0, -dy), max(0, dx) : n - max(0, -dx)]
                    new.h[to], new.v[to] = self.pool.h[of] * new.m[to], self.pool.v[of] * new.m[to]
            new.tiles, self.pool, self.corner = len(self.now), new, c
        self.pool.step(dt)
        self.t_wave.set(self.pool.image())

    def draw_water(self, common):
        for q in self.now:
            if q.wet:
                self.p_ripple.use(**common, bed=2, wave=3, cells=(POOL * CELL, POOL * CELL), pool=(float(self.corner[0]), float(self.corner[1]), 1 / POOL, 1 / POOL))
                q.t_bed.bind(2)
                self.t_wave.bind(3)
                q.m_water.draw()
        self.t_full.bind(2)
        self.m_sea.draw()

    def cast(self, sun_right):
        super().cast(sun_right)
        for q in self.now:
            for (t, _, spot, n), m in zip(q.cuts, q.sun_cuts):
                m.set(self.billboard(spot, sun_right, n, n, (0.01, 0.01, 0.99, 0.99)))
                t.bind(0)
                m.draw()

    def scenery(self, common):
        super().scenery(common)
        self.p_world.use(water_on=1.0 if self.water else 0.0)
        self.t_deep.bind(0)
        self.m_deep.draw()
        self.p_sprite.use(lit=common["lit"])
        for q in self.now:
            for t, m, spot, n in q.cuts:
                m.set(self.billboard(spot, self.right, n, n, (0.01, 0.01, 0.99, 0.99)))
                t.bind(0)
                m.draw()

    def ready(self, bt):
        """False while the console is still loading the map's pictures into video memory."""
        if self.loaded is not None and self.loaded[0] == self.rd.b("byte_FFF807"):
            return True
        tiles, words = unpack_tiles(bt.vram), self.rd.map_tiles(bt) & 0x7FF
        return bool(tiles[np.unique(words)].reshape(-1, 64).any(1).mean() > 0.9)
