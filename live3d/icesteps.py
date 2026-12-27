"""The platforms of ice (map 42): below each edge three narrow ledges go down like steps, and below the last one the ice hangs over nothing.

The game draws a ledge as two strips of a third of a square: the dark riser with its white edge, and the light tread. At the sides of a platform one
sees the treads only, each with a white line along its outer edge. So everything here is made of thirds of squares: how many steps each of them lies
below its platform is counted on the drawing, from riser to riser and from white line to white line."""
from collections import deque

import numpy as np

import icerooms

NUMBER, DROP, STEPS, D = 42, .4, 3, 8
EDGE, VOID, BLACK = 1, -99.0, (0, 14)
TOPS = ((14, 11, 0), (34, 11, 0), (37, 13, 0))            # platforms with no floor of their own: a square, and how far below the highest they lie
GATE = (0x299, 0x2C4)                                     # the blocks of the golden gate behind it all
MID, FRONT, BACK, FOOT = (19, 32), 12, 9, 15              # its middle, and where that ends in front; where its wings stand; the row below it
WINGS, GOLD = (10, 42), 10                                # and a column of it with nothing before it
PODS = ((34, 9.667, 1.0), (14, 9.95, .34), (37, 11.95, .34))       # pods above those platforms, and their size; what they look like
POD, CAPS = (31, 16), ((19, 16), (31, 16))                # squares with nothing but the top of a pod
RISER, FACE, PLAIN, THIN, LONG = (21, 54), (18, 57), (18, 53), .38, 68     # squares that show a riser, and the ice below the last ledge, over three and a half squares; one of plain floor; how thick a path is; how many dots the ice hangs down


def read(pic):
    """What each third of a square shows: r riser, f hanging ice, < > treads with their edge at the left or right, t other ice, g gold and pink things, . nothing."""
    H, W = pic.shape[0] // D, pic.shape[1] // D
    c = pic.reshape(H, D, W, D).transpose(0, 2, 1, 3)
    part = lambda *v: np.isin(c, v).mean((2, 3))
    black = np.isin(c, BLACK)
    void = black.mean((2, 3)) > .8
    riser = (black[:, :, 7].mean(-1) >= .25) & (part(10, 11, 12) > .4) & (black.mean((2, 3)) < .25) & (np.isin(c[:, :, 0], (1, 2, 11)).mean(-1) > .9) & (part(1, 2) > .1)
    other = (part(8, 9, 13, 15) > .2) | (part(3, 5, 6) > .02)
    left, right = ((c[:, :, :, k] == EDGE).mean(-1) > .6 for k in (0, 7))
    out = np.full((H, W), "t")
    out[right], out[left] = ">", "<"
    out[~riser & (part(11) < .1)] = "f"
    out[riser], out[other], out[void] = "r", "g", "."
    return out


class Steps:
    def __init__(self, hills, place, walk, level, stairs, house):
        """walk, level, stairs: of each square, with its margin."""
        p, pic = hills.pad, hills.sheet
        self.pad, self.pic, self.hills, self.tips = p, pic, hills, {}
        self.sign = s = read(pic)
        h, w = s.shape
        inner = np.s_[p:-p, p:-p]
        big = lambda m: np.kron(m, np.ones((3, 3), m.dtype))
        rooms = np.zeros((h // 3, w // 3), bool)
        icerooms.mark(NUMBER, type("Town", (), {"a": hills.blocks}), rooms)
        tell = lambda *v: np.isin(s, v).reshape(h // 3, 3, w // 3, 3).sum((1, 3))
        number = hills.blocks & 0x3FF
        gold = (number >= GATE[0]) & (number < GATE[1])
        gold[FOOT:] = False
        s[(s == "g") & big(gold)] = "."
        off = gold & (tell("r", "<", ">") < 1)
        off[: FRONT, slice(*MID)] |= gold[: FRONT, slice(*MID)]
        for x, y in CAPS:
            off[y, x] = True
        air = off | (tell("f", ".") > 5) & ((hills.blocks & 0x8000) != 0)       # who flies gets there too
        open_ = (walk | stairs)[inner] & ~air
        part = open_ & ~off & ~rooms & ~hills.dark[inner] & (tell(".") > 0) & ~stairs[inner]     # with nothing at its edge
        mine = ~open_ & ~rooms & ~hills.dark[inner] & ~off & (tell("r", "<", ">", "f") >= 1)
        self.air = np.zeros(walk.shape, bool)
        self.air[inner] = hills.dark[inner] | rooms | off | part
        self.squares = np.zeros(walk.shape, bool)
        self.squares[inner] = mine | off
        self.part = part
        here = big(mine)
        floor = big((open_ | ~mine & ~off & ~rooms & ~hills.dark[inner]) & ~gold & ~stairs[inner] & np.isfinite(level[inner])) & (s != ".")
        high = np.where(floor, big(np.nan_to_num(level[inner])), np.nan)
        solid = here & np.isin(s, ("r", "t", "<", ">"))
        for y, x in np.argwhere(s[:-1] == "r"):           # the edge of a path has no step below it
            if s[y + 1, x] == ".":
                s[y, x], solid[y, x] = "f", False
        # count the steps, beginning at the platforms
        z, todo, self.odd = np.full((h, w), np.nan), deque(), []
        top = max(q[2] for q in hills.spec.floors)
        for x, y, below in TOPS:
            q = (y * 3 + 2, x * 3 + 1)
            if solid[q]:
                z[q] = top - below
                todo.append(q)
        for y, x in np.argwhere(solid):
            if y and s[y, x] == "r" and floor[y - 1, x]:
                z[y, x] = high[y - 1, x] - DROP
            elif s[y, x] == "<" and x + 1 < w and floor[y, x + 1]:
                z[y, x] = high[y, x + 1] - DROP
            elif s[y, x] == ">" and x and floor[y, x - 1]:
                z[y, x] = high[y, x - 1] - DROP
            else:
                continue
            todo.append((y, x))
        white = lambda y, x, k: (pic[y * D : y * D + D, x * D + k] == EDGE).mean() > .6
        while todo:
            y, x = todo.popleft()
            for v, u in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if not (0 <= v < h and 0 <= u < w and solid[v, u]):
                    continue
                if u == x:
                    go = -DROP if v > y and s[v, u] == "r" else DROP if v < y and s[y, x] == "r" else 0.0
                else:
                    a = min(x, u)
                    fall = DROP * (int(s[y, a] != "r" and white(y, a, 7)) - int(s[y, a + 1] != "r" and white(y, a + 1, 0)))     # the left one stands higher; a riser's own edge is that of the step above
                    go = -fall if u > x else fall
                if np.isnan(z[v, u]):
                    z[v, u] = z[y, x] + go
                    todo.append((v, u))
                elif abs(z[v, u] - z[y, x] - go) > .01:
                    self.odd.append((y, x, v, u))
        self.lost = np.argwhere(solid & np.isnan(z))
        # the ground of all thirds: nothing below hanging ice, unless there is a platform at its foot
        g = np.where(np.isfinite(z), z, np.where(floor, high, VOID))
        for y, x in np.argwhere(big(stairs[inner])):      # stairs, as high as they are there
            g[y, x] = float(hills.under(np.float64((x + .5) / 3), np.float64((y + .5) / 3)))
        self.foot, self.best = np.zeros((h, w), int), top
        hang = here & (s == "f")
        for y, x in np.argwhere(hang[:-1] & floor[1:]):
            a = y
            while a and hang[a, x]:
                a -= 1
            if g[a, x] > g[y + 1, x] + .1:                # and not only a platform that is drawn in front of it
                self.foot[a + 1 : y + 1, x], g[a + 1 : y + 1, x] = y + 1, g[y + 1, x]
        self.high, self.hang, self.top = g, hang, here & (np.isfinite(z) | (self.foot > 0)) | big(part) & floor
        self.mine = here | floor | big(stairs[inner])
        # the floor below hanging ice is plain, and has no edge there
        m = np.pad(self.foot > 0, 1)
        self.plain = floor & (m[2:, 1:-1] | m[:-2, 1:-1] | m[1:-1, 2:] | m[1:-1, :-2])
        # paths are thin: what no block of two by two squares covers
        full = (g > VOID).reshape(h // 3, 3, w // 3, 3).any((1, 3))
        two = full[:-1, :-1] & full[1:, :-1] & full[:-1, 1:] & full[1:, 1:]
        wide = np.zeros_like(full)
        for a in (0, 1):
            for b in (0, 1):
                wide[a : a + two.shape[0], b : b + two.shape[1]] |= two
        self.path = big(full & ~wide)

    def _ends(self, x0, y0):
        """How far down the ice hangs in each column of dots, from there on: it ends in points."""
        if (x0, y0) in self.tips:
            return self.tips[x0, y0]
        part = ~np.isin(self.pic[y0 : y0 + 24 * 5, x0 : x0 + D], BLACK)
        out = []
        for k in range(part.shape[1]):
            c = part[:, k]
            gap = np.nonzero(~(c | np.roll(c, -1) | np.roll(c, -2) | np.roll(c, -3)))[0]
            out.append(int(gap[0]) if len(gap) else len(c))
        self.tips[x0, y0] = out
        return out

    def build(self, place):
        from abbey import Faces
        kit, p, s, g = Faces(place), self.pad, self.sign, self.high
        h, w = s.shape
        own = lambda y, x: place.own[y // 3 + p, x // 3 + p]
        e, T, dim = 1 / 100, D / 24, .8
        def flat(y, x, v, u, up=0.0):
            a, b, z = x * T, y * T, g[y, x] + up
            c, d = u * T, v * T
            kit.face([(a, z, b), (a, z, b + T), (a + T, z, b + T), (a + T, z, b)], [(c + e, d + e), (c + e, d + T - e), (c + T - e, d + T - e), (c + T - e, d + e)], (0, 1, 0), dim)
        def wall(y, x, way, hi, lo):
            """The side of this third that points that way."""
            a, b = x * T, y * T
            p0, p1 = {(0, 1): ((a, b + T), (a + T, b + T)), (0, -1): ((a + T, b), (a, b)), (1, 0): ((a + T, b + T), (a + T, b)), (-1, 0): ((a, b), (a, b + T))}[way]
            to = (way[0], 0, way[1])
            put = lambda q0, q1, z0, z1, u0, u1, v0, v1: kit.face([(q0[0], z0, q0[1]), (q0[0], z1, q0[1]), (q1[0], z1, q1[1]), (q1[0], z0, q1[1])], [(u0, v0), (u0, v1), (u1, v1), (u1, v0)], to, dim)
            v, front = y + 1, way == (0, 1)
            along = (x if way[0] == 0 else y) % 3
            if lo <= VOID and self.path[y, x]:
                u, r = RISER[0] * 3 + along, RISER[1] * 3
                return put(p0, p1, hi, hi - THIN, u * T + e, u * T + T - e, r * T + .004, r * T + T - .004)
            if lo > VOID and place.hills.steps[y // 3 + p, x // 3 + p]:       # beside a stair
                u, r = PLAIN[0] * 3 + along, PLAIN[1] * 3
                hi = max(float(place.hills.under(np.float64((x + .5) * T), np.float64((y + k) * T))) for k in (.03, .97))
                return put(p0, p1, hi, lo, u * T + e, u * T + T - e, r * T + e, r * T + T - e)
            if lo > VOID and hi - lo < DROP * 1.6:        # one step
                u, r = (x, v) if front and v < h and s[v, x] == "r" else (RISER[0] * 3 + along, RISER[1] * 3)
                return put(p0, p1, hi, lo, u * T + e, u * T + T - e, r * T + .004, r * T + T - .004)
            if front and v < h and self.hang[v, x] and np.isin(s[v : v + 8, x], ("f", ".")).all():     # nothing else is drawn over it
                u, r = x, v
            else:
                u, r = FACE[0] * 3 + along, FACE[1] * 3
            if lo > VOID:                                 # down to a lower floor
                return put(p0, p1, hi, lo, u * T + e, u * T + T - e, r * T + e, r * T + min(hi - lo, 1.5) - e)
            ends, k = self._ends(u * D, r * D), 0
            if max(ends) < LONG / 4:
                u, r = FACE[0] * 3 + along, FACE[1] * 3
                ends = self._ends(u * D, r * D)
            long = LONG / 24 / max(ends)
            while k < D:
                n = k + 1
                while n < D and ends[n] == ends[k]:
                    n += 1
                q = lambda f: tuple(np.add(p0, np.subtract(p1, p0) * f / D))
                if ends[k]:
                    put(q(k), q(n), hi, hi - ends[k] * long, u * T + k / 24 + .004, u * T + n / 24 - .004, r * T + e, r * T + ends[k] / 24)
                k = n
        for y, x in np.argwhere(self.top):
            if not own(y, x):
                continue
            if s[y, x] == "r":
                flat(y, x, y + 1, x)
            elif self.foot[y, x]:
                flat(y, x, PLAIN[1] * 3 + y % 3, PLAIN[0] * 3 + x % 3)
            else:
                flat(y, x, y, x)
        for y, x in np.argwhere(self.plain):
            if own(y, x):
                flat(y, x, PLAIN[1] * 3 + y % 3, PLAIN[0] * 3 + x % 3, .012)
        for y, x in np.argwhere(self.mine & (g > VOID)):
            if not own(y, x):
                continue
            for way in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                v, u = y + way[1], x + way[0]
                low = g[v, u] if 0 <= v < h and 0 <= u < w else VOID
                if low < g[y, x] - .02:
                    if place.hills.steps[y // 3 + p, x // 3 + p] and low > VOID and (v // 3, u // 3) != (y // 3, x // 3) and place.hills.steps[v // 3 + p, u // 3 + p]:
                        continue                          # from one stair to the next
                    if place.hills.steps[y // 3 + p, x // 3 + p] and (v // 3, u // 3) == (y // 3, x // 3):
                        continue
                    wall(y, x, way, g[y, x], low)
        if place.own[FRONT + p, MID[0] + p]:
            self._gate(kit)
        return kit.done() + self._pods(place)

    def _gate(self, kit):
        """The golden gate: its middle lies level with the highest platform, and it goes down in front of it and at both sides."""
        e, dim, top = .02, .8, self.best
        for x in range(*MID):
            for y in range(BACK - 1, FRONT):
                kit.face([(x, top, y), (x, top, y + 1), (x + 1, top, y + 1), (x + 1, top, y)], [(x + e, y + e), (x + e, y + 1 - e), (x + 1 - e, y + 1 - e), (x + 1 - e, y + e)], (0, 1, 0), dim)
        def sheet(a, b, way, first):
            for j in range(first, FOOT):
                h = top - (j - first)
                kit.face([(a[0], h, a[1]), (a[0], h - 1, a[1]), (b[0], h - 1, b[1]), (b[0], h, b[1])], [(GOLD + e, j + e), (GOLD + e, j + 1 - e), (GOLD + 1 - e, j + 1 - e), (GOLD + 1 - e, j + e)], way, dim)
        for x in range(*WINGS):
            z = FRONT if MID[0] <= x < MID[1] else BACK
            sheet((x, z), (x + 1, z), (0, 0, 1), BACK)
        for z in range(BACK, FRONT):
            sheet((MID[0], z), (MID[0], z + 1), (-1, 0, 0), BACK)
            sheet((MID[1], z + 1), (MID[1], z), (1, 0, 0), BACK)

    def _pods(self, place):
        import rounds
        out = []
        for (x, y, size), (_, _, below) in zip(PODS, (TOPS[1], TOPS[0], TOPS[2])):
            if not place.own[int(y) + self.pad, x + self.pad]:
                continue
            v = rounds.build("caps42", *POD, lambda X, Y: place.uv(np.float32(X), np.float32(Y))).reshape(-1, 8)
            mid = np.float32([POD[0] + .5, 0, (v[:, 2].min() + v[:, 2].max()) / 2])
            v[:, :3] = (v[:, :3] - mid) * size + np.float32([x + .5, self.best - below, y + 1.75 if size == 1 else y + 1.4])
            v[:, 3:6] *= .8
            out.append(v)
        return out
