"""Staircases. The game draws one as a flat picture on a single square: silver steps for a way up, steps in a black hole for
a way down. Here the way up is a flight of steps that climbs through the wall to a landing with a doorway on the floor
above, and the way down is a shaft with steps leading into the dark. Which square is which comes from the map's pictures.
"""
import numpy as np

UP = ({0x29: 1, 0x116: -1}, {0x10: 1, 0xC6: -1})       # maps 0-17, maps from 18 on: picture, and the side it climbs to
DOWN = ({0x5C: 1, 0x7B: -1}, {0x1C: 1, 0x6F: -1})
MORE = {26: {0x5: 1}, 31: {0x2B2: -1}}
TURNED = {0: {(18, 11): False}}                         # behind Guardiana's throne: the user has it go down (the game's own data leads to the king's bedroom)
NONE = (12, *range(18, 26), 27, 39, 40, 41, 42, 43)                     # there these pictures are something else
STEPS, CUT, DOOR = 9, 0.4, 1.12                         # steps to a flight; how far it runs into the wall; height of the doorway
E, W, N = (1, 0), (-1, 0), (0, -1)


def find(number, n, walk):
    """-> {(x, y): (is it a way up, side the picture climbs to)}"""
    if number in NONE:
        return {}
    s = number >= 18
    up, down = {**UP[s], **MORE.get(number, {})}, DOWN[s]
    other = TURNED.get(number, {})
    return {(int(x), int(y)): (other.get((int(x), int(y)), int(n[y, x]) in up), up.get(int(n[y, x])) or down[int(n[y, x])]) for y, x in np.argwhere(np.isin(n, [*up, *down]) & walk)}


def direction(up, side, wall, solid, front):
    """Where a flight leads: into the wall beside it, or else into the one behind it. wall, solid: what is there, per direction."""
    art = E if side > 0 else W
    other = W if side > 0 else E
    for d in (art, other):
        if wall[d]:
            return d
    if up and (front or wall[N]):
        return N
    for d in (art, other):
        if solid[d]:
            return d
    return art if up else other                           # the drawn hole goes down the other way


def carve(mesh, lo, hi):
    """Takes everything inside a box out of a heap of triangles."""
    t = mesh.reshape(-1, 3, 8)
    p = t[:, :, :3]
    near = ((p.max(1) >= lo) & (p.min(1) <= hi)).all(1)
    keep, todo = [t[~near]], list(t[near])
    for ax in range(3):
        for bound, sign in ((lo[ax], 1), (hi[ax], -1)):
            rest = []
            for poly in todo:
                d = (poly[:, ax] - bound) * sign
                inside, outside = [], []
                for i in range(len(poly)):
                    a, b, da, db = poly[i], poly[(i + 1) % len(poly)], d[i], d[(i + 1) % len(poly)]
                    if da >= -1e-5:
                        inside.append(a)
                    if da <= 1e-5:
                        outside.append(a)
                    if da * db < 0 and min(abs(da), abs(db)) > 1e-5:
                        c = a + (b - a) * (da / (da - db))
                        inside.append(c)
                        outside.append(c)
                if len(outside) > 2 and (d < -1e-5).any():
                    keep.append(np.array([(outside[0], outside[i], outside[i + 1]) for i in range(1, len(outside) - 1)], np.float32))
                if len(inside) > 2 and (d > -1e-5).all() | (d > 1e-5).any():
                    rest.append(np.array(inside))
            todo = rest
    return np.concatenate(keep).reshape(-1, 8).astype(np.float32)


class Flight:
    """One staircase on square (x, y)."""

    def __init__(self, x, y, up, d, high, floor=0.0):
        self.floor = floor                                # how high the floor lies that it starts from
        self.x, self.y, self.up, self.d, self.high = x, y, up, d, high
        self.run = 1 + CUT if up else 1.7                 # the way down goes on below the wall

    def middle(self):
        """How high someone in the middle of the square stands."""
        k = np.ceil(0.5 / self.run * STEPS) / STEPS
        return self.floor + float(k * self.high if self.up else -k * self.high)

    def at(self, u, v):
        """A place u along the flight and v across it, both in squares."""
        x, y, d = self.x, self.y, self.d
        return (x + u, y + v) if d == E else (x + 1 - u, y + v) if d == W else (x + v, y + 1 - u)

    def build(self, q, mesh):
        """q: the Place. Returns its mesh with the staircase in it."""
        out, H = [], self.high
        w = 2.0 * q.w
        art = q.art_now[self.y * 24 : self.y * 24 + 24, self.x * 24 : self.x * 24 + 24]
        def dot(*colours):                                # a spot of plain colour in the staircase's own picture
            for c in colours:
                at = np.argwhere(art == c)
                if len(at):
                    return self.x + (at[0][1] + 0.5) / 24, self.y + (at[0][0] + 0.5) / 24
            return w + 0.5, 10.5
        grey, white, black = dot(7, 8), dot(1, 7), dot(0, 14)

        def quad(p, n, t, flag=1.0):
            """p: four corners; t: a spot of colour, or (picture column, row) of its top left corner with its size taken from the quad."""
            p = np.array(p, float) + (0, self.floor, 0)
            if len(t) == 2:
                uv = np.tile(q.uv(np.float32(t[0]), np.float32(t[1])), (4, 1))
            else:
                across, down = min(1.0, np.linalg.norm(p[3] - p[0])), np.linalg.norm(p[1] - p[0])
                X, Y = t[0], t[1]
                uv = np.array([q.uv(np.float32(X + a), np.float32(Y + b)) for a, b in ((.02, .01), (.02, down), (max(.04, across - .02), down), (max(.04, across - .02), .01))])
            for tri in ((0, 1, 2), (0, 2, 3)):
                out.extend((*p[i], *np.multiply(n, flag), *uv[i]) for i in tri)

        def flat(u0, u1, v0, v1, h, t, flag=1.0):
            c = [self.at(u, v) for u, v in ((u0, v0), (u0, v1), (u1, v1), (u1, v0))]
            quad([(x, h, z) for x, z in c], (0, 1, 0), t, flag)

        def upright(a, b, y0, y1, n, t, flag=1.0):
            quad([(a[0], y1, a[1]), (a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1])], n, t, flag)
        dx, dz = self.d
        brick, k = (w, 8.0, 0), STEPS
        if self.up:
            (xa, za), (xb, zb) = self.at(1 - 0.004, 0), self.at(self.run, 1)
            mesh = carve(mesh, np.array([min(xa, xb), self.floor + 0.02, min(za, zb)]), np.array([max(xa, xb), self.floor + 9.0, max(za, zb)]))
            for i in range(k):
                u0, u1, h0, h1 = i / k * self.run, (i + 1) / k * self.run, i / k * H, (i + 1) / k * H
                flat(u0, u1, 0, 1, h1, grey)
                upright(self.at(u0, 0), self.at(u0, 1), h0, h1 - 0.05, (-dx, 0, -dz), grey)
                upright(self.at(u0 - .004, 0), self.at(u0 - .004, 1), h1 - 0.05, h1 + 0.004, (-dx, 0, -dz), white)
                for v, s in ((0, -1), (1, 1)):            # the flight's own sides, in the room; the wall's, inside the wall
                    n = (abs(dz) * s, 0, abs(dx) * s)
                    if u0 < 1.1:                          # a little way into the wall, whose front is not quite at the edge of the square
                        upright(self.at(u0, v), self.at(min(u1, 1.1), v), 0, h1, n, brick)
                    if u1 > 1:
                        upright(self.at(max(u0, 1), v), self.at(u1, v), h1, H, np.negative(n), brick)
            # the floor above, and the doorway on it, which always faces the front
            top = self.run
            if getattr(self, "bare", False):
                return np.concatenate([mesh, np.array(out, np.float32)])
            if self.d != N:
                flat(top, 2, -0.02, 1, H + 0.012, (w, 14.0, 0))
                upright(self.at(top, 0), self.at(2, 0), 0, H, (0, 0, -1 if self.d == E else 1), brick)
                upright(self.at(top, 1), self.at(2, 1), 0, H, (0, 0, 1 if self.d == E else -1), brick)
                upright(self.at(2, 0), self.at(2, 1), 0, H, (dx, 0, 0), brick)
            self.portal(quad, top if self.d == N else 1.72, H, black, grey, (w, 8.0, 0))
        else:
            f = 0.6                                       # tells the shader that this is no sea bed
            for i in range(k):
                u0, u1, h0, h1 = i / k * self.run, min((i + 1) / k * self.run, 1.0), -i / k * H, -(i + 1) / k * H
                if u0 >= 1:
                    break
                flat(u0, u1, 0, 1, h1, grey, f)
                upright(self.at(u0, 0), self.at(u0, 1), h1, h0, (dx, 0, dz), black, f)
                flat(u1 - 0.035, u1, 0, 1, h1 + .004, white, f)
            for a, b, n in (((0, 0), (1, 0), (0, 0, 1)), ((0, 1), (1, 1), (0, 0, -1)), ((1, 0), (1, 1), (-dx, 0, -dz))):
                upright(self.at(*a), self.at(*b), -H, 0, n, brick, f)
            upright(self.at(0.99, 0.03), self.at(0.99, 0.97), -H, -0.12, (-dx, 0, -dz), black, f)
        return np.concatenate([mesh, np.array(out, np.float32)])

    def portal(self, face, u, H, black, grey, brick):
        """A piece of the upper floor's wall with an open doorway in it. It stands across the flight, u squares along it, and faces those who come up."""
        dx, dz = self.d
        x0, x1, z = 0.0, 1.0, 0.0

        def quad(p, n, t):                                # p: across the flight, height, towards those who come up
            q = [self.at(u - c, a) for a, _, c in p]
            face([(x, b, y) for (x, y), (_, b, _) in zip(q, p)], (abs(dz) * n[0] - dx * n[2], n[1], abs(dx) * n[0] - dz * n[2]), t)
        deep, y1, e = 0.3, H + DOOR + 0.16, 0.12
        wall = lambda a, b, lo, hi: quad([(a, hi, z), (a, lo, z), (b, lo, z), (b, hi, z)], (0, 0, 1), brick)
        a, b, top = x0 + e, x1 - e, H + DOOR
        wall(x0, a, H, y1)
        wall(b, x1, H, y1)
        wall(a, b, top, y1)
        back = z - deep
        quad([(a, top, back + .02), (a, H, back + .02), (b, H, back + .02), (b, top, back + .02)], (0, 0, 1), black)
        for x, n in ((a, 1), (b, -1)):
            quad([(x, top, back), (x, H, back), (x, H, z), (x, top, z)], (n, 0, 0), grey)
        for x, n in ((x0, -1), (x1, 1)):
            quad([(x, y1, back), (x, H, back), (x, H, z), (x, y1, z)], (n, 0, 0), brick)
        quad([(x0, y1, back), (x0, H, back), (x1, H, back), (x1, y1, back)], (0, 0, -1), brick)
        quad([(x0, y1, back), (x0, y1, z), (x1, y1, z), (x1, y1, back)], (0, 1, 0), grey)
