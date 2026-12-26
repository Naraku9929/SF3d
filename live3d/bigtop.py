"""The circus tent of Rindo (map 6): a round tent with a pointed roof, covered with the game's own picture of it.
The picture shows it from the front and above, so the roof's far side and the front of its wall are both there to use.
The heights are made up. All places are in squares of the map.

The map keeps the tent, its yard and its fence beside the town (STORE). When the story needs them the game copies them into the
clearing (sub_13248, at loc_13318). Only that copy is shown: before it, there is no tent."""
import numpy as np

NUMBER = 6
STORE, YARD = (43, 38, 53, 48), (21, 36, 31, 46)         # where the map keeps it, and where it is put up
AREA = (23, 38, 29, 44)                                  # left, top, right, bottom of the squares it is drawn on
TOP, EAVE, FOOT = (26.0, 39.42), 40.94, 41.85            # in the picture: its point, the middle of the eaves and of the foot
MIDDLE, WIDE, HIGH, PEAK = (26.0, 41.0), 2.95, 1.75, 3.7  # in the world: where it stands, its radius, its wall and its point


CLOTH_SQUARE = 24, 38, 0x398                              # one square of its picture


def up(blocks):
    """Has the game put the tent up? blocks: the numbers of the map's squares."""
    x, y, k = CLOTH_SQUARE
    return bool(blocks[y, x] == k)


def rails(shape):
    """The squares the fence is drawn on."""
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = YARD
    m[y0, x0:x1] = m[y0:y1 - 1, x0] = m[y0:y1 - 1, x1 - 1] = True
    return m


def fence(place):
    """The fence round the yard: posts and two rails, at the back and along both sides, as it is drawn."""
    out, (X0, Y0, X1, _) = [], YARD
    left, right, back = X0 + .5, X1 - .58, Y0 + .93
    post, rail = (X0 + 1.42, Y0 + .06, X0 + 1.64, Y0 + .80), ((X0 + 1.72, Y0 + .10, X0 + 2.40, Y0 + .30), (X0 + 1.72, Y0 + .47, X0 + 2.40, Y0 + .65))
    light = X0 + 1.52, Y0 + .06

    def box(x0, x1, y0, y1, z0, z1, pic, along):
        l, t, r, d = pic
        a, b, c, e = (l, t), (l, d), (r, d), (r, t)
        top = [light] * 4 if not along else [a, (l, (t + d) / 2), (r, (t + d) / 2), e]
        for p, q in (([(x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)], [a, b, c, e]), ([(x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (x0, y1, z0)], [a, b, c, e]),
                     ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], [a, b, c, e]), ([(x1, y1, z1), (x1, y0, z1), (x1, y0, z0), (x1, y1, z0)], [a, b, c, e]),
                     ([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], top if x1 - x0 > z1 - z0 or not along else [e, a, top[1], top[2]])):
            q = np.array([q], np.float32)
            out.append(place._facing(np.array([p], np.float32), place.uv(q[..., 0], q[..., 1])))
    row = np.linspace(left, right, 10)
    side = back + 4 / 3 * np.arange(7)
    for x, z in [(x, back) for x in row] + [(x, z) for x in (left, right) for z in side[1:]]:
        box(x - .09, x + .09, 0, .98, z - .09, z + .09, post, False)
    for (lo, hi), pic in zip(((.70, .84), (.34, .48)), rail):
        for a, b in zip(row, row[1:]):
            box(a + .09, b - .09, lo, hi, back - .035, back + .035, pic, True)
        for x in (left, right):
            for a, b in zip(side, side[1:]):
                box(x - .035, x + .035, lo, hi, a + .09, b - .09, pic, True)
    return out


def build(place):
    a = np.linspace(-np.pi, np.pi, 49)                    # 0 faces the front
    sn, cs = np.sin(a), np.cos(a)
    # the edge of the roof in the picture: a wide half in front, a higher one behind
    eave = np.stack([26.0 + 2.92 * sn, EAVE + np.where(cs > 0, 1.80, 2.74) * cs], -1)
    out = []

    def add(p, n, t):
        p, n = (np.asarray(v, np.float32).reshape(-1, 3) for v in (p, n))
        t = np.asarray(t, np.float32).reshape(-1, 2)
        out.append(np.concatenate([p, n, place.uv(t[:, 0], t[:, 1])], 1).astype(np.float32))
    ring = lambda r, h: np.stack([MIDDLE[0] + r * sn, np.full(len(a), h), MIDDLE[1] + r * cs], -1)

    def band(P, Q, n, S, T):
        i, j = slice(None, -1), slice(1, None)
        add(np.stack([P[i], Q[i], Q[j], P[i], Q[j], P[j]], 1), np.stack([n[i], n[i], n[j], n[i], n[j], n[j]], 1), np.stack([S[i], T[i], T[j], S[i], T[j], S[j]], 1))
    lean = np.stack([sn * .6, np.full(len(a), .8), cs * .6], -1)
    steps = np.linspace(0, 1, 7)
    sag = lambda s: PEAK - (PEAK - HIGH) * (s + .18 * s * (1 - s) * 2)       # the cloth hangs a little
    for s0, s1 in zip(steps, steps[1:]):
        pic = lambda s: np.float32(TOP) + (eave - np.float32(TOP)) * s
        band(ring((WIDE + .12) * s0, sag(s0)), ring((WIDE + .12) * s1, sag(s1)), lean, pic(s0), pic(s1))
    # the wall: the front as drawn, and round the back the cloth beside the door again
    b = np.abs(a)
    b = np.where(b < 1.35, b, 1.35 - np.abs((b - 1.35) % 1.4 - .7) * 0 - np.abs(((b - 1.35) % 1.3) - 0) * (b < 2.65) - (b >= 2.65) * (1.3 - (b - 2.65)))
    b = np.where(np.abs(a) < 1.35, a, np.clip(b, .62, 1.35) * np.sign(a + 1e-9))
    up = np.stack([26.0 + 2.92 * np.sin(b), EAVE + 1.86 * np.cos(b) + .06], -1)
    low = np.stack([26.0 + 3.12 * np.sin(b), FOOT + 2.02 * np.cos(b)], -1)
    band(ring(WIDE - .1, HIGH), ring(WIDE + .06, 0.0), np.stack([sn, 0 * sn, cs], -1), up, low)
    return out


# Inside the tent (map 15): its canvas hangs from a rope that runs round it at an angle to the squares, so it is built along
# that line. The rope as drawn, clockwise from the left of the way out; the canvas stands DOWN further down the map, at its foot.
HALL = 15
ROPE_LINE = [(15.0, 25.2), (7.4, 25.2), (1.12, 18.7), (1.12, 5.2), (5.05, 1.15), (11.1, 1.15), (12.0, .2), (20.95, .2), (21.95, 1.15), (26.9, 1.15), (30.9, 5.2),
             (30.9, 18.7), (24.6, 25.2), (17.0, 25.2)]
DOWN, TALL = 1.55, 2.1
SCREENS = [int(k, 16) for k in "2bc 2bd 2be 2bf 2c0 2c7 2c8 2c9 2ca 2cb 2d2 2d4 2d9 2da 2db 2ba 2d3".split()]   # the gold screens in the middle
CLOTH = [int(k, 16) for k in "2c8 2c9 2ca 2cb 2d2 2d4 2d9 2da 2db".split()]          # the cloth below their edge


STAGE = [(11.05, 14.95, 5.0), (8.05, 11.75, 6.0), (17.05, 20.75, 5.0), (20.05, 23.95, 6.0)]   # the screens: left, right, where drawn


def canvas(town_a):
    """Which squares of map 15 show the canvas round the hall."""
    return ((town_a & 0x8000) != 0) & ~np.isin(town_a & 0x3FF, SCREENS + [0x26E, 0x3E])


def screens(town_a):
    return ((town_a & 0x8000) != 0) & np.isin(town_a & 0x3FF, SCREENS)


def within(x, z):
    """Is this point inside the canvas?"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    out = np.zeros(np.broadcast(x, z).shape, bool)
    q = [(a, b + DOWN) for a, b in ROPE_LINE]
    for (a, b), (c, d) in zip(q, q[1:] + q[:1]):
        if b != d:
            out ^= ((b > z) != (d > z)) & (x < (c - a) * (z - b) / (d - b) + a)
    return out


def hall(place):
    out = []
    for (a, b), (c, d) in zip(ROPE_LINE, ROPE_LINE[1:]):
        long = float(np.hypot(c - a, d - b))
        n = max(1, round(long))
        inward = np.array([-(d - b), 0, c - a]) / long
        for i in range(n):
            (x0, z0), (x1, z1) = ((a + (c - a) * k / n, b + (d - b) * k / n + DOWN) for k in (i, i + 1))
            t = .05
            for side, lo, hi, pic in ((1, .42, 2.5, 13 + i % 7), (-1, 25.3, 27.4, 8 + i % 5)):    # the lilac inside, the gold outside
                p = np.array([[(x0, TALL, z0), (x0, 0, z0), (x1, 0, z1), (x1, TALL, z1)]], np.float32) + np.float32(inward * t * side)
                q = np.array([[(pic + .02, lo), (pic + .02, hi), (pic + .98, hi), (pic + .98, lo)]], np.float32)
                if side < 0:
                    p, q = p[:, ::-1], q[:, ::-1]
                m = place._facing(p, place.uv(q[..., 0], q[..., 1]))
                m[:, 3:6] = inward * side
                out.append(m)
            w = inward * .09
            p = np.array([[(x0 - w[0], TALL + .02, z0 - w[2]), (x0 + w[0], TALL + .02, z0 + w[2]), (x1 + w[0], TALL + .02, z1 + w[2]), (x1 - w[0], TALL + .02, z1 - w[2])]], np.float32)
            q = np.array([[(9.02, 25.02), (9.02, 25.26), (9.98, 25.26), (9.98, 25.02)]], np.float32)
            m = place._facing(p, place.uv(q[..., 0], q[..., 1]))
            m[:, 3:6] = 0, 1, 0
            out.append(m)
    # the screens behind the ring: as drawn, with their fronts upright
    def face(p, t):
        t = np.array([t], np.float32)
        out.append(place._facing(np.array([p], np.float32), place.uv(t[..., 0], t[..., 1])))
    for a, b, z in STAGE:
        n, back, front, h, y = max(1, round(b - a)), z + 1.45, z + 1.95, 1.4, 5.0
        w = (b - a) / n
        for i in range(n):
            x0, x1 = a + w * i, a + w * (i + 1)
            u0, u1 = 12.02 + i % 2, 12.98 + i % 2
            face(((x0, h, back), (x0, h, front), (x1, h, front), (x1, h, back)), ((u0, y + .1), (u0, y + .56), (u1, y + .56), (u1, y + .1)))
            face(((x0, h, front), (x0, 0, front), (x1, 0, front), (x1, h, front)), ((u0, y + .56), (u0, y + 1.94), (u1, y + 1.94), (u1, y + .56)))
            face(((x1, h, back), (x1, 0, back), (x0, 0, back), (x0, h, back)), ((u0, y + .62), (u0, y + 1.94), (u1, y + 1.94), (u1, y + .62)))
        for x, (p, q) in ((a, (back, front)), (b, (front, back))):
            face(((x, h, p), (x, 0, p), (x, 0, q), (x, h, q)), ((12.1, y + .62), (12.1, y + 1.94), (12.6, y + 1.94), (12.6, y + .62)))
    return out
