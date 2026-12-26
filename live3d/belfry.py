"""The top of the bell tower of Shade Abbey (map 8): the game draws it from outside, with a roof over an arch. Here it is the
floor one stands on, with a wall round it that has such an arch on each side, the bell on a beam, and the roof. Covered with the
game's own picture; the heights are made up. All places are in squares of the map."""
import numpy as np

from abbey import Faces

PLACE = (8, 4)                                            # map and room (storeys.py)
OUT = (28.0, 24.33, 33.0, 29.0)                          # left, back, right, front of the tower below
IN = (28.85, 25.0, 32.15, 28.0)
LOW, EAVE, RISE, OVER = .7, 4.0, 2.3, .3                  # the sill, the edge of the roof, how much higher its top is, how far it stands out
SILL, TOP = 27.0, 23.0                                    # their rows in the picture
ARCH = ((-1, 24.67), (-.92, 24.33), (-.8, 24.0), (-.67, 23.79), (-.5, 23.57), (-.28, 23.42), (0, 23.27),
        (.28, 23.42), (.5, 23.57), (.67, 23.79), (.8, 24.0), (.92, 24.33), (1, 24.67))           # half its width, and the row in the picture
PLAIN, DARK = (30.4, 27.5), (28.2, 20.6)                  # spots of the picture: plaster, and black
BEAM = 3.4


def build(place):
    out, kit = [], Faces(place)
    face = kit.face
    x0, z0, x1, z1 = OUT
    u0, v0, u1, v1 = IN
    row = lambda h: SILL - (h - LOW) * (SILL - TOP) / (EAVE - LOW) if h >= LOW else 28.3 - h / LOW * 1.3
    high = lambda r: LOW + (SILL - r) * (EAVE - LOW) / (SILL - TOP)

    def side(a, b, i, j, w0, w1, spot, way):
        """A wall from a to b with an arch in it; i, j: the same inside. w0, w1: how deep the outer and the inner face lie."""
        mid, half = (a + b) / 2, .295 * (b - a)
        if b - a < 4.9:
            mid, half = (i + j) / 2, 1.3
        X = (28.02, 28.95, 32.05, 32.98) if way[0] - way[2] <= 0 else (32.98, 32.05, 28.95, 28.02)                # the picture is not seen in a mirror
        art = lambda s, h: (float(np.interp(s, (a, mid - half, mid + half, b), X)), row(h))
        curve = [(mid + k * half, high(r)) for k, r in ARCH]
        back = tuple(-v for v in way)
        l, r, spring = mid - half, mid + half, curve[0][1]
        for w, e, f, pic, to in ((w0, a, b, art, way), (w1, i, j, lambda s, h: PLAIN, back)):
            strips = [(e, l, 0, 0, EAVE, EAVE), (r, f, 0, 0, EAVE, EAVE), (l, r, 0, 0, LOW, LOW)]
            strips += [(p[0], q[0], p[1], q[1], EAVE, EAVE) for p, q in zip(curve, curve[1:])]
            for s, t, lo, lo2, hi, hi2 in strips:
                q = ((s, hi), (s, lo), (t, lo2), (t, hi2))
                face([spot(m, h, w) for m, h in q], [pic(m, h) for m, h in q], to)
        middle = np.array(spot(mid, (LOW + spring) / 2, (w0 + w1) / 2))
        ring = [(l, LOW), *curve, (r, LOW)]
        for p, q in zip(ring, ring[1:] + ring[:1]):       # the inside of the opening, and the sill
            c = [spot(*p, w0), spot(*p, w1), spot(*q, w1), spot(*q, w0)]
            face(c, PLAIN, middle - np.mean(c, 0))
    side(x0, x1, u0, u1, z1, v1, lambda s, h, w: (s, h, w), (0, 0, 1))
    side(x0, x1, u0, u1, z0, v0, lambda s, h, w: (s, h, w), (0, 0, -1))
    side(z0, z1, v0, v1, x0, u0, lambda s, h, w: (w, h, s), (-1, 0, 0))
    side(z0, z1, v0, v1, x1, u1, lambda s, h, w: (w, h, s), (1, 0, 0))

    # the roof: brown tiles to the front and the back, red ones to the sides, as on the other roofs
    a, b, c, d = x0 - OVER, z0 - OVER, x1 + OVER, z1 + OVER
    ridge, mid, foot = ((x0 + x1) / 2 - .5, (x0 + x1) / 2 + .5), (z0 + z1) / 2, EAVE + .14
    face(((a, EAVE, b), (a, EAVE, d), (c, EAVE, d), (c, EAVE, b)), DARK, (0, -1, 0))
    band = ((28.1, 23.02), (28.1, 23.2), (32.9, 23.2), (32.9, 23.02))
    for p, q, way in (((a, d), (c, d), (0, 0, 1)), ((c, b), (a, b), (0, 0, -1)), ((a, b), (a, d), (-1, 0, 0)), ((c, d), (c, b), (1, 0, 0))):
        face(((p[0], foot, p[1]), (p[0], EAVE, p[1]), (q[0], EAVE, q[1]), (q[0], foot, q[1])), band, way)
    brown = lambda s, v: (30 + s, 23 - v)
    red = lambda s, v: (32.83 - v * .8, 21 + s)
    for start, end, lo, hi, z, y, pic, spot, way in (
            (a, c, *ridge, d, mid, brown, lambda s, h, w: (s, h, w), (0, 1, 1)), (a, c, *ridge, b, mid, brown, lambda s, h, w: (s, h, w), (0, 1, -1)),
            (b, d, mid, mid, a, ridge[0], red, lambda s, h, w: (w, h, s), (-1, 1, 0)), (b, d, mid, mid, c, ridge[1], red, lambda s, h, w: (w, h, s), (1, 1, 0))):
        long = float(np.hypot(RISE, y - z))
        cuts = np.append(np.arange(0, long, .25), long)
        for v, w in zip(cuts, cuts[1:]):                  # a row of tiles after the other, a square of the picture at a time
            edge = lambda q: (start + (lo - start) * q / long, end + (hi - end) * q / long)
            (l, r), (l2, r2) = edge(v), edge(w)
            for k in range(int(np.floor(l)), int(np.ceil(r))):
                s = [max(k, l), max(k, l2), min(k + 1, r2), min(k + 1, r)]
                if s[3] <= s[0]:
                    continue
                s[1], s[2] = min(s[1], k + 1), max(s[2], k)
                s[1], s[2] = min(s[1], max(s[2], s[1])), max(s[2], s[1])
                e = .004
                t = [pic(min(max(m - k, e), 1 - e), min(max(q - np.floor(v + 1e-6), e), 1 - e)) for m, q in zip(s, (v, w, w, v))]
                face([spot(m, foot + RISE * q / long, z + (y - z) * q / long) for m, q in zip(s, (v, w, w, v))], t, way)

    # the bell, turned from its picture, under a beam
    mx, mz, top = (x0 + x1) / 2, (v0 + v1) / 2 - .3, BEAM - .02
    wood = [(29.3, 21.7), (29.3, 21.8), (31.7, 21.8), (31.7, 21.7)]
    for p, way in (((0, .16, .1), (0, 0, 1)), ((0, .16, -.1), (0, 0, -1)), ((.1, 0, 0), (0, -1, 0)), ((.1, .16, 0), (0, 1, 0))):
        flat, h, z = p[0], BEAM + p[1], mz + p[2]
        q = ((h, z - .1), (h, z + .1)) if flat else ((h, z), (BEAM, z))
        face(((u0, *q[0]), (u0, *q[1]), (u1, *q[1]), (u1, *q[0])), wood, way)
    n = np.linspace(0, 2 * np.pi, 21)
    sn, cs = np.sin(n), np.cos(n)
    rings = [(23.4, .10, 0), (23.45, .26, .06), (23.6, .36, .2), (23.92, .40, .5), (24.08, .47, .62), (24.2, .47, .70), (24.2, .0, .70)]   # its place in the picture, its radius, how far down
    for (ya, ra, ha), (yb, rb, hb) in zip(rings, rings[1:]):
        P, Q = (np.stack([mx + r * sn, np.full(21, top - h), mz + r * cs], -1) for r, h in ((ra, ha), (rb, hb)))
        U, V = (np.stack([30.5 + r * .8 * sn, np.full(21, y)], -1) for r, y in ((ra, ya), (rb, yb)))
        p = np.stack([P[:-1], Q[:-1], Q[1:], P[1:]], 1)
        t = np.stack([U[:-1], V[:-1], V[1:], U[1:]], 1)
        out.append(place._facing(p, place.uv(t[..., 0], t[..., 1])))
    return out + kit.done()
