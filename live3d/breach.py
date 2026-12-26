"""Holes broken into a wall, through which one sees the outside. The game draws them as the green of the ground on the top of the wall.
How far down they go is made up; how wide they are is not."""
import numpy as np

from abbey import Faces

# map -> row of the wall top, first and last column (exclusive), and the middle and half the width of each hole
HOLES = {13: [(3, 13, 17, ((14.16, 0.71), (16.16, 0.71)))]}
# A wall that has fallen down to a ragged line (Shade Abbey): its squares, how deep it stands, and the line: column, part of the height
RUIN = {8: ((15, 22, 19, 24), (23.33, 23.92), ((15.0, 1), (15.22, .55), (15.44, 1), (15.9, 1), (16.2, .62), (16.45, .33), (16.75, .6), (17.07, 1), (17.34, 1),
                                               (17.55, .62), (17.68, .6), (17.85, 1), (18.17, 1), (18.53, .38), (18.87, .55), (19.05, .47), (19.97, .47)))}
CORNER = (19.0, 24.34)                                    # from this column on it reaches forward to the wall at the side
N = 12                                                    # slices to a square
STEPS = ((0.30, 0.45), (0.52, 0.62), (0.72, 0.95), (0.88, 1.3), (1.0, 1.62))           # how far from the middle, how high the wall still is
RUBBLE = (0.03, 0.09, -0.06, 0.0, 0.07, -0.04, 0.05)


def build(place, walls, pad):
    """The wall again in thin slices, each as high as is left of it."""
    out = list(walls)
    for row, x0, x1, holes in HOLES.get(place.number, ()):
        at = np.s_[row + pad, x0 + pad : x1 + pad]
        if place.room or not place.raised[at].all() or place.cover[at].any():
            continue
        z0, z1, top = float(place.Z0[at][0]), float(place.Z1[at][0]), float(place.tall[at][0])
        kept, taken = [], []
        for w in out:
            v = np.asarray(w).reshape(-1, 3, 8)
            m = (v[:, :, 0] > x0 - .01).all(1) & (v[:, :, 0] < x1 + .01).all(1) & (v[:, :, 2] > z0 - .01).all(1) & (v[:, :, 2] < z1 + .01).all(1) & (v[:, :, 1] > 1).any(1)
            taken.append(v[m])
            kept.append(v[~m].reshape(-1, 8))
        out, taken = kept, np.concatenate(taken)

        def spot(normal):
            """How a side of the first square of the wall takes its picture: corners as they were."""
            v = taken[(taken[:, 0, 3:6] @ np.array(normal) > .9) & (taken[:, :, 0].min(1) < x0 + .01)].reshape(-1, 8)
            return v
        back = spot((0, 0, -1))
        bu, bv = (back[:, 6].min(), back[:, 6].max()), (back[:, 7].min(), back[:, 7].max())
        grey = place.uv(np.float32(x0 + 2.7), np.float32(row + 1.55))                   # broken stone, as in the front below
        dark = place.uv(np.float32(x0 + 2.7), np.float32(row + 1.62))
        P, T = [], []

        def quad(p, t):
            P.append(p); T.append(t)
        n = (x1 - x0) * N
        high = []
        for i in range(n):
            c = x0 + (i + .5) / N
            h = top
            for k, (mid, half) in enumerate(holes):
                d = abs(c - mid) / half
                h = min([h] + [s + RUBBLE[(i // 2 * 3 + k) % 7] for e, s in STEPS if d <= e][:1])
            high.append(h)
        for i, h in enumerate(high):
            a, b = x0 + i / N, x0 + (i + 1) / N
            broken = h < top
            front = lambda x, y: place.uv(np.float32(np.clip(x, a + .003, b - .003)), np.float32(row + .6 + (top - y) / top * 1.39))
            quad(((a, h, z1), (a, 0, z1), (b, 0, z1), (b, h, z1)), (front(a, h), front(a, 0), front(b, 0), front(b, h)))
            f = i % N / N
            u0, u1 = bu[0] + (bu[1] - bu[0]) * (1 - f), bu[0] + (bu[1] - bu[0]) * (1 - f - 1 / N)
            v_ = bv[0] + (bv[1] - bv[0]) * (top - h) / top
            quad(((b, h, z0), (b, 0, z0), (a, 0, z0), (a, h, z0)), ((u1, v_), (u1, bv[1]), (u0, bv[1]), (u0, v_)))
            if broken:
                quad(((a, h, z0), (a, h, z1), (b, h, z1), (b, h, z0)), (grey if i // 2 % 2 else dark,) * 4)
            else:
                t = lambda x, z: place.uv(np.float32(np.clip(x, a + .003, b - .003)), np.float32(row + .02 + .55 * (z - z0) / (z1 - z0)))
                quad(((a, h, z0), (a, h, z1), (b, h, z1), (b, h, z0)), (t(a, z0), t(a, z1), t(b, z1), t(b, z0)))
            if i + 1 < n and abs(high[i + 1] - h) > 1e-4:
                lo, hi = sorted((h, high[i + 1]))
                p = ((b, hi, z0), (b, lo, z0), (b, lo, z1), (b, hi, z1))
                quad(p if h < high[i + 1] else p[::-1], (dark if i % 2 else grey,) * 4)
        out.append(place._facing(np.array(P, np.float32), np.array(T, np.float32)))
    return out


def mark(number, *masks):
    """The squares it is drawn on: no boxes there, and the ground goes on under it."""
    if number in RUIN:
        x0, y0, x1, y1 = RUIN[number][0]
        for m in masks:
            m[y0:y1, x0:x1] = True


def ruin(place):
    if place.room or place.number not in RUIN:
        return []
    (_, _, _, floor), (z0, z1), line = RUIN[place.number]
    X, H = np.array(line, float).T
    x = np.unique(np.round(np.concatenate([X, np.arange(X[0], X[-1], 1 / N)]), 3))
    h = np.interp(x, X, H)
    rough = np.array(RUBBLE)[np.arange(len(x)) * 3 % 7] * .35
    top = float(place.high)
    h = np.where(h < .999, np.minimum(h + rough, 1), 1) * top
    h[0] = top
    kit = Faces(place)
    face = kit.face
    plaster, grey, dark = (14.5, 23.1), (14.5, 22.45), (14.5, 22.68)
    for i, (a, b, m, n) in enumerate(zip(x, x[1:], h, h[1:])):
        near = z1 if a < CORNER[0] else CORNER[1]
        art = lambda q, v: (min(max(q, a + .003), b - .003), floor - .02 - v / top * 1.2) if a < CORNER[0] else plaster
        face(((a, m, near), (a, 0, near), (b, 0, near), (b, n, near)), [art(a, m), art(a, 0), art(b, 0), art(b, n)], (0, 0, 1))
        face(((a, m, z0), (a, 0, z0), (b, 0, z0), (b, n, z0)), plaster, (0, 0, -1))
        whole = m > top - .001 and n > top - .001
        cap = [(a + .003, 22.24), (a + .003, 22.72), (b - .003, 22.72), (b - .003, 22.24)]
        face(((a, m, z0), (a, m, near), (b, n, near), (b, n, z0)), cap if whole else grey if i % 3 else dark, (0, 1, 0))
        if near != z1 and a < CORNER[0] + .05:
            face(((a, m, z1), (a, 0, z1), (a, 0, near), (a, m, near)), plaster, (-1, 0, 0))
    face(((b, n, z0), (b, 0, z0), (b, 0, near), (b, n, near)), plaster, (1, 0, 0))
    return kit.done()
