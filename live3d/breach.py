"""Holes broken into a wall, through which one sees the outside. The game draws them as the green of the ground on the top of the wall.
How far down they go is made up; how wide they are is not."""
import numpy as np

# map -> row of the wall top, first and last column (exclusive), and the middle and half the width of each hole
HOLES = {13: [(3, 13, 17, ((14.16, 0.71), (16.16, 0.71)))]}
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
