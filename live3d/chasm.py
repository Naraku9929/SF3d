"""The bridge of rock at Pao (map 35): a path over natural arches, two ledges below it, and the sea far down between the pillars.

The game draws this from the side: below the edge of every path one sees the rock that carries it, as far as the sky shows under it or down
to the sea. So the drawing is read column by column. Ground is ground; rock with ground above it and below it on the drawing is a slope from
one to the other; rock above all ground is the mountain behind; and rock below the last ground hangs under its edge, as thick as it is drawn,
or stands in the sea."""
import numpy as np

NUMBER, SEA = 35, -6.6
N, SQ, PAD = 6, 24, 12                                    # strips to a square
LEVELS = [((8, 7), 3.7), ((20, 11), 2.6), ((30, 12), 2.6), ((38, 18), 0.0), ((44, 14), 0.0)]          # a square of each ground, and its height (levels.py)
PLANKS = (24, 12, 28, 13), 2.6                            # the wooden bridge between the ledges
FAR = (10.5, 17, 15.5, 20)                                # islands on the horizon
BACK = 8.5                                                # how high the mountain rises behind it all
ROCK = (30, 0, 8, 4)                                      # nothing but rock on the drawing: left, top, how wide and how high
GROUND, STONE, AIR, STAIR = range(4)


def _classes(art, stairs):
    """What is drawn on every strip: 4 x 4 dots."""
    h, w = art.shape
    k = SQ // N
    part = lambda c: np.isin(art, c).reshape(h // k, k, w // k, k).mean((1, 3))
    ground, air = np.maximum(part((2, 10)), np.where(part(3) > .97, 1, 0)), part((1, 7, 8, 11, 12))       # grass in the shade counts too
    out = np.where(air > .45, AIR, np.where(ground > .5, GROUND, STONE))
    at = lambda x0, y0, x1, y1: np.s_[round(y0 * N) : round(y1 * N), round(x0 * N) : round(x1 * N)]
    out[at(*FAR)] = AIR
    out[at(*PLANKS[0])] = GROUND
    from levels import _flood
    for kind, small in ((STONE, 30), (GROUND, 20), (AIR, 20), (STONE, 30)):     # pebbles, tufts of grass and birds
        left = out == kind
        while left.any():
            y, x = np.argwhere(left)[0]
            m = _flood(left, [(y, x)])
            left &= ~m
            if m.sum() < small:
                ys, xs = np.nonzero(m)
                near = [out[v, u] for a, b in zip(ys, xs) for v, u in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)) if 0 <= v < out.shape[0] and 0 <= u < out.shape[1] and not m[v, u]]
                out[m] = np.bincount(near).argmax()
    for x0, y0, x1, y1, *_ in stairs:
        out[at(x0, y0, x1, y1)] = STAIR
    return out


def build(place, levels, art):
    from levels import _flood
    kind = _classes(art, levels.spec.stairs)
    H, W = kind.shape
    ground = kind == GROUND
    top = np.full((H, W, 2), np.nan)                      # height at the far and the near end of each strip
    for (x, y), high in LEVELS:
        m = _flood(ground, [(y * N + 3, x * N + 3)])
        top[m] = high
    x0, y0, x1, y1 = PLANKS[0]
    deck = np.zeros((H, W), bool)
    deck[y0 * N : y1 * N, x0 * N : x1 * N] = True
    top[deck] = PLANKS[1]
    for x0, y0, x1, y1, a, b, *_ in levels.spec.stairs:
        r = np.arange(round(y0 * N), round(y1 * N))
        f = lambda j: a + (b - a) * np.clip((j / N - y0) / (y1 - y0), 0, 1)
        top[r[0] : r[-1] + 1, round(x0 * N) : round(x1 * N)] = np.stack([f(r), f(r + 1)], -1)[:, None] - .03
    known = np.isfinite(top[..., 0])
    p = PAD * N
    kind, top, known, deck = (np.pad(a, ((p, p), (p, p)) + ((0, 0),) * (a.ndim - 2), "edge") for a in (kind, top, known, deck))
    J, I = kind.shape
    bottom = np.full((J, I), SEA)
    mount = np.zeros((J, I), bool)
    foot = np.full((J, I), -1)                            # for the mountain: the row where it meets the ground
    for i in range(I):
        solid, j = kind[:, i] != AIR, 0
        while j < J:
            if not solid[j]:
                j += 1
                continue
            e = j
            while e < J and solid[e]:
                e += 1
            here = np.nonzero(known[j:e, i])[0] + j
            if not len(here):                             # nothing but the mountain
                if j == 0:
                    top[j:e, i], mount[j:e, i], foot[j:e, i] = BACK, True, e
                j = e
                continue
            a, b = here[0], here[-1]
            if a > j:                                     # the mountain behind; a tuft over the sky is part of the ground
                if j == 0:
                    top[j:a, i], mount[j:a, i], foot[j:a, i] = BACK, True, a
                else:
                    top[j:a, i] = top[a, i, 0]
            q = j if a == j else a
            while q < b:                                  # slopes
                if np.isfinite(top[q, i, 0]):
                    q += 1
                    continue
                r = q
                while not np.isfinite(top[r, i, 0]):
                    r += 1
                u, v = top[q - 1, i, 1], top[r, i, 0]
                s = np.linspace(u, v, r - q + 1)
                top[q:r, i] = np.stack([s[:-1], s[1:]], -1)
                q = r
            if e < J:
                bottom[j:e, i] = top[b, i, 1] - max(.7, (e - 1 - b) / N)
            j = e
    bottom[deck] = PLANKS[1] - .14
    there = np.isfinite(top[..., 0])
    # the mountain is not cut with a knife
    x, z = np.arange(I) / N - PAD, np.arange(J) / N - PAD
    top[mount] += (.12 * np.sin(np.floor(x * 1.5)[None] * 2.3) + .2 * np.sin(np.floor(x * .4)[None] * 5.1))[np.zeros((J, 1), int), np.arange(I)][mount][:, None]
    P, T, M = [], [], []
    w, h = place.w, place.h

    def rock(u, v):                                       # any piece of bare rock: u and v in squares
        return ROCK[0] + np.mod(u, ROCK[2]), ROCK[1] + np.mod(v, ROCK[3])

    def add(q, t, n):
        P.append(np.array(q, float)), T.append(np.array(t, float)), M.append(n)

    inside = lambda i, j: 0 <= i - p < W and 0 <= j - p < H
    clampx = lambda i: min(max(i - p, 0), W - 1) / N
    # tops: along each strip as far as they go on in one line
    for i in range(I):
        j = 0
        while j < J:
            if not there[j, i]:
                j += 1
                continue
            e, slope = j + 1, top[j, i, 1] - top[j, i, 0]
            while e < J and there[e, i] and mount[e, i] == mount[j, i] and abs(top[e, i, 0] - top[e - 1, i, 1]) < 1e-6 and abs(top[e, i, 1] - top[e, i, 0] - slope) < 1e-6 and (e - p) % (H if not mount[j, i] else 4 * N):
                e += 1
            za, zb, xa = j / N - PAD, e / N - PAD, i / N - PAD
            q = [(xa, top[j, i, 0], za), (xa, top[e - 1, i, 1], zb), (xa + 1 / N, top[e - 1, i, 1], zb), (xa + 1 / N, top[j, i, 0], za)]
            if mount[j, i]:
                u, v = rock(xa, 0)
                t = [(u, v + (za % 4)), (u, v + (za % 4) + zb - za), (u + 1 / N, v + (za % 4) + zb - za), (u + 1 / N, v + (za % 4))]
            else:
                u, va, vb = clampx(i), np.clip(za, 0, h), np.clip(zb, 0, h)
                if vb - va < .01:                         # beyond the edge of the map its last row goes on
                    va, vb = (h - .2, h - .05) if za >= h else (.05, .2)
                t = [(u, va), (u, vb), (u + 1 / N, vb), (u + 1 / N, va)]
            n = np.array((0, 1.0, -slope * N))
            add(q, t, n / np.linalg.norm(n))
            if not mount[j, i] and bottom[j, i] > SEA:    # what one sees from below
                b, u = bottom[j, i], rock(xa, 0)
                f = za
                while f < zb - 1e-6:
                    g = min(zb, np.floor(f + 1e-6) + 1)
                    v = f % 4
                    add([(xa, b, g), (xa, b, f), (xa + 1 / N, b, f), (xa + 1 / N, b, g)], [(u[0], v + g - f), (u[0], v), (u[0] + 1 / N, v), (u[0] + 1 / N, v + g - f)], (0, -1, 0))
                    f = g
            j = e

    def upright(xa, za, xb, zb, hi, lo, n, spot):
        """From hi down to lo, a square at a time; spot(height) says where on the drawing that is, for the left edge."""
        a = hi
        while a > lo + 1e-4:
            b = max(lo, a - 1)
            (u, v), (du, dv) = spot(a, b)
            add([(xa, a, za), (xa, b, za), (xb, b, zb), (xb, a, zb)], [(u, v), (u, v + dv), (u + du, v + dv), (u + du, v)], n)
            a = b

    stone = kind == STONE
    # faces to the south and the north
    for i in range(I):
        xa = i / N - PAD
        for j in np.nonzero(there[:, i])[0]:
            for d, y in ((1, j + 1), (-1, j)):
                k = j + d
                if not 0 <= k < J:
                    continue
                hi = top[j, i, 1 if d > 0 else 0]
                lo = max(bottom[j, i], top[k, i, 0 if d > 0 else 1]) if there[k, i] else bottom[j, i]
                if hi - lo < .02:
                    continue

                def spot(a, b, j=j, d=d, hi=hi, lo=lo):
                    if d > 0:                             # the rock drawn below the edge, or above the foot
                        v = foot[j, i] - (a - lo) * N if mount[j, i] else j + 1 + (hi - a) * N
                        r = slice(int(round(v)), int(round(v + (a - b) * N)))
                        if p <= r.start and r.stop <= p + H and r.stop > r.start and stone[r, i].all() and inside(i, r.start):
                            return ((i - p) / N, (v - p) / N), (1 / N, a - b)
                    u, v = rock(xa, 0)[0], (-a) % 4
                    return (u, min(v, 4 - (a - b))), (1 / N, a - b)
                z = y / N - PAD
                if d > 0:
                    upright(xa, z, xa + 1 / N, z, hi, lo, (0, 0, 1), spot)
                else:
                    upright(xa + 1 / N, z, xa, z, hi, lo, (0, 0, -1), spot)
    # faces to the east and the west, along each line as long as they stay the same
    for d in (1, -1):
        for i in range(I):
            k = i + d
            if not 0 <= k < I:
                continue
            m = there[:, i]
            lo = np.where(there[:, k, None], np.maximum(bottom[:, i, None], top[:, k]), bottom[:, i, None])
            hi = top[:, i]
            spans = [(hi, lo)]
            gap = there[:, k] & (bottom[:, k] > bottom[:, i] + .02)       # beside the opening of an arch
            spans.append((np.where(gap[:, None], np.minimum(bottom[:, k, None], hi), np.nan), np.broadcast_to(bottom[:, i, None], hi.shape)))
            x = (i + (d > 0)) / N - PAD
            for top_, low in spans:
                with np.errstate(invalid="ignore"):
                    need = m & (np.nan_to_num(top_ - low, nan=0).max(1) > .02)
                j = 0
                rows = np.nonzero(need)[0]
                done = -1
                for j in rows:
                    if j <= done:
                        continue
                    e = j + 1
                    flat = lambda q: abs(top_[q, 0] - top_[q, 1]) + abs(low[q, 0] - low[q, 1]) < 1e-6
                    while flat(j) and e < J and need[e] and flat(e) and abs(top_[e, 0] - top_[j, 0]) + abs(low[e, 0] - low[j, 0]) < 1e-6 and e % N:
                        e += 1
                    done = e - 1
                    za, zb = j / N - PAD, e / N - PAD
                    A, B = np.maximum(top_[[j, e - 1], [0, 1]], low[[j, e - 1], [0, 1]]), low[[j, e - 1], [0, 1]]
                    parts = max(1, int(np.ceil((A - B).max())))
                    u, _ = rock(za + i * .37, 0)
                    u = np.floor(u) + za % 1
                    for q in range(parts):
                        a, b = A + (B - A) * q / parts, A + (B - A) * (q + 1) / parts
                        v = (-a.max()) % 4
                        v = min(v, 4 - min(1, (a - b).max()))
                        dv, du = min(1, (a - b).max()), zb - za
                        Q = [(x, a[1], zb), (x, b[1], zb), (x, b[0], za), (x, a[0], za)]
                        t = [(u + du, v), (u + du, v + dv), (u, v + dv), (u, v)]
                        add(Q if d > 0 else Q[::-1], t if d > 0 else t[::-1], (d, 0, 0))
    P, T, M = np.array(P), np.array(T), np.array(M)
    mid = T.mean(1, keepdims=True)
    T = mid + (T - mid) * .98
    k = [0, 1, 2, 0, 2, 3]
    v = np.concatenate([P[:, k], np.repeat(M[:, None], 6, 1), place.uv(T[..., 0], T[..., 1])[:, k]], -1)
    return v.reshape(-1, 8).astype(np.float32)
