"""Stepped altars and low parapets: things whose top and slopes are all in the drawing, seen from above. Each is given a height, and the
drawing is laid over it. Places are in squares of the map; the heights are made up."""
import numpy as np

from changer import Kit

N = 8                                                     # pieces to a square
# map: (squares it stands on, its foot, its flat top, height, the steps in front): left, top, right, bottom
MOUNDS = {16: [([(5, 21, 8, 24), (6, 24, 7, 25)], (5.04, 21.33, 7.96, 23.98), (5.29, 21.34, 7.7, 23.04), .8, (6.02, 23.04, 6.98, 24.98)),
               ([(15, 21, 18, 24), (16, 24, 17, 25)], (15.06, 21.33, 17.96, 23.98), (15.3, 21.34, 17.72, 23.04), .8, (16.02, 23.04, 16.98, 24.98)),
               ([(10, 19, 13, 22), (11, 22, 12, 23)], (10.02, 19.0, 12.98, 21.98), (10.33, 19.1, 12.67, 21.02), .8, (11.02, 21.02, 11.98, 22.98))],
          31: [([(1, 21, 4, 24)], (1.33, 21.33, 3.67, 23.68), (1.35, 21.34, 3.65, 23.32), .7, (2.02, 22.66, 2.98, 23.98))],
          -31: [([(1, 21, 4, 24)], (.99, 21.33, 4.01, 23.68), (1.0, 21.34, 4.0, 23.32), .7, (2.02, 22.66, 2.98, 23.98))],
          34: [([(47, 23, 50, 26)], (47.04, 22.35, 49.96, 25.96), (47.67, 22.36, 49.33, 25.31), .7, (48.0, 24.96, 48.98, 25.95)),
               ([(13, 18, 18, 20)], (13.02, 17.98, 17.98, 19.98), (14.02, 17.99, 16.98, 18.05), .9, (14.98, 18.0, 16.02, 19.7))]}
# map: the height they stand on; each part: left, top, right, bottom of its top; where the drawing shows their sides
WIDE, TALL = .3, .5
RAILS = {43: (0.0, [[(3.4, 18.25), (4.85, 18.25), (4.85, 20.25), (7.7, 20.25), (7.7, 24.6)], [(12.6, 18.45), (12.6, 21.25), (14.75, 21.25), (14.75, 25.25), (11.4, 25.25)],
                    [(18.35, 18.45), (18.35, 21.25), (16.3, 21.25), (16.3, 25.25), (19.6, 25.25)], [(27.5, 18.25), (26.15, 18.25), (26.15, 20.25), (23.3, 20.25), (23.3, 24.6)]], (5.6, 20.65, 6.6, 20.95)),
         39: (1.9, [[(2.8, 11.3), (6.0, 11.3)], [(2.8, 13.3), (6.0, 13.3)], [(26.35, 10.05), (26.35, 11.3), (29.4, 11.3)], [(26.0, 21.3), (29.4, 21.3)], [(26.0, 23.3), (29.4, 23.3)],
                    [(13.6, 21.3), (16.0, 21.3)], [(17.0, 21.3), (19.4, 21.3)], [(11.4, 24.3), (15.65, 24.3), (15.65, 25.6)], [(21.6, 24.3), (17.35, 24.3), (17.35, 25.6)],
                    [(15.5, 10.8), (15.5, 12.4), (15.8, 12.4), (15.8, 13.6)], [(17.5, 10.8), (17.5, 12.4), (17.2, 12.4), (17.2, 13.6)]], (4.0, 11.7, 5.0, 12.2))}
RAILS_LOW = {39: [[(2.8, 23.3), (5.65, 23.3), (5.65, 24.6)]]}         # these stand on the lowest platform


BEHIND = {34: [(47, 22), (48, 22), (49, 22)]}             # the wall behind it, on which its back is drawn


def squares(number):
    return [(x, y) for m in MOUNDS.get(number, ()) for l, t, r, b in m[0] for y in range(t, b) for x in range(l, r)]


def mark(number, *masks):
    """What builds itself here, and leaves plain ground."""
    for m in masks:
        for x, y in squares(number):
            m[y, x] = True
        for x, y in BEHIND.get(number, ()):
            m[y, x] = True
        for line in RAILS[43][1] if number == 43 else ():
            for (a, b), (c, d) in zip(line, line[1:]):
                for t in np.linspace(0, 1, 24):
                    m[int(b + (d - b) * t), int(a + (c - a) * t)] = True


def level(m, x, y):
    _, (l, t, r, b), (il, it, ir, ib), h, (sl, st, sr, sb) = m
    side = np.minimum.reduce([np.clip(q, 0, 1) for q in ((x - l) / (il - l), (r - x) / (r - ir), (y - t) / (it - t), (b - y) / (b - ib))])
    on = (x >= sl) & (x <= sr) & (y >= st)
    return h * np.where(on, np.clip((sb - y) / (sb - st), 0, 1), side)


def seats(number):
    return {(x, y): float(level(m, np.float64(x + .5), np.float64(y + .5))) for m in MOUNDS.get(number, ()) for l, t, r, b in m[0] for y in range(t, b) for x in range(l, r)}


def ground(place, pad):
    for x, y in squares(place.site):
        place.hole[y + pad, x + pad] = True


def build(place, pad):
    if place.site not in MOUNDS and place.number not in RAILS:
        return []
    kit = Kit(place)
    for m in MOUNDS.get(place.site, ()):
        foot, top, steps = m[1], m[2], m[4]
        for l, t, r, b in m[0]:
            if not place.own[t + pad, l + pad]:
                continue
            cut = lambda lo, hi, more: sorted({*np.linspace(lo, hi, (hi - lo) * N + 1).round(4), *(q for q in more if lo < q < hi)})
            xs, ys = cut(l, r, (foot[0], foot[2], top[0], top[2], steps[0], steps[2], steps[0] - .01, steps[2] + .01)), cut(t, b, (foot[1], foot[3], top[1], top[3], steps[1], steps[3]))
            if place.number == 31:                        # the shade between it and its steps
                kit.face([(l, .002, t), (l, .002, b), (r, .002, b), (r, .002, t)], (3.95, 22.5))
            for y0, y1 in zip(ys, ys[1:]):
                for x0, x1 in zip(xs, xs[1:]):
                    spot = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                    kit.face([(x, float(level(m, np.float64(x + (mx - x) * 1e-3), np.float64(y + (my - y) * 1e-3))), y) for x, y in spot], spot)
    if place.number in RAILS:
        high, lines, (u0, v0, u1, v1) = RAILS[place.number]
        for line, base in [*((q, high) for q in lines), *((q, 0.0) for q in RAILS_LOW.get(place.number, ()))]:
            for (a, b), (c, d) in zip(line, line[1:]):
                l, r, t, f = min(a, c) - WIDE, max(a, c) + WIDE, min(b, d) - WIDE, max(b, d) + WIDE
                h, art = base + TALL + (.004 if a == c else 0), [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]
                kit.face([(l, h, t), (l, h, f), (r, h, f), (r, h, t)], [(l, t), (l, f), (r, f), (r, t)])
                for p in (((l, f), (r, f)), ((r, t), (l, t)), ((l, t), (l, f)), ((r, f), (r, t))):
                    (x0, z0), (x1, z1) = p
                    kit.face([(x0, h, z0), (x0, base - .02, z0), (x1, base - .02, z1), (x1, h, z1)], art)
    return kit.out
