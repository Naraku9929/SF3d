"""The castle on the overworld, 2 x 2 squares: four round towers, walls with a gate between them, and the keep in the yard.

The drawing shows all of these from above and in front, so each part takes its picture from its own place in it. Rows and
columns below are pixels of that drawing (48 x 48).
"""
import numpy as np

SQ = 24
DRAWN = 18, 21, 5                                          # map and square where it is drawn; every castle uses the same drawing
WALL, TOWER, KEEP, YARD = 0.86, 1.12, 1.5, 0.34            # heights, in squares
YARD_AT, SLATE, PALE, DARK = (20, 8), (24, 16), (24, 4), (24, 14)   # one pixel each of the yard, the stone, the light edge, and black
STONE = (1, 27, 7, 45)                                     # the stones of a tower: left, top, right, bottom


def build(place, x, y):
    out = []
    pic = lambda c, r: place.uv(np.float32(2 * place.w + c / SQ), np.float32(r / SQ))

    def face(p, t):
        """t: a part of the drawing (left, top, right, bottom), or one pixel for a plain colour"""
        if len(t) == 2:
            q = [pic(t[0] + 0.5, t[1] + 0.5)] * 4
        else:
            l, u, r, d = t
            q = [pic(l, u), pic(l, d), pic(r, d), pic(r, u)]
        out.append(place._facing(np.array([p], np.float32) + np.array([x, 0, y], np.float32), np.array([q], np.float32)))

    def block(x0, x1, z0, z1, lo, hi, front=None, side=STONE, top=SLATE):
        def across(a, b, length, put):                     # the stones go on along a wall instead of being stretched
            n = max(1, int(round(length / 0.34)))
            for k in range(n):
                put(a + (b - a) * k / n, a + (b - a) * (k + 1) / n)
        if front:
            face([(x0, hi, z1), (x0, lo, z1), (x1, lo, z1), (x1, hi, z1)], front)
        else:
            across(x0, x1, x1 - x0, lambda a, b: face([(a, hi, z1), (a, lo, z1), (b, lo, z1), (b, hi, z1)], side))
        across(x1, x0, x1 - x0, lambda a, b: face([(a, hi, z0), (a, lo, z0), (b, lo, z0), (b, hi, z0)], side))
        across(z0, z1, z1 - z0, lambda a, b: face([(x0, hi, a), (x0, lo, a), (x0, lo, b), (x0, hi, b)], side))
        across(z1, z0, z1 - z0, lambda a, b: face([(x1, hi, a), (x1, lo, a), (x1, lo, b), (x1, hi, b)], side))
        face([(x0, hi, z0), (x0, hi, z1), (x1, hi, z1), (x1, hi, z0)], top)

    def teeth(x0, x1, z0, z1, h, size=0.085, high=0.09):
        """Battlements along a line, each with a light top."""
        far = max(x1 - x0, z1 - z0)
        n = max(2, int(round(far / (size * 2))))
        for k in range(n):
            t = (k + 0.5) / n
            cx, cz = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
            s = size / 2
            block(cx - s, cx + s, cz - s, cz + s, h, h + high, SLATE, SLATE, PALE)

    f, b, l, r = 1.80, 0.32, 0.20, 1.80                    # the middle of the four walls
    # the yard, on a plinth
    block(l, r, b, f, 0.0, YARD, top=YARD_AT)
    # the walls: the front with its gate, the others of the towers' stone
    w = 0.10
    block(l, r, f - w, f + w, 0.0, WALL, front=(8.5, 28, 39.5, 47))
    block(l, r, b - w, b + w, 0.0, WALL)
    block(l - w, l + w, b, f, 0.0, WALL)
    block(r - w, r + w, b, f, 0.0, WALL)
    for q in ((l, r, f + w - .05, f + w - .05), (l, r, b - w + .05, b - w + .05), (l - w + .05, l - w + .05, b, f), (r + w - .05, r + w - .05, b, f)):
        teeth(*q, WALL)
    # the keep: its front with the two windows, and the wall below that from the foot of the same picture
    k = (0.56, 1.44, 0.42, 1.12)
    block(*k, YARD, KEEP, front=(13, 14, 35, 23), top=YARD_AT)
    x0, x1, z0, z1 = k
    for q in ((x0, x1, z1 - .045, z1 - .045), (x0, x1, z0 + .045, z0 + .045), (x0 + .045, x0 + .045, z0 + .1, z1 - .1), (x1 - .045, x1 - .045, z0 + .1, z1 - .1)):
        teeth(*q, KEEP)
    # the towers
    n = 10
    a = np.linspace(0, 2 * np.pi, n + 1) + np.pi / n
    for cx, cz in ((l, f), (r, f), (l, b), (r, b)):
        ring = lambda q, h: (cx + q * np.sin(a[k]), h, cz + q * np.cos(a[k]))
        left = cx < 1
        for k in range(n):
            ring2 = lambda q, h, k=k: ((cx + q * np.sin(a[k]), h, cz + q * np.cos(a[k])), (cx + q * np.sin(a[k + 1]), h, cz + q * np.cos(a[k + 1])))
            u = (0.5, 4.2) if k % 2 else (4.2, 7.9)
            u = u if left else (u[0] + 39.6, u[1] + 39.6)
            (p, q), (s, t) = ring2(0.18, TOWER), ring2(0.20, 0.0)
            face([p, s, t, q], (u[0], 28, u[1], 46))
            (p, q), (s, t) = ring2(0.225, TOWER + 0.13), ring2(0.225, TOWER)
            face([p, s, t, q], SLATE if k % 2 else DARK)
            (p, q), (s, t) = ring2(0.225, TOWER), ring2(0.18, TOWER - 0.06)
            face([p, s, t, q], SLATE)
            (p, q), (s, t) = ring2(0.225, TOWER + 0.13), ring2(0.15, TOWER + 0.13)
            face([s, p, q, t], PALE)
            (p, q), (s, t) = ring2(0.15, TOWER + 0.13), ring2(0.15, TOWER + 0.05)
            face([q, t, s, p], DARK)
            (p, q) = ring2(0.15, TOWER + 0.05)
            m = (cx, TOWER + 0.05, cz)
            face([m, p, q, m], YARD_AT)
    return out
