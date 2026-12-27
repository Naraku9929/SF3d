"""Wooden fences: round posts and two rails between them, which one can look through. The lines they stand on are where the feet of the
posts are drawn."""
import numpy as np

from abbey import Faces, art


def _paddock(x, z, wide, gap):
    """A fenced piece of grass, open at the front: its left back corner, how wide it is, and from where to where its front is open."""
    r, f = x + wide, z + 4
    out = [[(x, z), (r, z)], [(x, f), (x + gap[0], f)], [(x + gap[1], f), (r, f)]]
    return out + [[(u, z), (u, z + .97), (u, z + 2.97), (u, f)] for u in (x, r)]


_ROAD = ((25, 35), [[(25.16, 35.88), (30.84, 35.88)], [(31.16, 36.88), (33.84, 36.88)], [(36.16, 36.88), (38.84, 36.88)]],
         [(25, 35, 31, 36), (31, 36, 34, 37), (36, 36, 39, 37)])
# map -> the square whose picture shows the left end of a fence, the lines, the squares they are drawn on
FENCES = {2: _ROAD, 3: _ROAD,
          9: ((26, 8), _paddock(26.49, 8.88, 6.0, (2.33, 4.67)), [(26, 8, 33, 9), (26, 9, 27, 12), (32, 9, 33, 12), (26, 12, 29, 13), (31, 12, 33, 13)]),
          10: ((32, 27), _paddock(32.49, 27.88, 7.0, (2.33, 3.67)), [(32, 27, 40, 28), (32, 28, 33, 31), (39, 28, 40, 31), (32, 31, 35, 32), (36, 31, 40, 32)])}
# map -> the square whose picture shows it, the left and right end and the line of a fence of close pickets, the squares it is drawn on
PICKETS = {9: ((18, 5), 17.0, 22.95, 5.88, (17, 5, 23, 6))}
HIGH, POST, RAIL, FAR = .82, .085, .03, 1.5               # how high; half as thick; so far apart at most


def mark(number, site, *masks):
    for x0, y0, x1, y1 in FENCES.get(site, ((), (), ()))[2]:
        for m in masks:
            m[y0:y1, x0:x1] = True
    if number in PICKETS:
        x0, y0, x1, y1 = PICKETS[number][4]
        for m in masks:
            m[y0:y1, x0:x1] = True


def build(place, pad):
    return _fence(place, pad) + _pickets(place, pad)


def _pickets(place, pad):
    if place.number not in PICKETS or not place.own[PICKETS[place.number][0][1] + pad, PICKETS[place.number][0][0] + pad]:
        return []
    (u, v), left, right, z, _ = PICKETS[place.number]
    k, s = Faces(place), 1 / 24
    wood = art(u + 2 * s, v + 4 * s, u + 5 * s, v + 21 * s)
    for lo, hi in ((.24, .33), (.62, .71)):
        pic = art(u + 5.2 * s, v + 6.2 * s, u + 7.8 * s, v + 8.8 * s)
        k.box(left, right, lo, hi, z - .075, z - .035, pic, pic, pic)
    x = left + 3.5 * s
    while x < right:
        k.box(x - .065, x + .065, 0, .9, z - .035, z + .035, art(u + 3 * s, v + s, u + 4.9 * s, v + 1.9 * s), wood, wood)
        x += 8 * s
    return k.done()


def _fence(place, pad):
    if place.site not in FENCES:
        return []
    (u, v), lines, _ = FENCES[place.number]
    if not place.own[v + pad, u + pad]:
        return []
    k = Faces(place)
    edge = .16 if place.number < 4 else .49               # where the first post stands in that picture
    post, cap = art(u + edge - .09, v + .10, u + edge + .09, v + .84), (u + edge, v + .06)
    rails = [((.60, .72), art(u + edge + .18, v + .15, u + .98, v + .30)), ((.28, .40), art(u + edge + .18, v + .48, u + .98, v + .63))]
    done = set()
    for line in lines:
        for a, b in zip(line, line[1:]):
            a, b = np.array(a), np.array(b)
            n = max(1, int(np.ceil(np.abs(b - a).max() / FAR)))
            for i in range(n + 1):
                x, z = a + (b - a) * i / n
                if (round(x, 2), round(z, 2)) not in done:
                    done.add((round(x, 2), round(z, 2)))
                    k.box(x - POST, x + POST, 0, HIGH, z - POST, z + POST, cap, post, post)
                if i == n:
                    continue
                X, Z = a + (b - a) * (i + 1) / n
                for (lo, hi), pic in rails:
                    if X > x:
                        k.box(x, X, lo, hi, z - RAIL, z + RAIL, (pic[0], (pic[0][0], pic[0][1] + .05), (pic[2][0], pic[0][1] + .05), pic[3]), pic, pic)
                    else:
                        k.box(x - RAIL, x + RAIL, lo, hi, z, Z, pic[0], pic, pic)
    return k.done()
