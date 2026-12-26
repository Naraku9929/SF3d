"""The propellers on the floor of a workshop in Bustoke (map 7): a hub and four slanted blades, a little above the boards. Places are in squares."""
import numpy as np

from changer import Kit

NUMBER = 7
SPOTS = ((59, 3), (57, 5))                                # each drawn within one square, seen from above
HUB, HIGH, SLANT = .075, .17, .055
BLADES = (((1, 0), 10), ((0, 1), 11), ((-1, 0), 10), ((0, -1), 11))
SMALL = (np.s_[:8, 15:], np.s_[16:, :8])                  # loose bits drawn in the same square stay on the floor


def mark(place, kind):
    for x, y in SPOTS:
        kind[y, x] = 0
        place.counter[y, x] = place.refloor[y, x] = True


def floor(right, art, sq=24):
    for x, y in SPOTS:
        at = np.s_[y * sq : y * sq + sq, x * sq : x * sq + sq]
        for part in SMALL:
            right[at][part] = art[at][part]


def build(place, pad):
    kit = Kit(place)
    for x, y in SPOTS:
        if not place.own[y + pad, x + pad]:
            continue
        spot = lambda u, v: (x + u / 24, y + v / 24)      # pixels of the square
        c, dark = np.array([x + 11.5 / 24, 0, y + 11.5 / 24]), spot(12.5, 5.5)
        for d, _ in BLADES:
            d = np.array([d[0], 0, d[1]], float)
            s = np.array([-d[2], 0, d[0]])                # across the blade
            along = lambda r, w: c + d * r + s * w + (0, HIGH + SLANT * w / .09, 0)
            px = lambda r, w: (x + 11.5 / 24 + d[0] * r + s[0] * w * .65, y + 11.5 / 24 + d[2] * r + s[2] * w * .65)
            top = [along(.13, -.07), along(.13, .07), along(.38, .09), along(.38, -.09)]
            art = [px(.17, -.09), px(.17, .09), px(.38, .09), px(.38, -.09)]
            tip = [along(.38, -.09), along(.38, .09), along(.47, .02), along(.47, -.02)]
            light = [spot(10.5, 5.5)] * 4
            low = np.array((0, .035, 0))
            root = [along(0, -.03), along(0, .03), along(.13, .07), along(.13, -.07)]
            for p, t in ((top, art), (tip, light), (root, [dark] * 4)):
                if np.cross(p[1] - p[0], p[2] - p[0])[1] < 0:
                    p, t = p[::-1], t[::-1]
                kit.face(p, t)
                kit.face([q - low for q in p[::-1]], dark)
            rim = [along(.13, -.07), along(.38, -.09), along(.47, -.02), along(.47, .02), along(.38, .09), along(.13, .07)]
            for a, b in zip(rim, rim[1:]):
                q = [a, a - low, b - low, b]
                out = np.cross(q[1] - q[0], q[3] - q[0])
                kit.face(q if out @ ((a + b) / 2 - along(.28, 0)) > 0 else q[::-1], dark)
        ring = [np.array((np.cos(k) * HUB, 0, np.sin(k) * HUB)) for k in np.arange(8) * np.pi / 4]
        up = np.array((0, HIGH + .08, 0))
        for i, (a, b) in enumerate(zip(ring, ring[1:] + ring[:1])):
            kit.face([c + b + up, c + b, c + a, c + a + up][::-1] if np.cross(-up, a - b) @ (a + b) < 0 else [c + b + up, c + b, c + a, c + a + up], spot(11.5, 5.5) if i % 4 < 2 else dark)
            kit.face([c + up * 1.12, c + b * .98 + up, c + a * .98 + up, c + up * 1.12], spot(10.5, 5.5) if i in (4, 5) else spot(11.5, 5.5))
    return kit.out


ENGINE = {(61, 5): (0x2B2, 0x1C8), (61, 4): (0x2AF, 0x26)}  # the engine on the table: its picture, and that square without it
KEPT = (161, 5)                                           # its drawing is kept under a square that is not on the map
PIECES = {(NUMBER, *KEPT): 0x2B2}


def bare(a):
    """The room without the engine, which stands there only until the story takes it away."""
    for (x, y), (old, new) in ENGINE.items():
        if a[y, x] & 0x3FF == old:
            a[y, x] = a[y, x] & 0xFC00 | new
    return a


def engine(place, pad):
    """A ribbed block with a round cover before it, on the table."""
    x, y = 61, 5
    if not (place.engine and place.own[y + pad, x + pad]):
        return []
    kit = Kit(place, lambda u, v: place.kept_at(place.kept[KEPT]))
    up = float(place.box[y + pad, x + pad])
    px = lambda l, t, r, b: (x + l / 24, y + t / 24, x + r / 24, y + b / 24)
    dark = tuple(np.add(place.kept_at(place.kept[KEPT]), (3.5 / 24, 16.5 / 24)))
    kit.box(x + .06, x + .6, up, up + .42, y + .12, y + .5, px(1, 0, 14, 10), px(1, 0, 14, 10), dark)
    kit.tube([(x + .33, up + .2, y + .5), (x + .33, up + .2, y + .72)], .2, 10, lambda n: (dark,) * 4)
    ring = [(x + .33 + .2 * np.cos(k), up + .2 + .2 * np.sin(k), y + .72) for k in np.arange(10) * np.pi / 5]
    art = [tuple(np.add(place.kept_at(place.kept[KEPT]), ((8 + 5 * np.cos(k)) / 24, (14.5 - 5 * np.sin(k)) / 24))) for k in np.arange(10) * np.pi / 5]
    c = tuple(np.add(place.kept_at(place.kept[KEPT]), (8 / 24, 14.5 / 24)))
    for i in range(10):
        j = (i + 1) % 10
        kit.face([(x + .33, up + .2, y + .74), ring[i], ring[j], (x + .33, up + .2, y + .74)], [c, art[i], art[j], c])
    return kit.out
