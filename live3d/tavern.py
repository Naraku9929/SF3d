"""The bar of Guardiana: its drinks cabinet is a piece of furniture like the shelves beside it, and the table with the red cloth stands by itself."""
import numpy as np

NUMBERS = (2, 3)
CABINET = [(37, 7), (38, 7)]                             # its squares; it goes on for 8 picture rows on the floor below
ROOM = (34, 8, 40, 9)                                     # the floor behind the counter, on which the backs of both are drawn
TABLE = (34, 9)
HIGH = .62
PX = 1 / 24


def mark(number, counter, refloor):
    if number in NUMBERS:
        x, y = TABLE
        counter[y, x] = refloor[y, x] = True
        x0, y0, x1, y1 = ROOM
        refloor[y0:y1, x0:x1] = True


def build(place):
    if place.number not in NUMBERS or place.room:
        return []
    from furniture import _solid
    from townview import PAD
    x, y = TABLE
    j, i = y + PAD, x + PAD
    if place.cover[j, i] or not place.own[j, i]:
        return []
    place.box[j, i] = HIGH
    cloth = (x + 1.2 * PX, y + 5.1 * PX, x + 22.8 * PX, y + 22.9 * PX)       # hanging down, and the legs below it
    x0, x1, z0, z1 = x + .05, x + .93, y + .02, y + .84
    out = _solid(place, x0, x1, 0, HIGH, z0, z1, {"front": cloth, "back": cloth, "left": cloth, "right": cloth,
                                                  "top": (x + 1.2 * PX, y - 6.9 * PX, x + 15.8 * PX, y + 4.9 * PX)})
    # the kettle: turned round its middle, with the colours the drawing has from top to bottom
    spot = lambda a, b: (x + (a + .5) * PX, y + (b + .5) * PX)
    white, light, dark, black = spot(18, 3), spot(20, 3), spot(19, 6), spot(16, 3)
    rings = [(.27, 0, black), (.24, .03, black), (.215, .03, white), (.17, .10, white), (.10, .13, light), (.04, .10, dark), (0, .07, dark)]
    cx, cz, n = x + .70, y + .55, 10
    turn = np.linspace(0, 2 * np.pi, n + 1)
    P, T = [], []
    for (h0, r0, _), (h1, r1, tone) in zip(rings, rings[1:]):
        for a, b in zip(turn, turn[1:]):
            at = lambda t, r, h: (cx + r * np.sin(t), HIGH + h, cz + r * np.cos(t))
            P.append((at(a, r0, h0), at(a, r1, h1), at(b, r1, h1), at(b, r0, h0)))
            T.append([place.uv(np.float32(tone[0]), np.float32(tone[1]))] * 4)
    return out + [place._facing(np.array(P, np.float32), np.array(T, np.float32))]


# Beds whose headboards are drawn on a wall that has moved back (townview._step_back): the squares of wall
BEDS = {2: [(23, 18)], 3: [(23, 18)], 6: [(48, 4), (52, 16), (48, 28), (49, 28)]}
PLAIN = {**{k: {(22, 18): (24, 20), (23, 18): (24, 20)} for k in (2, 3)}, 6: {(48, 4): (49, 4), (52, 16): (51, 16), (48, 28): (51, 16), (49, 28): (49, 4)}}       # and plain wall for them


def heads(number, behind):
    """The wall gets a plain picture there, and the drawing is kept for the bed."""
    for x, y in BEDS.get(number, ()):
        behind[y, x] = True
    if number in WARDROBES:
        x, y = WARDROBES[number][:2]
        behind[y + 1, x] = True


def boards(place):
    from furniture import CHEST, _solid, tones
    from townview import PAD
    out = []
    for x, y in BEDS.get(place.number, ()):
        if place.cover[y + 1 + PAD, x + PAD] or not place.own[y + 1 + PAD, x + PAD]:
            continue
        X, Y = place.kept_at(place.kept[x, y])
        wood, edge, _ = tones(place)
        out += _solid(place, x + .05, x + .95, CHEST - .02, CHEST + .28, y + .97, y + 1.04, {
            "front": (X + .05, Y + 17.05 * PX, X + .95, Y + 23.9 * PX), "back": wood, "left": edge, "right": edge, "top": edge})
        out += _solid(place, x + .05, x + .95, 0, CHEST - .02, y + .97, y + 1.04, {"back": wood, "left": edge, "right": edge})
    return out


def clean(number, left, right):
    """Two rooms over Rindo: the floor under a stool, and the edge of the carpet behind a table that covers it."""
    at = lambda x, y: np.s_[y * 24 : y * 24 + 24, x * 24 : x * 24 + 24]
    if number in NUMBERS:                                 # no carpet under the wardrobe and the bed beside it, nor under the wall in front
        for x, y in ((22, 19), (23, 19), (22, 22), (23, 22)):
            right[at(x, y)] = left[at(25, 21)]
    if number != 6:
        return
    right[at(49, 8)] = left[at(49, 5)]
    edge = np.tile(left[at(51, 30)][:, :8], (1, 3))
    for x in (49, 50):
        right[at(x, 30)] = edge
    for x in (53, 54):                                    # nothing but floor under the wall in that corner
        right[at(x, 33)] = left[at(52, 32)]


# Wardrobes drawn on a wall. Map: column, row of the wall's top, and in picture rows from there: its top, its front, its foot
WARDROBES = {2: (22, 17, 16, 32, 63), 3: (22, 17, 16, 32, 63), 16: (16, 36, 25, 40, 64)}


def stand(number, counter, refloor):
    if number in WARDROBES:
        x, y = WARDROBES[number][:2]
        counter[y + 2, x] = refloor[y + 2, x] = True


def wardrobe(place):
    if place.number not in WARDROBES or place.room:
        return []
    from furniture import TALL, _solid
    from townview import PAD
    x, y, a, b, c = WARDROBES[place.number]
    j, i = y + 2 + PAD, x + PAD
    if place.cover[j, i] or not place.own[j, i]:
        return []

    def strips(r0, r1):
        """Where that part of the drawing is now, square by square: first and last picture row, and the place of its square."""
        for q in range(r0 // 24, (r1 - 1) // 24 + 1):
            X, Y = place.kept_at(place.kept[x, y + q]) if (x, y + q) in place.kept else (x, y + q)
            yield max(r0, q * 24), min(r1, q * 24 + 24), X, Y - q
    x0, x1, z1, high = x + 1 * PX, x + 23 * PX, y + (c + 1) * PX, (c - b) * TALL
    z0 = float(place.Z1[y + PAD, i])
    X, Y = place.kept_at(place.kept[x, y + 1])
    side = (X + 2.5 * PX, Y + 21.5 * PX)
    place.box[j, i] = high
    out = _solid(place, x0, x1, 0, high, z0, z1, {"back": side, "left": side, "right": side})
    for r0, r1, X, Y in strips(a, b):
        z = [z0 + (z1 - z0) * (r - a) / (b - a) for r in (r0, r1)]
        out += _solid(place, x0, x1, 0, high, *z, {"top": (X + 1.1 * PX, Y + (r0 + .1) * PX, X + 22.9 * PX, Y + (r1 - .1) * PX)})
    for r0, r1, X, Y in strips(b, c):
        h = [high * (c - r) / (c - b) for r in (r1, r0)]
        out += _solid(place, x0, x1, *h, z0, z1, {"front": (X + 1.1 * PX, Y + (r0 + .1) * PX, X + 22.9 * PX, Y + (r1 - .1) * PX)})
    return out
