"""The great hall of Alterone Castle: walkways one step lower than the hall, with ramps down to them, channels of water lower
still, a waterfall, and four statues of sea serpents.

The drawing shows how deep it goes: the stones of an edge are 24 pixels high down to a walkway and 32 down to the water.
"""
import numpy as np

SQ = 24
NUMBER = 5
WALK, WATER_AT, TANK = -1.0, -4 / 3, 1.5                   # heights: the walkways, the water, and the basin the fall comes from
# W water, L walkway, S ramp; row by row, from column 5
HALL = {13: "                        WSW", 14: "                        WSW", 15: "                        WLL",
        16: "     L                  LLL", 17: "  WLLWLLLSW             LLL", 18: "  WLLWLLLSW             LLL", 19: "  WWWWWWLLW             WLL",
        20: "   WWWWWWWW             WWL", 21: "                         WL", 22: "                         WL", 23: "WW                       WL",
        24: "WWWWWWSSW         WSSWWWWWL", 25: "LWWWWWSSW         WSSWWWWWL", 26: "LLLLLLLLW         WLLLLLLLL", 27: "WWWWWWWWW         WWWWWWWWW",
        28: "WWWWWWWWW         WWWWWWWWW", 29: "wwwwwwwww         wwwwwwwww"}
RAMPS = [(11, 24), (12, 24), (14, 17), (24, 24), (25, 24), (30, 13)]                    # two squares each
FALL, STONE = 10, (7, 24)                                  # its column; three squares of stones, for the sides nobody has drawn
SERPENTS = [(16, 21, 1), (20, 21, -1), (16, 25, 1), (20, 25, -1)]                      # and which way each looks
BARE = [((16, 20), (17, 20)), ((20, 20), (17, 20)), ((16, 24), (16, 23)), ((20, 24), (20, 23)), ((19, 21), (18, 21)), ((19, 22), (18, 22)),
        ((19, 25), (18, 25)), ((19, 26), (18, 26)), ((16, 21), (16, 23)), ((20, 21), (20, 23)), ((16, 25), (16, 23)), ((20, 25), (20, 23))]
# The chain in the dragon's head: the fall dries up and uncovers a door. The game does it by changing the blocks of the fall's own squares:
# the block behind the planks -> how low the water still hangs; the last one is the door standing open
DRY = {0x348: -.92, 0x349: -.25, 0x34A: .4, 0x183: 1.05, 0x33: 9.0}
STILL = {0x345: 1.05, 0x346: 1.2, 0x347: 1.4}              # with the door in full view, the block above it tells
PIECES = {(NUMBER, 950 + i, 0): k for i, k in enumerate((0x2F9, 0x183, 0x182, 0x344))}
RUNS = 0.3                                                 # and that it is water falling (see townscene.py)
OFF = 0.5                                                  # length of a normal down here: tells the shader that this is not under water


def cells():
    return {(x + 5, y): c.upper() for y, row in HALL.items() for x, c in enumerate(row) if c != " "}


def levels(shape, pad):
    """Which squares are not at the height of the hall, and how high one stands there."""
    hole, sunk = np.zeros(shape, bool), np.zeros(shape, np.float32)
    for (x, y), c in cells().items():
        hole[y + pad, x + pad] = True
        sunk[y + pad, x + pad] = WALK
    for x, y in RAMPS:
        sunk[y + pad, x + pad], sunk[y + 1 + pad, x + pad] = WALK / 4, WALK * 3 / 4
    return hole, sunk


def open_squares(shape):
    """Nothing stands up on these: the hall's own squares, and those of the statues."""
    m = np.zeros(shape, bool)
    for x, y in cells():
        m[y, x] = y < 28 and (x, y) != (FALL, 16)
    for x, y, _ in SERPENTS:
        m[y - 1 : y + 2, x] = True
    return m


def water(place, pad):
    """Where the water of the hall lies, four samples to a square."""
    m = np.zeros((place.H, place.W), bool)
    for (x, y), c in cells().items():
        m[y + pad, x + pad] = c == "W"
    m &= place.own
    place.low[m] = WATER_AT + 0.25
    b = np.repeat(np.repeat(m, 4, 0), 4, 1)
    u, v = (9.5 + pad) / place.W, (20.5 + pad) / place.H   # a place where it is deep
    p = []
    for x0, z0, x1, z1 in ((9, 13.9, 12, 16.36), (10, 16.36, 11, 16.98)):
        p += [(x, TANK, z, 0, 1, 0, u, v) for x, z in ((x0, z0), (x0, z1), (x1, z1), (x0, z0), (x1, z1), (x1, z0))]
    place.open_sea = np.array(p, np.float32) if place.own[14 + pad, 10 + pad] else np.zeros((0, 8), np.float32)
    return np.where(b, 1.0, place.bank)


def floor(place, right):
    """The carpet and the floor without the statues that are drawn over them."""
    at = lambda q: right[q[1] * SQ : q[1] * SQ + SQ, q[0] * SQ : q[0] * SQ + SQ]
    plain = {b: at(b).copy() for _, b in BARE}
    side = {x: at((x, 23)).copy() for x in (16, 20)}
    for a, b in BARE:
        at(a)[:] = plain[b]
    for x in (16, 20):
        for y in (22, 26):
            at((x, y))[:10] = side[x][:10]


def build(place, pad):
    out, C = [], cells()
    own = lambda x, y: place.own[y + pad, x + pad]

    def face(p, t, flag=OFF):
        q = place._facing(np.array([p], np.float32), np.array([[place.uv(np.float32(a), np.float32(b)) for a, b in t]], np.float32))
        q[:, 3:6] *= flag
        out.append(q)

    e = 0.02
    level = lambda x, y: {"W": WATER_AT, "L": WALK}.get(C.get((x, y)), 0.0)
    def height(x, y, z):                                   # of the edge of a square at its back (z 0) or front (1)
        if C.get((x, y)) != "S":
            return level(x, y)
        first = (x, y) in RAMPS
        return WALK * ((0 if first else 0.5) + 0.5 * z)

    for (x, y), c in C.items():
        if not own(x, y):
            continue
        if y == 29:                                        # under the wall; only its inner side can be seen
            z = float(place.Z0[28 + pad, x + pad]) - 0.012
            u = STONE[0] + x % 3
            h = WATER_AT - 0.45
            face([(x, h, 29), (x, h, z), (x + 1, h, z), (x + 1, h, 29)], [(u + e, STONE[1] + e), (u + e, STONE[1] + .3), (u + 1 - e, STONE[1] + .3), (u + 1 - e, STONE[1] + e)], 1.0)
            for q, k in ((x - 1, x + .012 * bool(place.raised[28 + pad, x - 1 + pad])), (x + 1, x + 1 - .012 * bool(place.raised[28 + pad, x + 1 + pad]))):
                if (q, y) not in C:
                    p = [(k, 0, 29), (k, h, 29), (k, h, z), (k, 0, z)]
                    face(p if q < x else p[::-1], [(u + e, STONE[1] + e), (u + e, STONE[1] + 1.3), (u + .3, STONE[1] + 1.3), (u + .3, STONE[1] + e)] if q < x else [(u + .3, STONE[1] + e), (u + .3, STONE[1] + 1.3), (u + e, STONE[1] + 1.3), (u + e, STONE[1] + e)])
            face([(x + 1, 0, z), (x + 1, WATER_AT - .4, z), (x, WATER_AT - .4, z), (x, 0, z)], [(u + 1 - e, STONE[1] + e), (u + 1 - e, STONE[1] + 1.3), (u + e, STONE[1] + 1.3), (u + e, STONE[1] + e)])
            continue
        if c == "S":
            a, b = height(x, y, 0), height(x, y, 1)
            face([(x, a, y), (x, b, y + 1), (x + 1, b, y + 1), (x + 1, a, y)], [(x + e, y + e), (x + e, y + 1 - e), (x + 1 - e, y + 1 - e), (x + 1 - e, y + e)])
        elif c == "L":
            if (x, y) != (31, 15):                         # a staircase
                u, v = (12, 18) if y == 17 and x < 14 or (x, y) in ((8, 18), (9, 18), (11, 18)) else (30, y) if x == 29 else (x, y)
                X = u + place.w                            # where stones or things are drawn on it: its plain floor
                face([(x, WALK, y), (x, WALK, y + 1), (x + 1, WALK, y + 1), (x + 1, WALK, y)], [(X + e, v + e), (X + e, v + 1 - e), (X + 1 - e, v + 1 - e), (X + 1 - e, v + e)])
        else:
            u, v, h = STONE[0] + x % 3, STONE[1], WATER_AT - 0.45
            face([(x, h, y), (x, h, y + 1), (x + 1, h, y + 1), (x + 1, h, y)], [(u + e, v + e), (u + e, v + 1 - e), (u + 1 - e, v + 1 - e), (u + 1 - e, v + e)], 1.0)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):  # the sides, wherever the next square is higher
            n = x + dx, y + dy
            if n == (10, 16) and c == "W":
                continue
            ends = ((0, 0), (0, 0)) if dy < 0 else ((1, 1), (1, 1)) if dy > 0 else ((0, 0), (1, 1))
            low = [height(x, y, k) for k, _ in ends]
            high = [height(*n, 1 - k if dy else k) for k, _ in ends]
            if max(high[0] - low[0], high[1] - low[1]) < 0.01:
                continue
            low = [min(a, b) - (0.4 if c == "W" else 0) for a, b in zip(low, high)]
            u, v = (x, y) if dy < 0 and c != "S" else (STONE[0] + (x + y) % 3, STONE[1])
            a, b = ((x, y), (x + 1, y)) if dy < 0 else ((x + 1, y + 1), (x, y + 1)) if dy > 0 else ((x, y), (x, y + 1)) if dx < 0 else ((x + 1, y + 1), (x + 1, y))
            if place.raised[n[1] + pad, n[0] + pad]:       # just in front of a wall that stands there
                a, b = ((v[0] - dx * .012, v[1] - dy * .012) for v in (a, b))
            if dx > 0:
                low, high = low[::-1], high[::-1]
            down = lambda h: v + min(max(max(high) - h, e), 1.32)
            face([(a[0], high[0], a[1]), (a[0], low[0], a[1]), (b[0], low[1], b[1]), (b[0], high[1], b[1])],
                 [(u + e, down(high[0])), (u + e, down(low[0])), (u + 1 - e, down(low[1])), (u + 1 - e, down(high[1]))])
    if own(FALL, 17):
        x, z, top = FALL, 16.985, TANK + 0.01
        above, behind = place.fall
        hangs = STILL.get(above, DRY.get(behind))
        if hangs is not None:
            passage(place, face, x, hangs, behind == 0x33)
        for k in range(3 if hangs is None else 0):         # the falling water, and the two planks before it
            hi, lo = top + (WATER_AT - top) * k / 3, top + (WATER_AT - top) * (k + 1) / 3
            face([(x, hi, z), (x, lo, z), (x + 1, lo, z), (x + 1, hi, z)], [(x + e, 15 + k + e), (x + e, 16 + k - e - (0.68 if k == 2 else 0)), (x + 1 - e, 16 + k - e - (0.68 if k == 2 else 0)), (x + 1 - e, 15 + k + e)], RUNS)
        for a, b in ((8.6, 15.6), (16.6, 23.4)):
            block(face, x - .3, x + 1.3, WALK + .01, WALK + .07, 18 + a / SQ, 18 + b / SQ, (x + .1, 18 + a / SQ, x + .9, 18 + b / SQ), (x + .5, 18 + 23.6 / SQ))
    for x, y, way in SERPENTS:
        if own(x, y):
            place.box[y + pad, x + pad] = 1.0
            serpent(place, out, x, y, way)
    return out


def passage(place, face, x, hangs, is_open):
    """The door behind the fall, two squares high, in a wall of stone up to the basin, and what is left of the water before it."""
    fall, door, stone, rim = (place.kept_at(place.kept[950 + i, 0]) for i in range(4))
    z, sill, top, edge, back, e = 17.012, WALK + .012, WALK + 1.9, TANK + .01, 16.1, .02
    pic = lambda q, l, t, r, b: [(q[0] + l, q[1] + t), (q[0] + l, q[1] + b), (q[0] + r, q[1] + b), (q[0] + r, q[1] + t)]
    front = lambda hi, lo, z: [(x, hi, z), (x, lo, z), (x + 1, lo, z), (x + 1, hi, z)]
    face(front(edge, top, z), pic(stone, e, e, 1 - e, edge - top))
    if is_open:
        black = [(door[0] + .03, door[1] + .04)] * 4
        face(front(top, sill, back), black)
        face([(x + .01, top, z), (x + .01, sill, z), (x + .01, sill, back), (x + .01, top, back)], pic(stone, e, e, 1 - e, 1 - e))
        face([(x + .99, top, back), (x + .99, sill, back), (x + .99, sill, z), (x + .99, top, z)], pic(stone, e, e, 1 - e, 1 - e))
        face([(x, top, z), (x, top, back), (x + 1, top, back), (x + 1, top, z)], black)
    else:
        face(front(top, sill, z), pic(door, e, e, 1 - e, 1 - e))
    grey = (rim[0] + .5, rim[1] + .8)
    if hangs > edge:                                       # the basin has a rim now
        block(face, x, x + 1, edge - .16, edge + .1, 16.8, z + .01, (rim[0] + .1, rim[1] + .72, rim[0] + .9, rim[1] + .9), grey)
    # a slab before the door, up to the planks
    l, t = stone
    block(face, x + .005, x + .995, WALK - .3, sill, 17.013, 18.34, (l + e, t + e, l + 1 - e, t + 1 - e), (l + .3, t + .5))
    hi, n = edge, max(1, round(edge - hangs))
    for k in range(n if hangs < edge else 0):
        a, b = hi + (hangs - hi) * k / n, hi + (hangs - hi) * (k + 1) / n
        face(front(a, b, z + .03), pic(fall, e, e, 1 - e, 1 - e), RUNS)


def block(face, x0, x1, y0, y1, z0, z1, top, side):
    l, t, r, d = top
    face([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], [(l, t), (l, d), (r, d), (r, t)])
    for p in ([(x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)], [(x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (x0, y1, z0)],
              [(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], [(x1, y1, z1), (x1, y0, z1), (x1, y0, z0), (x1, y1, z0)]):
        face(p, [side] * 4)


def serpent(place, out, x, y, way):
    """One statue: a coiled body, the neck held high, and the head turned to the carpet. In the colours of the drawing."""
    art = place.art_now[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
    def spot(colour):
        v, u = np.argwhere(art == colour)[0] if (art == colour).any() else (0, 0)
        return x + (u + 0.5) / SQ, y + (v + 0.5) / SQ
    WHITE, BRIGHT, DARK, BLACK, GREY, RED = spot(1), spot(5), spot(6), spot(14), spot(8), spot(9)

    def face(p, t, flag=1.0):
        t = [t] * 4 if len(t) == 2 else t
        if way < 0:                                        # the mirror image, with its corners the other way round
            p, t = [(1 - a, b, c) for a, b, c in p][::-1], t[::-1]
        p = np.array([p], np.float32) + np.array([x, 0, y], np.float32)
        out.append(place._facing(p, np.array([[place.uv(np.float32(a), np.float32(b)) for a, b in t]], np.float32)))

    block(face, .02, .98, 0, .33, .02, .98, GREY * 2, GREY)
    l, t, r, d = x + .02, y + 1.01, x + .97, y + 1.33      # the slabs drawn on its front, on all four sides
    for p in ([(.02, .33, .985), (.02, 0, .985), (.98, 0, .985), (.98, .33, .985)], [(.98, .33, .015), (.98, 0, .015), (.02, 0, .015), (.02, .33, .015)],
              [(.015, .33, .02), (.015, 0, .02), (.015, 0, .98), (.015, .33, .98)], [(.985, .33, .98), (.985, 0, .98), (.985, 0, .02), (.985, .33, .02)]):
        face(p, [(l, t), (l, d), (r, d), (r, t)])
    # the middle line of the body, from the tip of the tail to the back of the head
    s = np.linspace(0, 1, 15)
    coil = [(.5 + (.30 - .10 * k) * np.cos(a), .40 + .34 * k, .5 + (.30 - .10 * k) * np.sin(a)) for k, a in zip(s, np.linspace(.6, .6 + 3.4 * np.pi, 15))]
    neck = [(.36, .88, .50), (.27, 1.02, .52), (.27, 1.18, .54), (.34, 1.33, .56), (.47, 1.41, .58), (.58, 1.41, .60)]
    line = np.array(coil + neck)
    thick = np.interp(np.arange(len(line)), [0, 5, 14, 17, len(line) - 1], [.03, .125, .135, .115, .105])
    fine = np.linspace(0, len(line) - 1, 58)               # rounder: more points along a smooth curve
    k = np.arange(len(line))
    line = np.stack([np.interp(fine, k, np.convolve(np.pad(line[:, c], 1, "edge"), (.2, .6, .2), "valid")) for c in range(3)], 1)
    thick = np.interp(fine, k, thick)
    rings, n = [], 10
    for i, (c, q) in enumerate(zip(line, thick)):
        d = line[min(i + 1, len(line) - 1)] - line[max(i - 1, 0)]
        d /= np.linalg.norm(d)
        away = np.array([c[0] - .5, 0, c[2] - .5]) if i < 42 else np.array([-1.0, .3, 0])
        u = np.array([0, 1.0, 0]) + 0.6 * away if i < 42 else away
        u = u - d * (u @ d); u /= np.linalg.norm(u)
        w = np.cross(d, u)
        rings.append([tuple(c + q * (u * np.cos(a) + w * np.sin(a))) for a in np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n])
    for i in range(len(rings) - 1):
        for j in range(n):
            a, b, m = rings[i], rings[i + 1], (j + 1) % n
            ridge = min(j, n - 1 - j)                      # 0 along the back, 4 along the belly
            tone = (WHITE if i % 3 == 0 else BRIGHT) if ridge == 0 else BRIGHT if ridge == 1 and i % 3 else BLACK if i % 3 == 0 else DARK if ridge < 4 else BRIGHT
            face([a[j], a[m], b[m], b[j]], tone)
    for i in range(40, len(rings) - 1, 3):                 # a fin along the neck
        a, b = np.array(line[i]), np.array(line[min(i + 2, len(line) - 1)])
        d = b - a
        u = np.array([-d[1], d[0], 0]); u = u / max(np.linalg.norm(u), 1e-6)
        p, q, tip = a + u * thick[i] * .9, b + u * thick[i] * .9, a + u * (thick[i] + .12)
        for g in (.012, -.012):
            o = np.array([0, 0, g])
            f = [tuple(p + o), tuple(q + o), tuple(tip + o), tuple(tip + o)]
            face(f if g < 0 else f[::-1], BRIGHT if g > 0 else DARK)
    # the head: brow, snout and lower jaw as wedges, with red eyes
    def wedge(x0, x1, half0, half1, lo0, hi0, lo1, hi1, top, side, under):
        z = .60
        a = [(x0, lo0, z - half0), (x0, hi0, z - half0 * .7), (x0, hi0, z + half0 * .7), (x0, lo0, z + half0)]
        b = [(x1, lo1, z - half1), (x1, hi1, z - half1 * .7), (x1, hi1, z + half1 * .7), (x1, lo1, z + half1)]
        face([a[1], a[2], b[2], b[1]], top)
        face([a[2], a[3], b[3], b[2]], side)
        face([b[1], b[0], a[0], a[1]], side)
        face([a[3], a[0], b[0], b[3]], under)
        face([b[2], b[3], b[0], b[1]], side)
        face([a[1], a[0], a[3], a[2]], DARK)
    wedge(.50, .74, .15, .13, 1.34, 1.56, 1.34, 1.52, BRIGHT, DARK, DARK)
    wedge(.74, .97, .12, .07, 1.35, 1.48, 1.33, 1.41, BRIGHT, BRIGHT, BLACK)
    wedge(.62, .93, .10, .05, 1.23, 1.31, 1.25, 1.30, BLACK, DARK, BRIGHT)
    for sgn in (1, -1):
        z = .60 + sgn * .128
        p = [(.67, 1.485, z - sgn * .012), (.67, 1.43, z), (.735, 1.43, z), (.735, 1.485, z - sgn * .012)]
        p = [(a, b, c + sgn * .016) for a, b, c in p]
        face(p if sgn > 0 else p[::-1], RED)
        base = [(.54, 1.53, .60 + sgn * .06), (.62, 1.55, .60 + sgn * .06), (.42, 1.70, .60 + sgn * .13), (.42, 1.70, .60 + sgn * .13)]   # horns
        face(base, WHITE); face(base[::-1], WHITE)
