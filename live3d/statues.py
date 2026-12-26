"""The two golden statues on low stone bases beside the steps in the school of Manarina (map 13). The game draws them across the wall
behind them; here that wall is plain, and each statue stands on its base. What is round in the drawing is turned on a lathe, row by row,
and the winged figure is rounded towards the middle of each part. The colours are those of the drawing; the heights are made up."""
import numpy as np

from changer import Kit

SQ, AWAY = 24, 2000                                       # a drawing that was taken away is kept under its place with this added to x
OLD = {(8, 14): 0x2F0, (10, 14): 0x2F1, (8, 15): 0x2F3, (10, 15): 0x2F4, (8, 16): 0x2F6, (10, 16): 0x2F6}
PIECES = {(13, x + AWAY, y): n for (x, y), n in OLD.items()}
PLAIN = {(x, y): (n, {14: 0x01A, 15: 0x01B, 16: 0x02A}[y]) for (x, y), n in OLD.items()}                   # what lies behind them
BASES = [(x, 16) for x in (8, 10)]                        # the squares they stand on that are floor
BACK, FRONT, HIGH = 14.92, 16.96, 0.75                    # a base: from the wall to its front edge, and its height: that of the room at the top of the steps
SIZE, MIDDLE = 0.95 / SQ, 15.95                           # one pixel of a statue, and how far down the map it stands
FIRST, LAST = 9, 46                                       # its rows, counted from the top of row 14
GOLD, WHITE, BLACK = (10, 13, 15), 1, 14


def mark(m):
    for x, y in BASES:
        m[y, x] = True


def clean(right):
    """No carpet under the wall of the study, and no grass under that of the yard."""
    for x in range(12, 17):
        for y, rows in ((19, SQ), (20, 10)):
            right[y * SQ : y * SQ + rows, x * SQ : x * SQ + SQ] = right[18 * SQ : 18 * SQ + rows, 11 * SQ : 12 * SQ]
    for x in (11, 12):
        right[13 * SQ : 14 * SQ, x * SQ : x * SQ + SQ] = right[13 * SQ : 14 * SQ, 8 * SQ : 9 * SQ]


def pixels(place, x):
    """The drawing of the statue in column x, and which of it is metal."""
    from sf1state import draw_words
    n = np.array([[OLD[x, 14]], [OLD[x, 15]]], np.uint16)
    p = draw_words(place.words(n, np.zeros(n.shape, np.uint16), 0), place.art)
    gold = np.isin(p, GOLD)
    return p, gold | (p == WHITE) & (near(gold) > 1)


def near(m):
    n = np.pad(m.astype(int), 1)
    return sum(np.roll(np.roll(n, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)[1:-1, 1:-1]


def build(place, pad):
    if place.cover[16 + pad, 8 + pad] or not place.own[16 + pad, 8 + pad]:
        return []
    kit = Kit(place, lambda x, y: place.kept_at(place.kept[x + AWAY, y]))

    def spot(x, y):
        X, Y = int(x), int(y)
        return tuple(np.add(kit.at(X, Y), (x - X, y - Y)))
    level = lambda row: HIGH + (LAST + 1 - row) * SIZE
    for x in (8, 10):
        l, r = (x, x + .985) if x == 8 else (x + .015, x + 1)
        grey, art = spot(x + .1, 15.5), (x + .02, 16.35, x + .98, 16.98)
        kit.face(((l, HIGH + .006, BACK), (l, HIGH + .006, FRONT), (r, HIGH + .006, FRONT), (r, HIGH + .006, BACK)), grey)
        kit.panel(((l, HIGH, FRONT), (l, 0, FRONT), (r, 0, FRONT), (r, HIGH, FRONT)), art)
        half = (BACK + FRONT) / 2
        for a, b in ((BACK, half), (half, FRONT)):
            kit.panel(((l, HIGH, a), (l, 0, a), (l, 0, b), (l, HIGH, b)), art)
            kit.panel(((r, HIGH, b), (r, 0, b), (r, 0, a), (r, HIGH, a)), art)
        p, metal = pixels(place, x)
        px = lambda row, col: spot(x + (col + .5) / SQ, 14 + (row + .5) / SQ)
        dark = px(*np.argwhere(p[FIRST:LAST] == BLACK)[0] + (FIRST, 0))
        turn = lambda rows, c, only=(0, SQ), least=.8: lathe(kit, x, rows, c, metal, px, dark, level, only, least)
        if x == 8:
            turn(range(FIRST, LAST + 1), 12.5)
        else:
            turn(range(41, 46), 12, (9, 15), 1.5)         # foot
            turn(range(36, 41), 12, least=1.5)            # cup
            turn(range(32, 36), 12.5, (11, 14))           # stem
            turn(range(27, 32), 12, (9, 15))              # ball
            for row, far in ((29, 4.5), (30, 4.5), (31, 4.5), (32, 4.5), (33, 5), (34, 5.5), (35, 5.5), (36, 5.5)):       # prongs round the cup
                for u, v in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    m = metal[row, 12 - int(far + .5) : 13 - int(far)]
                    t = px(row, 12 - int(far + .5) + int(m.argmax())) if m.any() else dark
                    a, b = x + .5 + u * far * SIZE, MIDDLE + v * far * SIZE
                    kit.box(a - SIZE / 2, a + SIZE / 2, level(row + 1), level(row), b - SIZE / 2, b + SIZE / 2, t, t, t)
            figure(kit, x, p, metal, px, dark, level)
    return kit.out


def lathe(kit, x, rows, c, metal, px, dark, level, only, least):
    """Every row a ring as wide as the drawing is there, with the colours of its front half, and the same again behind."""
    rows, n = list(rows), 14
    ring = []
    for row in rows:
        u = [k for k in np.flatnonzero(metal[row]) if only[0] <= k < only[1]]
        ring.append(max(c - u[0], u[-1] + 1 - c, least) if u else least)
    a = np.linspace(0, 2 * np.pi, n + 1)
    at = lambda r, k, h: (x + .5 + r * SIZE * np.sin(a[k]), h, MIDDLE + r * SIZE * np.cos(a[k]))
    for i, (row, r) in enumerate(zip(rows, ring)):
        hi, lo = level(row), level(row + 1)
        up, down = ring[i - 1] if i else 0, ring[i + 1] if i + 1 < len(rows) else 0
        for k in range(n):
            col = int(np.floor(c + r * .97 * np.sin((a[k] + a[k + 1]) / 2)))
            t = px(row, col) if metal[row, col] else dark
            kit.face((at(r, k, hi), at(r, k, lo), at(r, k + 1, lo), at(r, k + 1, hi)), t)
            if up < r:
                kit.face((at(up, k, hi), at(r, k, hi), at(r, k + 1, hi), at(up, k + 1, hi)), t)
            if down < r:
                kit.face((at(r, k, lo), at(down, k, lo), at(down, k + 1, lo), at(r, k + 1, lo)), t)


def figure(kit, x, p, metal, px, dark, level):
    """The winged figure on the ball."""
    m = metal.copy()
    m[27:] = False
    m |= (p == BLACK) & (near(m) > 2)
    m[27:] = False
    seen, todo = np.zeros(m.shape, bool), [tuple(np.argwhere(m[18:22])[0] + (18, 0))]
    while todo:                                           # nothing that floats in the air
        v, u = todo.pop()
        if 0 <= v < m.shape[0] and 0 <= u < SQ and m[v, u] and not seen[v, u]:
            seen[v, u] = True
            todo += [(v + a, u + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    m = np.pad(seen, 1)
    deep, k = np.zeros(m.shape), m.copy()
    while k.any():
        deep += k
        k[1:-1, 1:-1] &= k[:-2, 1:-1] & k[2:, 1:-1] & k[1:-1, :-2] & k[1:-1, 2:]
        k &= np.pad(np.ones(seen.shape, bool), 1) if not (k[0].any() or k[-1].any()) else False
        if deep.max() > 8:
            break
    deep = np.where(m, (.6 + 1.5 * np.sqrt(np.maximum(deep - .5, 0))) * SIZE, 0)
    left = lambda u: x + .5 + (u - 12) * SIZE
    for v, u in np.argwhere(m):
        row, col = v - 1, u - 1
        d, t = deep[v, u], px(row, col) if metal[row, col] else dark
        a, b, hi, lo, z = left(col), left(col + 1), level(row), level(row + 1), MIDDLE
        kit.face(((a, hi, z + d), (a, lo, z + d), (b, lo, z + d), (b, hi, z + d)), t)
        kit.face(((b, hi, z - d), (b, lo, z - d), (a, lo, z - d), (a, hi, z - d)), t)
        for dv, du, p0, p1 in ((0, -1, (a, hi), (a, lo)), (0, 1, (b, lo), (b, hi)), (-1, 0, (b, hi), (a, hi)), (1, 0, (a, lo), (b, lo))):
            e = deep[v + dv, u + du]
            if e < d - 1e-6:
                for f, g in ((d, e), (-e, -d)) if e else ((d, -d),):
                    kit.face(((*p0, z + g), (*p1, z + g), (*p1, z + f), (*p0, z + f)), t)
