"""Furniture the game draws against a wall or on the floor, built as pieces that stand by themselves: bookshelves, desks,
shop counters, crates and chests.

A drawn piece shows its top from above and its front below that, over one square or several in a column. Every picture row of
a square is read as one of: T, a top of plain wood; L, the front under such a top; B, shelves with books; P, the lid of a
crate; S, the slats at its front. Rows that follow each other down a column make one piece. The squares it was drawn on go
back to being floor and wall.
"""
from dataclasses import dataclass, field

import numpy as np

import mounds
import tavern

SQ = 24
WOOD, EDGE, LINE, LIGHT = 15, 13, 14, 10
OFF = (1, 15, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 35, 36, 37, 39, 42, 43)   # maps with no furniture of these kinds
NO_CHESTS = (1, 15, *range(18, 26), 39, 42, 43)            # the circus has its own (circus.py)
TALL = 1.25 / SQ                                          # how high one picture row of a front stands
CHEST = 0.62
ARMOUR = {4: [(34, 27)], 5: [(11, 4), (15, 7), (21, 7), (42, 10), (5, 15)], 6: [(32, 8)], 11: [(3, 10)]}   # suits of armour: the square of the head
SIGNS = {4: [(19, 18)], 6: [(8, 33), (22, 44)]}           # a board on a post
DECK = (4, 20.5, 23.5, -2.0, 8.28)                        # the drawbridge between Alterone and its castle, as wide as at the castle's end
DOORWAYS = {3: [(25, 22, 23)]}                            # a doorway between broken walls: its column, and the rows of the wall


def _hex(rows):
    return np.array([[int(c, 16) for c in r] for r in rows.split()], np.uint8)


# rows of the shelves of books, lit and in the shade of the wall beside them; of a brick floor; of a crate's lid, rim and slats
SHELF = _hex("""edddddddddddddddddddddde edeeeeeeeeeeeeeeeeeeeede edecece33eddedde3ececede edebebe22e99e99e2ebebede
 edeccede33e88eddedeccede edebbe9e22e77eaae9ebbede edddddddddddddddfffffffe edeeeeeeeeeeeeeeeeeeeefe edecece33eddeddeeeeeeefe edebebe22e99e99e3ececefe
 edeccede33e88eddeeeeeefe edebbe9e22e77eaaefeccefe""")
BRICK = _hex("""dddefddddddefddddddefddd ffdeffffffdeffffffdeffff fddddddefddddddefdddddde ffffffdeffffffdeffffffde fffffffefffffffefffffffe
 dddefddddddefdddfffeefff ffdeffffffdeffffeefeeeee fddddddefddddddeeffffffe ffffffdeffffffdeeeeeeefe fffffffefffffffeeeeeeeee
 dddefddddddefddddddfeddd ffdeffffffdeffffffffedff fddddddefddddddeeddddddf ffffffdeffffffdeedffffff fffffffefffffffeefffffff""")
LID = _hex("""e17efdddadaaaadadddfe71e e77eeeeeeeeeeeeeeeeee77e eeeeffffffffffffffffeeee eddefddddddddddddddfedde eadefddddddddddddddfedae
 eadeffffffffffffffffedae eadeeeeeeeeeeeeeeeeeedae""")
RIM = _hex("e11efddddddddddddddfe11e e18eeeeeeeeeeeeeeeeee81e e11eeeeeeeeeeeeeeeeee11e")
SLAT = _hex("eddeeffeeffeeffeeffeedde eadeeffeeffeeffeeffeedae")


def _like(row, table, much):
    return (row == table).mean(1).max() >= much


def _runs(flags):
    y = 0
    while y < len(flags):
        if not flags[y]:
            y += 1
            continue
        z = y
        while z < len(flags) and flags[z]:
            z += 1
        yield y, z
        y = z


def read(art):
    """The rows of one square, as a string of 24 letters; '.' for anything else."""
    art = np.asarray(art) % 16
    out = ["."] * SQ
    line = [(r == LINE).all() for r in art]
    # shelves of books
    shelf = [_like(r, SHELF, 0.88) and (r[1] == EDGE or r[-2] == EDGE) for r in art]
    joined = [shelf[y] or 0 < y < SQ - 1 and line[y] and shelf[y - 1] and shelf[y + 1] for y in range(SQ)]
    for y, z in _runs(joined):
        if any(np.isin(art[q], (2, 3, 7, 8, 9)).sum() >= 4 and shelf[q] for q in range(y, z)):
            out[y:z] = "B" * (z - y)
    # crates
    slat, rim, lid = ([_like(r, t, 0.95) for r in art] for t in (SLAT, RIM, LID))
    if any(slat):
        for y in range(SQ):
            near = min(abs(y - q) for q in range(SQ) if slat[q])
            if slat[y] or near <= 5 and (rim[y] or line[y] and any(rim[max(y - 1, 0) : y + 2])):
                out[y] = "S"
        for y in range(SQ):
            if out[y] == "." and (lid[y] or line[y]):
                out[y] = "P"
        return "".join(out)
    # wood seen from above: a few rows of it, and things may lie on it
    ends = lambda r: (r == LINE).mean() >= 0.75 or np.isin(r, (EDGE, WOOD)).mean() >= 0.8 and not _like(r, BRICK, 0.9)
    long_ = lambda r: max((z - y for y, z in _runs(r == WOOD)), default=0) >= 11
    plain = lambda r, much: (r == WOOD).mean() >= much and (long_(r) or not _like(r, BRICK, 0.8)) and (r == EDGE).sum() <= 6
    for y, z in _runs([out[y] == "." and plain(art[y], 0.3) for y in range(SQ)]):
        if sum(long_(art[q]) for q in range(y, z)) < 4:
            continue
        a, b = y, z
        while a > 0 and out[a - 1] == "." and y - a < 3 and ends(art[a - 1]):
            a -= 1
        while b < SQ and out[b] == "." and b - z < 3 and ends(art[b]):
            b += 1
        out[a:b] = "T" * (b - a)
        if b < SQ and (art[b] == LIGHT).mean() >= 0.5:    # its front: a bright edge, then legs in the dark
            while b < SQ and out[b] == "." and not _like(art[b], BRICK, 0.75):
                out[b] = "L"
                b += 1
    return "".join(out)


@dataclass
class Piece:
    kind: str                                             # shelf, desk, crate, chest
    x: int
    top: list = field(default_factory=list)               # (row of the map, first picture row, last + 1)
    front: list = field(default_factory=list)
    cap: int = -1                                         # the row of the wall top it stands under, if any
    foot: float = 0.0
    beside: tuple = (False, False)                        # another one right beside it, left and right: no side to be seen
    chosen: int = -1                                      # the column its pictures come from, where it has none of its own

    @property
    def rows(self):
        return sorted({v for v, _, _ in self.top + self.front})


def find(number, art, blocked, cap, words_art):
    """All pieces of a map. art: the map as colour numbers; cap: the wall tops; words_art(k): picture k of the map.
    Returns them, the squares that become floor, the squares below whose first rows were the front of one,
    and the squares of wall that a piece hid."""
    h, w = blocked.shape
    pieces, floor, below, wall = [], np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w), bool)
    if number in NO_CHESTS:
        return pieces, floor, below, wall
    cells = art.reshape(h, SQ, w, SQ).swapaxes(1, 2)
    seen, text = {}, np.empty((h, w), object)
    chests = [words_art(k) for k in (0, 1)]
    for v in range(h):
        for u in range(w):
            c = cells[v, u]
            key = c.tobytes()
            if key not in seen:
                seen[key] = "chest" if any((c == k).mean() > 0.95 for k in chests) else "." * SQ if number in OFF else read(c)
            text[v, u] = seen[key]
    for u in range(w):
        now = None                                        # the piece still going on
        def close(p, end):
            if p is not None and (p.front or p.kind == "desk" and sum(b - a for _, a, b in p.top) >= 14):
                p.foot = end
                pieces.append(p)
        for v in range(h):
            t = text[v, u]
            if t == "chest":
                close(now, v); now = None
                pieces.append(Piece("chest", u, [(v, 1, 11)], [(v, 11, 24)], foot=v + 1.0))
                continue
            if not blocked[v, u] or cap[v, u]:
                if now is not None and now.kind == "shelf" and now.front and now.front[-1][0] == v - 1 and now.front[-1][2] == SQ and not cap[v, u] and t[:4] == "BBBB":
                    now.front.append((v, 0, SQ - len(t.lstrip("B"))))       # its foot is drawn on the free square before it
                    close(now, v); now = None
                if now is not None and now.top and now.top[-1] == (v - 1, now.top[-1][1], SQ) and not now.front and now.kind == "desk" and not cap[v, u]:
                    now.front.append((v, 0, 8))           # its front is drawn on the free square before it
                    close(now, v); now = None
                close(now, v); now = None
                continue
            if t[0] not in "TPLSB" and now is not None and now.kind == "desk" and not now.front and now.top and now.top[-1][2] == SQ and sum(b - a for _, a, b in now.top) >= 20:
                now.front.append((v, 0, 7))               # something stands before it
                close(now, v); now = None
            y = 0
            while y < SQ:
                z = y
                while z < SQ and t[z] == t[y]:
                    z += 1
                c = t[y]
                if c == ".":
                    if now is not None and z - y > 2 or y == 0 and z == SQ:
                        close(now, v + y / SQ); now = None
                elif c in "TP":
                    if c == "P" and now is not None and now.kind == "desk":     # a crate stands before it
                        close(now, v + 1.0); now = None
                    if now is None or now.front or (y > 0 and not (now.top and now.top[-1][0] == v)):
                        close(now, v + y / SQ)
                        now = Piece("desk" if c == "T" else "crate", u)
                    now.top.append((v, y, z))
                else:
                    if now is None:
                        now = Piece("shelf" if c == "B" else "desk" if c == "L" else "crate", u)
                    if c == "B":
                        now.kind = "shelf"
                    now.front.append((v, y, z))
                y = z
        close(now, h)
    for x, y in ARMOUR.get(number, ()):
        if np.isin(cells[y + 1, x][:16], (1, 7, 8)).mean() > 0.25:                 # not where the room is left out of the map
            pieces.append(Piece("figure", x, [], [(y, 8, 24), (y + 1, 0, 16)], foot=y + 1 + 16 / SQ))
    if number in tavern.NUMBERS and blocked[tavern.CABINET[0][::-1]]:
        pieces += [Piece("shelf", x, [], [(y, 0, SQ), (y + 1, 0, 8)], foot=y + 1.0) for x, y in tavern.CABINET]
    for x, y in SIGNS.get(number, ()):
        if np.isin(cells[y, x][4:14, 2:22], (5, LIGHT, EDGE, LINE, WOOD)).mean() > 0.9:      # the game may have put something else there
            pieces.append(Piece("sign", x, [], [(y, 3, 15)], foot=y + 0.9))
    for p in pieces:                                      # the back of a shelf's top, drawn on the free square behind it
        v = p.top[0][0] if p.kind == "shelf" and p.top and p.top[0][1] == 0 else 0
        if v and not blocked[v - 1, p.x] and not cap[v - 1, p.x]:
            t = text[v - 1, p.x]
            n = 0 if t == "chest" else SQ - len(t.rstrip("T"))
            if 4 <= n < 14:
                p.top.insert(0, (v - 1, SQ - n, SQ))
                floor[v - 1, p.x] = True
    for p in pieces:                                      # the back of a crate's top, drawn on the free square behind it
        v = p.top[0][0] if p.kind == "crate" and p.top and p.top[0][1] == 0 else 0
        if v and not blocked[v - 1, p.x]:
            wood = np.isin(cells[v - 1, p.x][:, 4:20], (LINE, WOOD, EDGE, LIGHT)).mean(1) > 0.9
            wood &= np.isin(cells[v - 1, p.x][:, 4:20], (LINE, WOOD, EDGE)).mean(1) > 0.05
            n = next((k for k in range(SQ) if not wood[-1 - k]), SQ)
            if 4 <= n < 14:
                p.top.insert(0, (v - 1, SQ - n, SQ))
                floor[v - 1, p.x] = True
    good = []
    for p in pieces:
        if p.kind in ("desk", "crate", "chest") and not p.top:
            continue
        if p.kind == "shelf" and sum(b - a for _, a, b in p.front) < 10:
            continue
        good.append(p)
        v0 = p.rows[0]
        q = next((q for q in range(v0 - 1, max(v0 - 4, -1), -1) if cap[q, p.x]), -1)
        if q >= 0 and blocked[q : v0 + 1, p.x].all():
            p.cap = q
        last = max((v for v in p.rows if blocked[v, p.x]), default=p.rows[-1])
        for v in p.rows:
            t = text[v, p.x]
            if not blocked[v, p.x]:
                below[v, p.x] = True
            elif v < last and p.cap >= 0 and ("B" in t or t[0] == "."):
                wall[v, p.x] = True
            else:
                floor[v, p.x] = True
    wall &= ~floor
    size = lambda p: (p.kind, sum(b - a for _, a, b in p.front), round(p.foot, 2))
    for p in good:
        if p.kind in ("shelf", "desk"):
            p.beside = tuple(any(q.x == p.x + d and size(q) == size(p) for q in good) for d in (-1, 1))
    return good, floor, below, wall


def slots(pieces, wall):
    """The squares of wall whose drawing has to be kept, because the wall there gets a plain picture: square -> number."""
    kept = {(int(x), int(y)): k for k, (y, x) in enumerate(np.argwhere(wall))}
    if pieces:
        kept[None] = len(kept)                            # plain colours for the sides
    return kept


def plaster(place, art, blocked, wall, hidden):
    """What the wall looks like behind the pieces: for each square a colour, or the square to copy it from."""
    out, cells = {}, art.reshape(place.h, SQ, place.w, SQ).swapaxes(1, 2)
    even = lambda part: (int(np.bincount(part.ravel()).argmax()), np.bincount(part.ravel()).max() / part.size) if part.size else (0, 0)
    for y, x in np.argwhere(wall):
        text = read(cells[y, x])
        free = cells[y, x][: next((i for i, c in enumerate(text) if c != "."), 0)]
        found = None
        if len(free) >= 8:
            c, much = even(free)
            found = c if much > 0.6 and c not in (0, 14) else None
        for d in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
            u = x + d
            if found is not None or not 0 <= u < place.w:
                continue
            span = slice(min(x, u), max(x, u) + 1)
            if not blocked[y, span].all() or place.grey[y, span].any() or hidden[y, u] or wall[y, u]:
                continue
            c, much = even(cells[y, u])
            if much > 0.75 and c not in (0, 14):
                found = c
            elif much < 0.5 and np.isin(cells[y, u], (7, 8, 14)).mean() > 0.95:        # grey stone
                found = (u, int(y))
        if found is None:                                 # the strip of it under the wall top
            q = next((q for q in range(y - 1, max(y - 4, -1), -1) if place.grey[q, x]), None)
            if q is not None and place.reach[q, x] < 0.9:
                c, much = even(cells[q, x][int(place.reach[q, x] * SQ) + 1 :])
                found = c if much > 0.6 and c not in (0, 14) else None
        out[int(x), int(y)] = found
    return out


def tones(place):
    """Where the texture has plain dark wood, bright wood and iron."""
    X, Y = place.kept_at(place.kept[None])
    return (X + 0.25, Y + 0.25), (X + 0.75, Y + 0.25), (X + 0.25, Y + 0.75)


def build(place):
    """The shapes of all pieces that can be seen now."""
    out = []
    WOOD_, EDGE_, IRON = tones(place)
    def face(p, t):
        out.append(place._facing(np.array([p], np.float32), np.array([[place.uv(np.float32(a), np.float32(b)) for a, b in t]], np.float32)))
    for p in place.pieces:
        j, i = int(p.foot - 0.01) + _pad(place), p.x + _pad(place)
        if place.cover[j, i] or not place.own[j, i]:
            continue
        def at(v, a, b):                                  # a strip of the picture: left, top, right, bottom
            if (p.x, v) in place.kept:
                X, Y = place.kept_at(place.kept[p.x, v])
            else:
                X, Y = p.x, v
            return X + 0.02, Y + a / SQ + 0.004, X + 0.98, Y + b / SQ - 0.004
        n_top, n_front = sum(b - a for _, a, b in p.top), sum(b - a for _, a, b in p.front)
        up = float(place.lift[j, i]) + (mounds.seats(place.site).get((p.x, j - _pad(place)), 0.0) if p.kind == "chest" else 0.0)
        if p.kind in ("figure", "sign"):
            place.box[j, i] = 0.6
            out += (_figure if p.kind == "figure" else _sign)(place, p, at, up, WOOD_, EDGE_)
            continue
        x0, x1, z1 = p.x + 0.0, p.x + 1.0, p.foot
        plane = -99.0
        if p.cap >= 0:
            c = p.cap + _pad(place)
            plane = float(place.Z1[c, i]) if place.raised[c, i] else -99.0
        if p.kind == "shelf":
            high, z0 = min(n_front * TALL, place.high - 0.3), z1 - 0.55
        elif p.kind == "desk":
            high, z0 = CHEST, z1 - max(n_top, 9) / SQ
        elif p.kind == "crate":
            high, z0 = max(n_front, 14) * TALL, z1 - max(n_top, 14) / SQ
            x0, x1 = x0 + 0.01, x1 - 0.01
        else:
            high, z0, z1 = CHEST, p.foot - 0.8, p.foot - 0.12
            x0, x1 = x0 + 0.04, x1 - 0.04
        if plane > -9 and plane < z1 - 0.25:
            z0 = max(z0, plane)
            if p.kind in ("shelf", "desk") and z0 - plane < 0.5:
                z0 = plane
        for v in {int(p.foot - 0.01), max(r for r in p.rows if r < p.foot)}:
            place.box[v + _pad(place), i] = max(place.box[v + _pad(place), i], high)
        # the top
        wood, edge = WOOD_, IRON if p.kind == "chest" else EDGE_
        spot = lambda q: [(q[0], q[1])] * 4
        if p.top and p.kind != "chest":
            z = z0
            for v, a, b in p.top:
                q, (l, t, r, d) = z + (z1 - z0) * (b - a) / n_top, at(v, a, b)
                face(((x0, up + high, z), (x0, up + high, q), (x1, up + high, q), (x1, up + high, z)), ((l, t), (l, d), (r, d), (r, t)))
                z = q
        elif p.kind != "chest":
            face(((x0, up + high, z0), (x0, up + high, z1), (x1, up + high, z1), (x1, up + high, z0)), spot(wood))
        if p.kind == "chest":                             # a lid that slopes to the front
            v = p.top[0][0]
            mid, low, zm = high, high * 0.66, z0 + (z1 - z0) * 0.62
            for (za, ha), (zb, hb), a, b in (((z0, mid), (zm, mid), 1, 8), ((zm, mid), (z1, low), 8, 11), ((z1, low), (z1, 0.0), 11, 24)):
                l, t, r, d = at(v, a, b)
                face(((x0, up + ha, za), (x0, up + hb, zb), (x1, up + hb, zb), (x1, up + ha, za)), ((l, t), (l, d), (r, d), (r, t)))
            for x in (x0, x1):
                k = 0.006 * (1 if x == x1 else -1)
                for q, tone in ((0.0, edge), (0.07, wood)):
                    s = [(x + k * (q > 0), up + h, z) for z, h in ((z0 + q, mid - q), (z0 + q, 0.0 + q), (z1 - q, 0.0 + q), (z1 - q, low - q * 0.6), (zm - q * 0.4, mid - q))]
                    if x == x0:
                        face(s[:4], spot(tone))
                        face((s[0], s[3], s[4], s[4]), spot(tone))
                    else:
                        face(s[3::-1], spot(tone))
                        face((s[4], s[3], s[0], s[0]), spot(tone))
            face(((x1, up + mid, z0), (x1, up, z0), (x0, up, z0), (x0, up + mid, z0)), spot(wood))
            continue
        h = high
        for v, a, b in p.front:
            q, (l, t, r, d) = h - high * (b - a) / n_front, at(v, a, b)
            face(((x0, up + h, z1), (x0, up + q, z1), (x1, up + q, z1), (x1, up + h, z1)), ((l, t), (l, d), (r, d), (r, t)))
            h = q
        if not p.front:
            face(((x0, up + high, z1), (x0, up, z1), (x1, up, z1), (x1, up + high, z1)), spot(wood))
        for side, x in ((0, x0), (1, x1)):
            if p.beside[side]:
                continue
            for q, tone in ((0.0, edge), (0.06, wood)):
                k = x + (0.006 if side else -0.006) * (q > 0)
                a, b = (z0 + q, z1 - q) if not side else (z1 - q, z0 + q)
                face(((k, up + high - q, a), (k, up + q, a), (k, up + q, b), (k, up + high - q, b)), spot(tone))
        face(((x1, up + high, z0), (x1, up, z0), (x0, up, z0), (x0, up + high, z0)), spot(wood))
    return out


def _figure(place, p, at, up, *_):
    """A drawn figure as a body: cut out along its edge, thicker the further from the edge."""
    art = np.concatenate([place.art_now[v * SQ + a : v * SQ + b, p.x * SQ : p.x * SQ + SQ] for v, a, b in p.front])
    where = [(v, y) for v, a, b in p.front for y in range(a, b)]
    core = np.isin(art, (1, 7, 8))
    near = np.pad(core, 1)
    near = near[1:-1, 1:-1] | near[:-2, 1:-1] | near[2:, 1:-1] | near[1:-1, :-2] | near[1:-1, 2:]
    mask = core | near & (art == LINE)
    dark = np.isin(art, (0, LINE))
    for r, q in zip(mask, dark):                          # the dark between two bright parts belongs to it
        c = np.nonzero(r)[0]
        for a, b in zip(c, c[1:]):
            if b - a <= 7 and q[a + 1 : b].all():
                r[a:b] = True
    h = len(mask)
    deep, inner = np.zeros((h + 2, SQ + 2)), np.pad(mask, 1)
    while inner.any():
        deep += inner
        q = np.zeros_like(inner)
        q[1:-1, 1:-1] = inner[1:-1, 1:-1] & inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]
        inner = q
    corner = np.sqrt((deep[:-1, :-1] + deep[1:, :-1] + deep[:-1, 1:] + deep[1:, 1:]) / 4) * 0.10
    k, z0 = TALL * 1.02, p.foot - 0.36
    P, T = [], []
    for y, x in np.argwhere(mask):
        l, t, _, d = at(where[y][0], where[y][1], where[y][1] + 1)
        spot = (l - 0.02 + (x + 0.5) / SQ, (t + d) / 2)
        for side in (1, -1):
            c = [(p.x + (x + cx) / SQ, up + (h - y - cy) * k, z0 + side * (corner[y + cy, x + cx] + 0.02)) for cx, cy in ((0, 0), (0, 1), (1, 1), (1, 0))]
            P.append(c if side > 0 else c[::-1])
            T.append([place.uv(np.float32(spot[0]), np.float32(spot[1]))] * 4)
    out = place._facing(np.array(P, np.float32), np.array(T, np.float32))
    out[:, 3:5] *= 0.35                                   # the drawing has its own light and shade; only a hint more
    out[:, 3:6] /= np.linalg.norm(out[:, 3:6], axis=1, keepdims=True)
    return [out]


def _solid(place, x0, x1, y0, y1, z0, z1, faces):
    """A block; faces: front, back, left, right, top -> four picture places, or one for a plain colour. Left out: not built."""
    c = {"front": ((x0, y1, z1), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1)), "back": ((x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (x0, y1, z0)),
         "left": ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)), "right": ((x1, y1, z1), (x1, y0, z1), (x1, y0, z0), (x1, y1, z0)),
         "top": ((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0))}
    out = []
    for name, t in faces.items():
        if len(t) == 2:
            t = [t] * 4
        elif not isinstance(t[0], tuple):
            l, u, r, d = t
            t = ((l, u), (l, d), (r, d), (r, u))
        out.append(place._facing(np.array([c[name]], np.float32), np.array([[place.uv(np.float32(a), np.float32(b)) for a, b in t]], np.float32)))
    return out


def _sign(place, p, at, up, wood, edge):
    x, z = p.x + 0.5, p.foot - 0.1
    l, t, r, d = at(*p.front[0])
    board = _solid(place, x - 0.46, x + 0.46, up + 0.5, up + 1.0, z, z + 0.07, {"front": (l + 0.03, t, r - 0.03, d), "back": edge, "left": edge, "right": edge, "top": edge})
    return board + _solid(place, x - 0.05, x + 0.05, up, up + 1.08, z - 0.1, z, {k: wood if k in ("left", "right") else edge for k in ("front", "back", "left", "right", "top")})


def extras(place):
    """The drawbridge, and the sides of doorways in broken walls."""
    out, pad = [], _pad(place)
    if place.number == DECK[0] and place.joined and not place.room:
        _, x0, x1, z0, z1 = DECK
        dark, n = (2 * place.w + 0.5, 15.5), int(np.ceil(z1 - z0))
        for k in range(n):
            a, b = z0 + (z1 - z0) * k / n, z0 + (z1 - z0) * (k + 1) / n
            for left, right, u0, u1 in ((x0, x0 + 1, 21.0, 22.0), (x0 + 1, x1 - 1, 21.5, 22.5), (x1 - 1, x1, 22.0, 23.0)):
                out += _solid(place, left, right, -0.12, 0.03, a, b, {"top": (u0 + 0.01, 6.01, u1 - 0.01, 6.99)})
            out += _solid(place, x0, x1, -0.16, 0.03, a, b, {"left": dark, "right": dark})
        out += _solid(place, x0, x1, -0.16, 0.03, z0, z1, {"front": dark})
    for x, y0, y1 in DOORWAYS.get(place.number, ()):
        c = [q for q in (y0, y1) if place.raised[q + pad, x - 1 + pad]]
        if not c:
            continue
        brick = x + place.w, y0 - 1.0                     # the bricks of the floor
        for u, side in ((x - 1, 1), (x + 1, -1)):
            a, b, h = float(place.Z0[c[-1] + pad, u + pad]), float(place.Z1[c[-1] + pad, u + pad]) + 0.012, place.high
            e = (u + 1 if side > 0 else u) + 0.012 * side
            for k in range(3):
                hi, lo = h - k * h / 3, h - (k + 1) * h / 3
                t = (brick[0] + 0.02, brick[1] + 0.02, brick[0] + 0.02 + 0.96 * min(b - a, 1), brick[1] + 0.98 * min(h / 3, 1))
                out += _solid(place, e, e, lo, hi, a, b, {"right" if side > 0 else "left": t})
    return out


def doorways(place, left):
    """The drawing of the walls beside such a doorway: whole up to the opening, with a pillar of bricks at its edge."""
    at = lambda x, y: left[y * SQ : y * SQ + SQ, x * SQ : x * SQ + SQ]
    for x, y0, y1 in DOORWAYS.get(place.number, ()):
        brick = at(x, y0 - 1).copy()
        for u, col, edge, take in ((x - 1, slice(14, 24), 14, 6), (x + 1, slice(0, 10), 9, 16)):
            for y in range(y0, y1 + 1):
                c = at(u, y)
                cap = int(round(place.reach[y, u] * SQ)) if place.grey[y, u] else 0
                c[:cap, col] = c[:cap, take : take + 1]
                c[cap:, col] = brick[cap:, col]
                c[cap:, edge] = LINE


def _pad(place):
    return (place.H - place.h) // 2
