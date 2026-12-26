"""Reads the walking-around maps (towns, castles) from the game's memory.

Every rule cites the routine in SF1DISASM (layout/sf1-03-0x010000-0x020000.asm) it comes from.
Nothing here looks at the picture.
"""
from dataclasses import dataclass, field
import numpy as np

import camp
from sf1state import L, unpack_tiles

ROOF, DOOR, BLOCKED = 0x7000, 0x0C00, 0x8000  # bits of a MAP_DATA word: sub_10C00, sub_112BA, sub_10842
FACING = (2, 3, 0, 1)  # MAP_SPRITE_FACING bits 3-4 are up, right, down, left (sub_1052C...sub_10606) -> down, left, up, right


@dataclass
class Person:
    slot: int
    x: int          # square, as the game stores it
    y: int
    px: float       # exact place in map pixels, including the part of a step already walked
    py: float
    facing: int     # 0 down, 1 left, 2 up, 3 right
    look: int       # which loaded map sprite
    pal: int
    frame: int
    shown: bool
    enemy: bool = False

    @property
    def name(self):
        return "Max" if self.slot == 0 else f"person {self.slot}"


@dataclass
class Town:
    number: int
    width: int
    height: int
    a: np.ndarray   # MAP_DATA
    b: np.ndarray   # byte_FF72EA: roof picture, door picture, event
    roof: int       # the building whose roof is lifted (word_FFF8D2)
    people: list
    vram: np.ndarray
    ram: np.ndarray
    blocks: dict = field(default_factory=dict)
    open: bool = False  # drawn without any roofs, as in battle


def picture(sheets, a, b, roof):
    """3x3 tile words per square for map words, following sub_10C00."""
    base, extra, roofs, doors = sheets
    n = a & 0x3FF
    out = np.where((n < 0x294)[..., None, None], base[np.minimum(n, 0x293)], extra[np.maximum(n, 0x294) - 0x294])
    out = np.where(((a & DOOR) != 0)[..., None, None], doors[b >> 6 & 15], out)
    covered = ((a & ROOF) != 0) & ((a & ROOF) != roof)
    out = np.where(covered[..., None, None], roofs[b & 63], out)
    h, w = a.shape
    return out.transpose(0, 2, 1, 3).reshape(h * 3, w * 3)


class TownReader:
    def __init__(self, reader):
        self.rd, self.sheets = reader, {}

    def _sheet(self, ptr, n):
        if (ptr, n) not in self.sheets:
            raw = self.rd.rom[ptr : ptr + n * 18]
            self.sheets[ptr, n] = np.frombuffer(raw, ">u2").reshape(-1, 3, 3).astype(np.uint16)
        return self.sheets[ptr, n]

    def words(self, a, b, roof):
        """Picture (3x3 tile words per square) for map words, following sub_10C00."""
        l = self.rd._l
        return picture([self._sheet(l(L[k]), n) for k, n in
                                     (("dword_FFF910", 0x294), ("dword_FFF914", 0x400 - 0x294), ("dword_FFF918", 64), ("dword_FFF91C", 16))], a, b, roof)

    def read(self):
        """The town map on screen this frame, or None. Call after Reader.read(), which copies the memory."""
        rd = self.rd
        r, b, w = rd.r, rd.b, rd._w
        W, H = b("MAP_WIDTH_0"), b("MAP_HEIGHT_0")
        if not (0 < W <= 96 and 0 < H <= 80 and W * H <= 0x1000) or not 0x8000 <= rd._l(L["dword_FFF910"]) < len(rd.rom) - 0x3000:
            return None
        grid = lambda k: r[L[k] & 0xFFFF :][: W * H * 2].copy().view(">u2").reshape(H, W).astype(np.uint16)
        a, bb, roof = grid("MAP_DATA"), grid("byte_FF72EA"), w(L["word_FFF8D2"]) & ROOF
        p = L["MAP_SPRITE_POSITION"] & 0xFFFF
        x0, y0 = int(r[p]), int(r[p + 1])
        if x0 >= 0x80:
            return None
        v = rd.vram()
        # where the camera is: word_FFF8D6 is the tile-map address of the square 6 left of and 5 above the player
        # (sub_115F8); the scroll registers' copies in memory say how much of the step has been shown
        at = w(L["word_FFF8D6"])
        col, row = (at & 0x7E) >> 1, (at & 0xF80) >> 7
        hs, vs = w((L["HORIZONTAL_SCROLL_DATA"] & 0xFFFF) + 2 | 0xFF0000), w((L["VERTICAL_SCROLL_DATA"] & 0xFFFF) + 2 | 0xFF0000)
        wrap = lambda n, m: (n + m // 2) % m - m // 2
        self.cam = ((x0 - 6) * 24 + wrap(-hs - col * 8, 512), (y0 - 5) * 24 + wrap(vs - row * 8, 256))
        self.match = self._match(a, bb, roof, v, x0, y0, col, row)
        people = []
        for i in range(32):
            e = r[p + i * 16 : p + i * 16 + 16].astype(int)
            if e[0] >= 0x80:
                break
            rx, ry = e[4] << 8 | e[5], e[6] << 8 | e[7]
            shown = 0x758 <= rx < 0x8C0 and 0x758 <= ry < 0x8C0  # sub_11092 draws only these
            if i and not shown:
                px, py = int(e[0]) * 24, int(e[1]) * 24
            else:  # sprite place on screen (sub_11092) plus the camera; the art stands 8 pixels above its square
                px, py = rx - 0x70C - 128 + self.cam[0], ry - 0x710 - 128 + self.cam[1] + 8
            people.append(Person(i, int(e[0]), int(e[1]), px, py, FACING[e[2] >> 3 & 3], int(e[3] & 15), int(e[2] >> 5 & 3), int(e[9] >> 5 & 1), shown))
        roof |= camp.inside(b("byte_FFF807"), people[0].x, people[0].y) if people else 0      # the same for the tents, which have no roof in the game
        return Town(b("byte_FFF807"), W, H, a, bb, roof, people, v, r)

    def _match(self, a, b, roof, v, x0, y0, col, row):
        """Share of the squares around the player whose tiles in video memory are this map's."""
        same = n = 0
        ys, xs = range(max(0, y0 - 3), min(a.shape[0], y0 + 4)), range(max(0, x0 - 4), min(a.shape[1], x0 + 5))
        if not len(ys) or not len(xs):
            return 0.0
        want = self.words(a[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1], b[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1], roof)
        plane = v[0xE000 : 0xF000].view(">u2").reshape(32, 64)
        R = (np.arange((ys[0] - y0 + 5) * 3, (ys[-1] - y0 + 6) * 3) + row) % 32
        C = (np.arange((xs[0] - x0 + 6) * 3, (xs[-1] - x0 + 7) * 3) + col) % 64
        return float((plane[np.ix_(R, C)] == want).mean())
