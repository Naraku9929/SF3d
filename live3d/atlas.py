"""Every map of the game, unpacked from the ROM by the console's own routines.

The game keeps one map in memory at a time. To draw the neighbouring map as well, its layout, blocks, tiles and
colours are unpacked here with the game's code (sub_1195C and sub_131B2) in a separate little 68000. This never
touches the game that is being played.
"""
import numpy as np
from sf1state import L
from town import Town, picture
from unpack import Decoder

LUT = np.array([0, 36, 73, 109, 146, 182, 219, 255], np.uint8)
LOAD_LAYOUT = 0x175DE            # sub_175DE: unpacks a map's layout from a0 to MAP_DATA and byte_FF72EA


# battles fought inside towns, caves and castles: map: (chapter, region), ...
FOUGHT = {1: [(1, 1)], 26: [(2, 3)], 15: [(2, 4)], 28: [(3, 1)], 35: [(3, 2)], 29: [(4, 2), (4, 5)], 41: [(5, 1)], 42: [(5, 2)], 31: [(6, 2)],
          27: [(6, 3)], 36: [(7, 2)], 16: [(7, 3)], 37: [(8, 1), (8, 2)], 39: [(8, 4)], 43: [(8, 6)]}

HEADQUARTERS = (11, 38)          # run like a battle without enemies, region -1; 0 is wall, 9 something in the way


class Atlas:
    def __init__(self, rom):
        self.rom, self.dec, self.kept, self.sets = rom, Decoder(rom), {}, {}
        self.l = lambda a: int.from_bytes(rom[a : a + 4], "big")
        self.maps = 0x820CC      # pt_Maps, data/maps/entries.asm
        self.tilesets = self.l(self.find_pointer(0x11B4A))
        self.tilesets2 = self.l(self.find_pointer(0x11B4A, 1))

    def find_pointer(self, start, n=0):
        """n-th "movea.l (pointer).l,a0" (2079 xxxxxxxx) at or after an address."""
        a = start
        while True:
            if self.rom[a : a + 2] == b"\x20\x79" and self.rom[a + 2] == 0:
                if n == 0:
                    return self.l(a + 2)
                n -= 1
                a += 4
            a += 2

    def header(self, k):
        a = self.maps + 32 * k
        return [self.l(a + 4 * i) for i in range(6)] + list(self.rom[a + 24 : a + 32])

    def layout(self, k):
        """-> (a, b): MAP_DATA and byte_FF72EA as the console would unpack them."""
        import struct
        from unicorn.m68k_const import UC_M68K_REG_A0, UC_M68K_REG_A7
        uc = self.dec.uc
        uc.mem_write(0xFF0000, b"\0" * 0x10000)
        uc.reg_write(UC_M68K_REG_A0, self.header(k)[4])
        uc.mem_write(0xFFFE00, struct.pack(">I", 0x100))
        uc.reg_write(UC_M68K_REG_A7, 0xFFFE00)
        uc.emu_start(LOAD_LAYOUT, 0x100, count=20_000_000)
        ram = np.frombuffer(bytes(uc.mem_read(0xFF0000, 0x10000)), np.uint8)
        w, h = int(ram[L["MAP_WIDTH_0"] & 0xFFFF]), int(ram[L["MAP_HEIGHT_0"] & 0xFFFF])
        grid = lambda n: ram[L[n] & 0xFFFF :][: w * h * 2].copy().view(">u2").reshape(h, w).astype(np.uint16)
        return grid("MAP_DATA"), grid("byte_FF72EA")

    def battlefield(self, chapter, region):
        """Which map a battle is fought on, and the square of it that is the battle map's corner (sub_8F5C, off_8F9E)."""
        p = self.l(0x8F9E + 4 * (chapter - 1)) + 8 * region if region < 0x80 else 0x8FBE + 8 * (region - 0x80)    # byte_8FBE: the two headquarters
        w = lambda a: int.from_bytes(self.rom[a : a + 2], "big")
        return self.rom[p + 1], w(p + 2), w(p + 4)

    def terrain(self, chapter, region):
        """The kind of ground on every square of a battle or overworld map, as InitializeBattleMap unpacks it."""
        w = lambda a: int.from_bytes(self.rom[a : a + 2], "big")
        at = next(a for a in range(0x26F46, 0x26F80, 2) if w(a) == 0x47FA) + 2  # lea rpt_MapHeaders(pc), a3
        base = at + w(at) - (w(at) >> 15 << 16)
        head = base + w(base + w(base + 2 * (chapter - 1)) + 2 * (region + 1))
        head = base + w(head)
        kinds, W, H, p = self.rom[head : head + 16], self.rom[head + 16], self.rom[head + 17], head + 18
        out = []
        while len(out) < W * H:
            out += [kinds[self.rom[p] & 15]] * ((self.rom[p] >> 4) + 1)
            p += 1
        table = np.frombuffer(self.rom, np.uint8, 0x26BF2 - 0x269FE, 0x269FE)[::4]
        return np.pad(table[np.array(out[: W * H])].reshape(H, W), 1)

    def words(self, k):
        """Picture of any map words of map k, following sub_10C00."""
        h = self.header(k)
        sheet = lambda p, n: np.frombuffer(self.rom[p : p + n * 18], ">u2").reshape(-1, 3, 3).astype(np.uint16)
        sheets = sheet(h[0], 0x294), sheet(h[1], 0x400 - 0x294), sheet(h[2], 64), sheet(h[3], 16)
        return lambda a, b, roof: picture(sheets, a, b, roof)

    def ground(self, k):
        """The kind of ground on each square of map k as its battle has it (-1 where no battle says)."""
        a, _ = self.layout(k)
        out = np.full(a.shape, -1)
        for chapter, region in FOUGHT.get(k, ()):
            _, x, y = self.battlefield(chapter, region)
            t = self.terrain(chapter, region)
            part = out[y : y + t.shape[0], x : x + t.shape[1]]
            part[...] = t[: part.shape[0], : part.shape[1]]
        return out

    def solid(self, k):
        """Map k's layout. Maps made only for battles do not mark blocked squares, so those come from the battle's ground."""
        a, b = self.layout(k)
        if (not (a & 0x8000).any() or k == 37) and k in FOUGHT:   # of the last castle only the lower half is marked
            a = np.where(self.ground(k) <= 0, a | 0x8000, a).astype(a.dtype)
        if k in HEADQUARTERS:
            a = np.where(np.isin(self.terrain(1, -1), (0, 9)), a | 0x8000, a).astype(a.dtype)
        return a, b

    def town(self, k):
        """Map k as it is before anyone has opened anything."""
        a, b = self.solid(k)
        return Town(k, a.shape[1], a.shape[0], a, b, 0, [], None, None)

    def tiles(self, k):
        """The map's two tile sets where the console puts them (0x77C0 and 0x97C0), as pixels."""
        t = self.rom[self.maps + 32 * k + 26]
        if t not in self.sets:
            out = np.zeros((2048, 8, 8), np.uint8)
            first, second = t >> 4, t & 15
            for ptr, at in ((self.l(self.tilesets + 4 * first), 0x77C0), (self.l(self.l(self.tilesets2 + 4 * first) + 4 * second), 0x97C0)):
                w, h, px = self.dec.decompress(self.rom[ptr : ptr + 0x4000])
                a = np.frombuffer(px, np.uint8).reshape(h, w)
                n = w * h // 64
                n = min(n, 2048 - at // 32)
                for i in range(n):  # the console's own reordering (loc_2950): 32-pixel strips of 32-pixel blocks of columns
                    strip, r = divmod(i, 16 * (h // 32))
                    block, r = divmod(r, 16)
                    c, row = divmod(r, 4)
                    y, x = block * 32 + row * 8, strip * 32 + c * 8
                    out[at // 32 + i] = a[y : y + 8, x : x + 8]
            self.sets[t] = out
        return self.sets[t]

    def palette(self, k):
        a = self.header(k)[5]
        v = np.frombuffer(self.rom[a : a + 30], ">u2").astype(int)
        return np.concatenate([[[0, 0, 0]], np.dstack([LUT[v >> 1 & 7], LUT[v >> 5 & 7], LUT[v >> 9 & 7]])[0]]).astype(np.uint8)
