"""Unpacks the game's compressed pictures by letting the game's own code do it, in a separate little 68000 (the Unicorn emulator).

Each routine is stopped when its pixels are complete in memory, one byte each, before they are packed into tiles. At that point only
the pixels where the colour changes are written, as 0x80 | colour; the others repeat the one before (DecompressGraphics, 0x25D0).
"""
import struct
import sys
from pathlib import Path
import numpy as np

VENV = Path(__file__).resolve().parents[1] / ".venv" / "Lib" / "site-packages"
if VENV.is_dir() and str(VENV) not in sys.path:
    sys.path.append(str(VENV))
from unicorn import UC_ARCH_M68K, UC_MODE_BIG_ENDIAN, Uc
from unicorn.m68k_const import UC_CPU_M68K_M68000, UC_M68K_REG_A0, UC_M68K_REG_A7

PICTURE, SPRITE = (0x25D0, 0x28C6), (0x29F8, 0x2CE0)     # where each routine starts, and where its pixels are complete
SOURCE, MEMORY, STACK, PIXELS = 0x800000, 0xFF0000, 0xFFFE00, 0xFF0FFE


class Decoder:
    def __init__(self, rom):
        self.uc = uc = Uc(UC_ARCH_M68K, UC_MODE_BIG_ENDIAN)
        uc.ctl_set_cpu_model(UC_CPU_M68K_M68000)
        uc.mem_map(0, 0x400000)
        uc.mem_map(SOURCE, 0x100000)
        uc.mem_map(MEMORY, 0x10000)
        uc.mem_write(0, bytes(rom))

    def run(self, data, start, stop):
        uc = self.uc
        uc.mem_write(MEMORY, bytes(0x10000))
        uc.mem_write(SOURCE, bytes(data) + bytes(64))
        uc.mem_write(STACK, struct.pack(">I", 0x100))    # somewhere to return to
        uc.reg_write(UC_M68K_REG_A0, SOURCE)
        uc.reg_write(UC_M68K_REG_A7, STACK)
        uc.emu_start(start, stop, count=50_000_000)

    def pixels(self, w, h):
        raw = np.frombuffer(bytes(self.uc.mem_read(PIXELS, w * h)), np.uint8)
        last = np.maximum.accumulate(np.where(raw & 0x80, np.arange(len(raw)), -1))
        return w, h, np.where(last >= 0, raw[last] & 15, 0).astype(np.uint8).tobytes()

    def decompress(self, data):
        """-> width, height, one colour number per pixel."""
        self.run(data, *PICTURE)
        w, h = self.uc.mem_read(PIXELS - 2, 2)
        return self.pixels(w * 8, h * 8)

    def decompress_mapsprite(self, data):
        self.run(data, *SPRITE)
        return self.pixels(48, 24)
