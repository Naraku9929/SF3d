"""Minimal libretro host for the Genesis Plus GX core (ctypes only).

The core is the emulator; nothing here ever writes to the game's memory.
"""
import ctypes as C
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DLL = HERE / "core" / "genesis_plus_gx_libretro.dll"

B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X = range(10)
# libretro joypad ids -> Mega Drive buttons on this core: Y=A, B=B, A=C, START=Start
PAD = {"A": Y, "B": B, "C": A, "START": START, "UP": UP, "DOWN": DOWN, "LEFT": LEFT, "RIGHT": RIGHT}

ENV = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
VID = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
AUD = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
AUB = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t)
POL = C.CFUNCTYPE(None)
INP = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)
LOG = C.CFUNCTYPE(None, C.c_int, C.c_char_p)


class GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


class Geometry(C.Structure):
    _fields_ = [("bw", C.c_uint), ("bh", C.c_uint), ("mw", C.c_uint), ("mh", C.c_uint), ("aspect", C.c_float)]


class Timing(C.Structure):
    _fields_ = [("fps", C.c_double), ("rate", C.c_double)]


class AVInfo(C.Structure):
    _fields_ = [("geometry", Geometry), ("timing", Timing)]


class Core:
    def __init__(self, rom_path, work_dir):
        self.lib = C.CDLL(str(DLL))
        self.work = str(Path(work_dir)).encode()
        self._workbuf = C.create_string_buffer(self.work)
        self.pixfmt = 0
        self._vars = {}
        self.pads = [set(), set()]
        self.audio = bytearray()
        self.frame = None
        self.frames = 0
        self.a7, self._maybe = 144495, None                 # where the snapshot keeps the stack pointer, in the build of the core used here
        self._log = LOG(lambda level, fmt: None)
        # keep references to callbacks for the life of the core
        self._cb = (ENV(self._env), VID(self._video), AUD(self._sample), AUB(self._batch), POL(lambda: None), INP(self._input))
        L = self.lib
        for name, cb in zip(("environment", "video_refresh", "audio_sample", "audio_sample_batch", "input_poll", "input_state"), self._cb):
            fn = getattr(L, "retro_set_" + name)
            fn.argtypes = [type(cb)]
            fn.restype = None
            fn(cb)
        L.retro_get_memory_data.restype = C.c_void_p
        L.retro_get_memory_size.restype = C.c_size_t
        L.retro_serialize_size.restype = C.c_size_t
        L.retro_serialize.argtypes = L.retro_unserialize.argtypes = [C.c_void_p, C.c_size_t]
        L.retro_serialize.restype = L.retro_unserialize.restype = C.c_bool
        L.retro_load_game.argtypes = [C.POINTER(GameInfo)]
        L.retro_load_game.restype = C.c_bool
        L.retro_init()
        data = Path(rom_path).read_bytes()  # opened read-only
        self._rombuf = C.create_string_buffer(data, len(data))
        info = GameInfo(str(rom_path).encode(), C.cast(self._rombuf, C.c_void_p), len(data), None)
        if not L.retro_load_game(C.byref(info)):
            raise RuntimeError("core refused the ROM")
        av = AVInfo()
        L.retro_get_system_av_info(C.byref(av))
        self.fps, self.rate = av.timing.fps, av.timing.rate
        self.state_size = L.retro_serialize_size()
        self._state = C.create_string_buffer(self.state_size)
        size = L.retro_get_memory_size(2)
        assert size >= 0x10000, "no work RAM exposed"
        self._ram = np.ctypeslib.as_array(C.cast(L.retro_get_memory_data(2), C.POINTER(C.c_uint8)), (0x10000,))

    # -- callbacks
    def _env(self, cmd, data):
        cmd &= 0xFFFF
        if cmd == 10:  # SET_PIXEL_FORMAT
            self.pixfmt = C.cast(data, C.POINTER(C.c_uint))[0]
            return True
        if cmd in (9, 31):  # system / save directory
            C.cast(data, C.POINTER(C.c_char_p))[0] = C.cast(self._workbuf, C.c_char_p)
            return True
        if cmd == 3:  # CAN_DUPE
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        if cmd == 16:  # SET_VARIABLES: remember each option's default (its first value)
            p = C.cast(data, C.POINTER(C.c_char_p))
            i = 0
            while p[i]:
                self._vars[p[i]] = C.create_string_buffer(p[i + 1].split(b"; ", 1)[1].split(b"|")[0])
                i += 2
            return True
        if cmd == 15:  # GET_VARIABLE
            p = C.cast(data, C.POINTER(C.c_char_p))
            if p[0] in self._vars:
                C.cast(data, C.POINTER(C.c_void_p))[1] = C.addressof(self._vars[p[0]])
                return True
            return False
        if cmd == 27:  # GET_LOG_INTERFACE (this core calls it without checking)
            C.cast(data, C.POINTER(C.c_void_p))[0] = C.cast(self._log, C.c_void_p)
            return True
        return False

    def _video(self, data, w, h, pitch):
        if not data:
            return
        bpp = 4 if self.pixfmt == 1 else 2
        raw = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_uint8)), (h * pitch,)).reshape(h, pitch)[:, : w * bpp].copy()
        self.raw = (raw, w, h)
        self.frame = None

    def _sample(self, l, r):
        self.audio += np.array([l, r], np.int16).tobytes()

    def _batch(self, data, n):
        self.audio += C.string_at(data, n * 4)
        return n

    def _input(self, port, device, index, ident):
        return 1 if port < 2 and device == 1 and ident in self.pads[port] else 0

    # -- api
    def press(self, *names, port=0):
        self.pads[port] = {PAD[n] for n in names}

    def run(self, n=1):
        for _ in range(n):
            self.lib.retro_run()
            self.frames += 1

    def rgb(self):
        """Last picture the VDP produced, h x w x 3."""
        raw, w, h = self.raw
        if self.pixfmt == 1:
            return raw.reshape(h, w, 4)[:, :, 2::-1].copy()
        v = raw.view("<u2").astype(np.uint32)
        if self.pixfmt == 2:
            r, g, b = v >> 11, (v >> 5) & 63, v & 31
            return np.dstack([r * 255 // 31, g * 255 // 63, b * 255 // 31]).astype(np.uint8)
        return np.dstack([((v >> 10) & 31) * 255 // 31, ((v >> 5) & 31) * 255 // 31, (v & 31) * 255 // 31]).astype(np.uint8)

    def ram(self):
        """Copy of 68000 work RAM FF0000-FFFFFF in console byte order."""
        return self._ram.reshape(-1, 2)[:, ::-1].reshape(-1).copy()

    def poke(self, a, v):
        """Writes one byte of work RAM. Only for skip.py: nothing else in the app changes the game."""
        self._ram[(a & 0xFFFF) ^ 1] = v

    def sram(self, data=None):
        """Cartridge save memory (the game's own save files): returns it, or restores it before play starts."""
        n, p = self.lib.retro_get_memory_size(0), self.lib.retro_get_memory_data(0)
        if data is not None and p and len(data) <= 0x10000:
            C.memmove(p, data, len(data))
        return C.string_at(p, n) if p and n else b""

    def save(self):
        assert self.lib.retro_serialize(self._state, self.state_size)
        return self._state.raw

    def stack(self):
        """The program's stack, from the stack pointer up to the end of memory: who called whom, right now. The pointer is only
        found in the core's own snapshot (0.02 ms); where it sits there is checked every time and looked for again if it moved."""
        assert self.lib.retro_serialize(self._state, self.state_size)
        snap = np.frombuffer(self._state, np.uint8)
        if not self._registers(snap, self.a7):
            if self.frames % 30:
                return b""
            u = snap.astype(np.uint32)
            maybe = np.flatnonzero((snap[2:-8] == 0xFF) & (snap[:-10] % 2 == 0) & (snap[1:-9] >= 0x80) & (snap[4:-6] % 2 == 0) & (snap[7:-3] == 0) & (u[9:-1] & 0xF8 == 0x20))
            maybe = {int(o) for o in maybe if self._registers(snap, o)}
            self._maybe = maybe if self._maybe is None else self._maybe & maybe
            if len(self._maybe) != 1:
                self._maybe = self._maybe or None
                return b""
            self.a7 = min(self._maybe)
        sp = int(snap[self.a7]) | int(snap[self.a7 + 1]) << 8
        return self.ram()[sp:].tobytes()

    @staticmethod
    def _registers(snap, o):
        """Do A7, PC and SR of the 68000 stand here? (stack in work RAM, program in the cartridge, supervisor mode)"""
        a7, pc, sr = (int.from_bytes(snap[o + i : o + j].tobytes(), "little") for i, j in ((0, 4), (4, 8), (8, 10)))
        return a7 >> 16 in (0xFF, 0xFFFF) and a7 & 0x8001 == 0x8000 and 0x200 <= pc < 0x180000 and not pc & 1 and sr & 0xF8E0 == 0x2000

    def load(self, blob):
        assert self.lib.retro_unserialize(C.create_string_buffer(blob, len(blob)), len(blob))
