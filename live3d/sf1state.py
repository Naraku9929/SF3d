"""Reads Shining Force's battle state out of the console's memory.

Every RAM address is looked up by its SF1DISASM label (disasm/sf1const.asm), and every
rule below cites the routine it was taken from. Nothing here looks at the picture.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DISASM = ROOT / "disasm" / "SF1DISASM" / "disasm"


def labels():
    text = (DISASM / "sf1const.asm").read_text(errors="replace")
    return {m[1]: int(m[2], 16) for m in re.finditer(r"^(\w+): equ \$([0-9A-Fa-f]+)", text, re.M)}


def enum(prefix):
    out = {}
    for m in re.finditer(rf"^{prefix}(\w+): equ (\d+)", (DISASM / "sf1enums.asm").read_text(errors="replace"), re.M):
        out.setdefault(int(m[2]), m[1])
    return out


L = labels()
ENEMY = enum("ENEMY_")
FACING_WORD = ("down", "left", "up", "right")
FACING_VEC = ((0, 1), (-1, 0), (0, -1), (1, 0))
# SPRITE_DIRECTION meaning comes from sub_ADB8 ("coordinates of tile sprite is facing"):
# 0 -> y+1, 1 -> x-1, 2 -> y-1, 3 -> x+1. The FACING_* names in sf1enums.asm read the other
# way round (FACING_DOWN = 2 is set by the routine that moves UP), so the code is followed.
# sub_9BD0 unpacks the active unit's four poses to these buffers: front, back, side, mirrored side.
# sub_853E uses FF4240 for up, sub_86DA FF4480 for left, sub_8650 FF46C0 for right.
POSE_BUFFERS = (0xFF4000, 0xFF4240, 0xFF4480, 0xFF46C0)
BATTLEFIELD_VINTS = (0x9A8A, 0x9A8C, 0xB4F8)  # per-frame routines that run only on the battlefield

SCENE_VINTS = (0x8034, 0x12C36E)               # people walking by themselves, and the ground shaking: on the battlefield too, in a scene before or after a battle
BATTLE_SCENES = (0x81C4, 0x82F6)                # BattleLoop -> the scene before it, the scene after it

VRAM_IN_STATE = 16 + 0x10000 + 0x2000 + 1 + 4 + 0x10 + 0x400  # Genesis Plus GX state layout
CRAM_IN_STATE = VRAM_IN_STATE + 0x10000


@dataclass
class Unit:
    slot: int
    entity: int
    enemy: bool
    name: str
    x: int
    y: int
    home: tuple      # square stored in COMBATANT_DATA
    moving: bool     # the unit the player or the AI is walking right now
    facing: int
    hp: int
    max_hp: int
    tile: int        # first VRAM tile of its 24x24 sprite
    pal: int
    walked: tuple = None      # the walker's exact place between two squares
    drift: tuple = (0.0, 0.0)  # how far a cutscene has walked its sprite from that square, in squares


@dataclass
class Battle:
    width: int
    height: int
    cursor: tuple
    cursor_visible: bool
    screen: tuple
    units: list
    terrain: np.ndarray
    turn: int
    ram: np.ndarray = field(repr=False)
    vram: np.ndarray = field(repr=False)


class Reader:
    def __init__(self, core, rom_path):
        self.core = core
        self.rom = Path(rom_path).read_bytes()
        self.poses = {}
        self.facing = {}
        self.scrolled = None

    # raw access -------------------------------------------------------
    def _w(self, a):
        a &= 0xFFFF
        return int(self.r[a]) << 8 | int(self.r[a + 1])

    def _l(self, a):
        return self._w(a) << 16 | self._w(a + 2)

    def b(self, label):
        return int(self.r[L[label] & 0xFFFF])

    def vram(self):
        blob = self.core.save()
        return np.frombuffer(blob, np.uint8, 0x10000, VRAM_IN_STATE).reshape(-1, 2)[:, ::-1].reshape(-1)

    def staged(self):
        """Is a scene before or after a battle being played? Its caller is on the program's stack then."""
        s = self.core.stack()
        return any(int.from_bytes(s[i : i + 4], "big") in BATTLE_SCENES for i in range(0, len(s) - 3, 2))

    # ------------------------------------------------------------------
    def read(self):
        """Battle state for this frame, or None when the battlefield is not on screen."""
        self.r = self.core.ram()
        now = self._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"])
        if now not in BATTLEFIELD_VINTS and not (now in SCENE_VINTS and self.staged()):
            return None
        w, h = self._w(L["MAP_WIDTH"]), self._w(L["MAP_HEIGHT"])
        if not (0 < w <= 64 and 0 < h <= 64):
            return None
        v = self.vram()
        cursor = (self.b("CURSOR_POSITION_X"), self.b("CURSOR_POSITION_Y"))
        walking = self.b("byte_FFB4D3")  # slot whose own sprite is hidden while it walks (UpdateBattlefieldSprites)
        walker_shown = self._w(L["SPRITE_03_PROPERTIES"]) != 1
        units = []
        for i in range(32):
            a = (L["COMBATANT_DATA"] & 0xFFFF) + i * 16
            ent = int(self.r[a])
            if ent == 0xFF:
                self.facing.pop(i, None)
                continue
            home = tuple((int(self.r[a + k]) + 128) % 256 - 128 for k in (1, 2))  # -1: just outside the map
            moving = i == walking and walker_shown
            x, y = cursor if moving else home  # LoadCursorSpriteData draws the walker at the cursor
            enemy = ent >= 0x80
            base = "ENEMY_DATA" if enemy else "FORCE_MEMBERS_DATA"
            s = (L[base] & 0xFFFF) + (ent & 0x7F) * 40
            if enemy:
                kind = self.rom[self._l(L["ENEMIES_LIST_POINTER"]) + (ent & 0x7F) * 4]
                name = ENEMY.get(kind, "?").replace("_", " ").title()
            else:
                name = bytes(self.r[s : s + 10]).split(b"\0")[0].decode("ascii", "replace")
            tile = 0x100 + i * 0x12
            units.append(Unit(i, ent, enemy, name, x, y, home, moving, self._facing(i, moving, tile, v),
                              self._w(s + 20), self._w(s + 18), tile, 3 if enemy else 2))
        self._walk(units)
        self._drift(units)
        n = w * h
        ta = L["TERRAIN_DATA"] & 0xFFFF
        ids = self.r[ta : ta + n]
        table = np.frombuffer(self.rom, np.uint8, 0x26BF2 - 0x269FE, 0x269FE)[::4]  # table_TerrainData, LoadMoveCosts
        terrain = table[np.minimum(ids, len(table) - 1)].reshape(h, w).copy()
        vis = self._w(L["SPRITE_54_PROPERTIES"]) > 1  # 0 or 1 = parked off screen
        return Battle(w, h, cursor, vis, (self.b("SCREEN_POSITION"), int(self.r[(L["SCREEN_POSITION"] & 0xFFFF) + 1])),
                      units, terrain, self.b("CURRENT_BATTLE_TURN"), self.r, v)

    def _walk(self, units):
        """The walker's own sprite (SPRITE_03_PROPERTIES) and the background's scroll move a few pixels each frame, while
        its square changes at once (LoadCursorSpriteData, sub_8A22, sub_8A8A). At rest the scroll is -4 and 8."""
        a = L["SPRITE_03_PROPERTIES"] & 0xFFFF
        small = lambda v: (v + 128) % 256 - 128
        h, v = small(self._w((L["HORIZONTAL_SCROLL_DATA"] & 0xFFFF) + 2) + 4), small(self._w((L["VERTICAL_SCROLL_DATA"] & 0xFFFF) + 2) - 8)
        sx, sy = self.b("SCREEN_POSITION"), int(self.r[(L["SCREEN_POSITION"] & 0xFFFF) + 1])
        for u in units:
            if u.moving:
                x, y = sx + (self._w(a + 6) - 0x7C - h) / 24, sy + (self._w(a) - 0x70 + v) / 24
                if abs(x - u.x) <= 1.01 and abs(y - u.y) <= 1.01:
                    u.walked = x, y

    def _drift(self, units):
        """In cutscenes the game walks people by moving their sprite entry in SPRITE_22_PROPERTIES onwards, and writes
        the square to COMBATANT_DATA only before or after the walk. UpdateBattlefieldSprites sets those entries from
        the squares, so any difference that is not the camera's own scrolling is such a walk."""
        a = L["SPRITE_22_PROPERTIES"] & 0xFFFF
        sx, sy = self.b("SCREEN_POSITION"), int(self.r[(L["SCREEN_POSITION"] & 0xFFFF) + 1])
        # the camera's speed stays set after it has stopped: it rests when the scroll is that of whole squares for two frames
        at = sx, sy, self._w((L["HORIZONTAL_SCROLL_DATA"] & 0xFFFF) + 2), self._w((L["VERTICAL_SCROLL_DATA"] & 0xFFFF) + 2)
        rests, self.scrolled = at[2:] == (0xFFFC, 8) and at == self.scrolled, at
        off = {}
        for u in units:
            y, x = self._w(a + u.slot * 8), self._w(a + u.slot * 8 + 6)
            own = u.tile <= (self._w(a + u.slot * 8 + 4) & 0x7FF) < u.tile + 18  # a menu's icons borrow these entries
            if own and not u.moving and 0x60 <= x <= 0x188 and 0x50 <= y <= 0x188:
                off[u.slot] = x - (u.x - sx) * 24 - 0x7C, y - (u.y - sy) * 24 - 0x70
        if not off:
            return
        seen = list(off.values())
        scroll = max(seen, key=lambda d: (seen.count(d), d == (0, 0)))
        still = rests or self.b("CAMERA_XSPEED") == self.b("CAMERA_YSPEED") == 0
        if scroll != (0, 0) and (still or seen.count(scroll) < 3):
            scroll = (0, 0)
            if not still:
                return
        for u in units:
            if u.slot in off:
                d = off[u.slot][0] - scroll[0], off[u.slot][1] - scroll[1]
                if d != (0, 0) and max(map(abs, d)) <= 8 * 24:
                    u.drift = d[0] / 24, d[1] / 24

    def _facing(self, i, moving, tile, v):
        art = v[tile * 32 : tile * 32 + 0x120].tobytes()
        if moving:
            loaded = None
            for d, a in zip((0, 2, 1, 3), POSE_BUFFERS):
                a &= 0xFFFF
                pose = self.r[a : a + 0x120].tobytes()
                self.poses[pose] = d
                if pose == art:
                    loaded = d
            # SPRITE_DIRECTION can change without the walker turning (blocked or paused), so the pose the
            # game has actually loaded for it decides; the direction byte only fills in if none matches
            self.facing[i] = self.b("SPRITE_DIRECTION") & 3 if loaded is None else loaded
        else:
            # the pose the game has loaded for this unit; units start on their front pose (sub_9872)
            self.facing[i] = self.poses.get(art, self.facing.get(i, 0))
        return self.facing[i]

    # map as the game laid it out: 3x3 tiles per square at FF5000 (sub_9126)
    def map_tiles(self, bt):
        a = L["MAP_SPRITE_POSITION"] & 0xFFFF
        m = bt.ram[a : a + bt.width * bt.height * 18].astype(np.uint16)
        return (m[0::2] << 8 | m[1::2]).reshape(bt.height * 3, bt.width * 3)

    def palettes(self, name="PALETTE_1_BASE"):
        a = L[name] & 0xFFFF
        raw = self.r[a : a + 128].astype(np.uint16)
        v = raw[0::2] << 8 | raw[1::2]
        lut = np.array([0, 36, 73, 109, 146, 182, 219, 255], np.uint8)
        return np.dstack([lut[(v >> 1) & 7], lut[(v >> 5) & 7], lut[(v >> 9) & 7]])[0]


def unpack_tiles(vram):
    a = vram.reshape(2048, 32)
    px = np.empty((2048, 64), np.uint8)
    px[:, 0::2], px[:, 1::2] = a >> 4, a & 15
    return px.reshape(2048, 8, 8)


def draw_words(words, tiles):
    """Tilemap words -> palette indices (0-63) with 0,16,32,48 being transparent."""
    t = tiles[words & 0x7FF]
    hf, vf = (words & 0x800) != 0, (words & 0x1000) != 0
    t = np.where(hf[..., None, None], t[..., ::-1], t)
    t = np.where(vf[..., None, None], t[..., ::-1, :], t)
    t = t + ((words >> 13 & 3) * 16).astype(np.uint8)[..., None, None]
    h, w = words.shape
    return t.transpose(0, 2, 1, 3).reshape(h * 8, w * 8)


def sprite24(tiles, first):
    """A 3x3-tile sprite (column-major, as the VDP stores it) as a 24x24 index image."""
    return tiles[first : first + 9].reshape(3, 3, 8, 8).transpose(1, 2, 0, 3).reshape(24, 24)


def sprite_list(vram, sat=0xF000):
    """The video chip's sprite list, in drawing order (follows the link chain)."""
    s = vram[sat : sat + 640].reshape(80, 8).astype(int)
    out, n, seen = [], 0, set()
    while n not in seen and n < 80:
        seen.add(n)
        y, size, link, word, x = (s[n][0] << 8 | s[n][1]) & 0x3FF, s[n][2], s[n][3] & 0x7F, s[n][4] << 8 | s[n][5], (s[n][6] << 8 | s[n][7]) & 0x1FF
        out.append((n, x - 128, y - 128, (size >> 2 & 3) + 1, (size & 3) + 1, word))
        n = link
        if not n:
            break
    return out


def sprite_pixels(tiles, w, h, word):
    img = tiles[[(word + i) & 0x7FF for i in range(w * h)]].reshape(w, h, 8, 8).transpose(1, 2, 0, 3).reshape(h * 8, w * 8)
    if word & 0x800:
        img = img[:, ::-1]
    if word & 0x1000:
        img = img[::-1]
    return img + (word >> 13 & 3) * 16


def paint_sprites(tiles, sprites, W=256, H=224):
    """Index image (0 = nothing) plus which sprite owns each pixel."""
    img, owner = np.zeros((H, W), np.uint8), np.full((H, W), -1, np.int16)
    for n, x, y, w, h, word in reversed(sprites):
        if x <= -w * 8 or y <= -h * 8 or x >= W or y >= H:
            continue
        p = sprite_pixels(tiles, w, h, word)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w * 8, W), min(y + h * 8, H)
        p = p[y0 - y : y1 - y, x0 - x : x1 - x]
        m = (p & 15) != 0
        img[y0:y1, x0:x1][m] = p[m]
        owner[y0:y1, x0:x1][m] = n
    return img, owner


def plane(vram, tiles, base, cols=64, rows=32):
    raw = vram[base : base + cols * rows * 2].astype(np.uint16)
    return draw_words((raw[0::2] << 8 | raw[1::2]).reshape(rows, cols), tiles)


def window_layer(bt_ram, vram, tiles, W=256, H=224):
    """The menus and message windows: the game keeps them alone on plane A (C000)."""
    w = lambda a: int(bt_ram[a]) << 8 | int(bt_ram[a + 1])
    img = plane(vram, tiles, 0xC000)
    sx, sy = -w(L["HORIZONTAL_SCROLL_DATA"] & 0xFFFF) % 512, w(L["VERTICAL_SCROLL_DATA"] & 0xFFFF) % 256
    img = np.roll(img, (-sy, -sx), (0, 1))[:H, :W].copy()
    img[(img & 15) == 0] = 0
    return img
