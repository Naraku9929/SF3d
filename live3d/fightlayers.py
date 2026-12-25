"""Takes the fight close-up apart into the pieces the game puts together, straight from memory.

bsc00_ (battlesceneengine.asm) sets the screen up like this, and everything else keeps to it:
  plane A   the status windows, and between them the backdrop (tiles 100-27F)
  plane B   the enemy (tiles 280-3FF)
  sprites   the ally (tiles 400-51F), the weapon (520-55F), the block underfoot (560-58F), the message window,
            the status signs (7C0-7DF), and whatever a spell brings
Who is fighting comes from BATTLESCENE_ENEMY and BATTLESCENE_ALLY; -1 means nobody on that side.
"""
from dataclasses import dataclass
import numpy as np
from sf1state import CRAM_IN_STATE, L, VRAM_IN_STATE, draw_words, sprite_pixels, unpack_tiles

FIGHT_VINT = 0x125F36            # VInt_UpdateBattlesceneGraphics
TOP, ROWS = 56, 96               # the backdrop's place on the screen
LUT = np.array([0, 36, 73, 109, 146, 182, 219, 255], np.uint8)
KIND = ((0x100, "back"), (0x280, "enemy"), (0x400, "ally"), (0x520, "weapon"), (0x560, "block"), (0x590, "spell"), (0x680, "window"), (0x7C0, "sign"))


@dataclass
class Layers:
    enemy: int                   # combatant number, or None
    ally: int
    pal: np.ndarray              # the 64 colours as the video chip has them now
    a: np.ndarray                # plane A as it lies on the screen, colour numbers, 0 = nothing
    b: np.ndarray                # plane B
    a_back: np.ndarray           # which of plane A belongs to the backdrop
    a_high: np.ndarray
    b_high: np.ndarray
    slide: int                   # how far the backdrop is scrolled to the right
    drop: int                    # and down: the game jolts it when a blow lands
    sprites: list                # (number, x, y, width, height, word, pixels), front first
    shown: bool


def kind(tile):
    name = "other"
    for first, n in KIND:
        if tile >= first:
            name = n
    return name


def is_fight(reg):
    """The video chip is set up as bsc00_ does it: both planes at E000, scrolled line by line."""
    return reg[2] == 0x38 and reg[4] == 0x07 and reg[11] & 3 == 3


def read(core, ram):
    blob = np.frombuffer(core.save(), np.uint8)
    c = CRAM_IN_STATE
    reg = blob[c + 0x100 : c + 0x120]
    if not is_fight(reg):
        return None
    vram = blob[VRAM_IN_STATE:c].reshape(-1, 2)[:, ::-1].reshape(-1)
    cram = blob[c : c + 0x80].copy().view("<u2").astype(int)
    pal = np.dstack([LUT[cram & 7], LUT[cram >> 3 & 7], LUT[cram >> 6 & 7]])[0]
    vs = blob[c + 0x80 : c + 0x84].copy().view("<u2").astype(int)
    tiles = unpack_tiles(vram)
    word = lambda a, n: vram[a : a + 2 * n].reshape(-1, 2).astype(np.uint16) @ np.array([256, 1], np.uint16)
    words = word(0xE000, 64 * 32).reshape(64, 32)
    img = draw_words(words, tiles)
    img[img & 15 == 0] = 0
    high = np.kron(words >> 15, np.ones((8, 8), np.uint8)).astype(bool)
    back = np.kron(((words & 0x7FF) >= 0x100) & ((words & 0x7FF) < 0x280), np.ones((8, 8), np.uint8)).astype(bool)
    hs = word((int(reg[13]) & 0x3F) << 10, 448).astype(int).reshape(224, 2)
    x, y = np.arange(256)[None], np.arange(224)[:, None]
    out = [(m[(y + v) % 512, (x - h[:, None]) % 256]) for v, h in ((vs[0], hs[:, 0]), (vs[1], hs[:, 1])) for m in (img, high, back)]
    slide = (int(np.median(hs[TOP : TOP + ROWS, 0])) + 128) % 256 - 128
    chain, n, seen = [], 0, set()
    sat = vram[(int(reg[5]) & 0x7E) << 9 :][:512].reshape(64, 8).astype(int)
    while n not in seen and n < 64:
        seen.add(n)
        s = sat[n]
        sy, size, link, w, sx = (s[0] << 8 | s[1]) & 0x3FF, s[2], s[3] & 0x7F, s[4] << 8 | s[5], (s[6] << 8 | s[7]) & 0x1FF
        wd, ht = (size >> 2 & 3) + 1, (size & 3) + 1
        if sx == 0:
            break                # the chip hides everything after such a sprite; the game does not use it here
        px = sprite_pixels(tiles, wd, ht, w)
        chain.append((n, sx - 128, sy - 128, wd * 8, ht * 8, w, np.where(px & 15, px, 0).astype(np.uint8)))
        n = link
        if not n:
            break
    who = [int(ram[L[k] & 0xFFFF]) << 8 | int(ram[(L[k] & 0xFFFF) + 1]) for k in ("BATTLESCENE_ENEMY", "BATTLESCENE_ALLY")]
    return Layers(*(None if v == 0xFFFF else v for v in who), pal, out[0], out[3], out[2], out[1], out[4], slide, (128 - int(vs[0])) % 256 - 128, chain, bool(reg[1] & 0x40))


def paint(sprites, W=256, H=224):
    img = np.zeros((H, W), np.uint8)
    for _, x, y, w, h, _, p in reversed(sprites):
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x0 < x1 and y0 < y1:
            q = p[y0 - y : y1 - y, x0 - x : x1 - x]
            img[y0:y1, x0:x1] = np.where(q, q, img[y0:y1, x0:x1])
    return img


def compose(f):
    """The console's own picture put together again from the pieces: the proof that none is missing or misplaced."""
    img = np.zeros((224, 256), np.uint8)
    if f.shown:
        low, high = paint([s for s in f.sprites]), None
        top = np.zeros((224, 256), bool)
        for s in reversed(f.sprites):  # the frontmost sprite decides, also about its priority
            _, x, y, w, h, word, p = s
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, 256), min(y + h, 224)
            if x0 < x1 and y0 < y1:
                q = p[y0 - y : y1 - y, x0 - x : x1 - x] > 0
                top[y0:y1, x0:x1][q] = bool(word & 0x8000)
        for m, hi in ((f.b, f.b_high), (f.a, f.a_high), (low, top)):
            img = np.where((m > 0) & ~hi, m, img)
        for m, hi in ((f.b, f.b_high), (f.a, f.a_high), (low, top)):
            img = np.where((m > 0) & hi, m, img)
    return f.pal[img]
