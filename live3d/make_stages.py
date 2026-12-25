"""Makes stages.npz (fightscene.py does so when it is not there): for each fight backdrop, where its walls meet the ground, and a floor tile to lay in front.

A floor tile is one of the game's own map pictures, redrawn with the colours of the ground painted in the backdrop, in
the same proportions. It is kept as colour numbers, so that it fades and flashes with the rest of the picture.
"""
from pathlib import Path
import struct
import numpy as np
from atlas import LUT, Atlas
from sf1state import draw_words

HERE = Path(__file__).resolve().parent
ROM = (HERE.parent / "SHININGF_U.68K").read_bytes()
BACK = HERE.parent / "disasm/SF1DISASM/disasm/data/graphics/battles/backgrounds"
# number: (map and picture of the floor, squares per world unit, [(column, row) along the foot of everything that stands]).
# The pictures join up with themselves left and right; the columns count from the middle of the screen.
STAGE = {
    0: ((20, 0x84), [(0, 82)]),
    8: ((39, 0x2BB), [(0, 80)]),
    9: ((39, 0x2D5), [(0, 78), (56, 78), (57, 95), (76, 95), (92, 80), (136, 78), (138, 87), (160, 87), (161, 78)]),
    10: ((19, 0x2F6), [(0, 80), (92, 80), (96, 90), (106, 95), (140, 95), (150, 88), (153, 80)]),
    11: ((28, 0x4), [(0, 68), (40, 64), (64, 66), (96, 70), (98, 89), (126, 89), (128, 72), (200, 66)]),
    12: ((28, 0x4), [(0, 76), (20, 80), (50, 83), (66, 84), (150, 84), (152, 76), (170, 71), (220, 70)]),
    13: ((26, 0x4), [(0, 72), (20, 76), (32, 78), (82, 78), (96, 74), (104, 72), (126, 66), (130, 64), (206, 64)]),
    14: ((38, 0x2B5), [(0, 73), (30, 77), (64, 77), (74, 74), (110, 73), (111, 94), (136, 94), (137, 72), (160, 66), (196, 64), (230, 66)]),
    15: ((18, 0x61), [(0, 72)]),
    16: ((34, 0x2B7), [(0, 71), (36, 64), (78, 63), (100, 68), (124, 73), (125, 95), (146, 95), (147, 72), (160, 70), (190, 65), (230, 67)]),
    17: ((19, 0x2F6), [(0, 76), (80, 76), (86, 80), (122, 80), (130, 88), (160, 90), (172, 90), (176, 76)]),
    19: ((26, 0x4), [(0, 82), (118, 83), (124, 93), (180, 93), (190, 84)]),
    20: ((26, 0x4), [(0, 78), (32, 79), (36, 92), (60, 92), (64, 79), (100, 79), (112, 92), (176, 92), (184, 78)]),
    21: ((26, 0x4), [(0, 94), (28, 94), (36, 80), (114, 80), (120, 93), (160, 93), (164, 80), (234, 80), (242, 93)]),
    22: ((18, 0x61), [(0, 74)]),
    23: ((26, 0x4), [(0, 94), (124, 94), (134, 84), (142, 75), (160, 72), (236, 72), (244, 80), (252, 90)]),
    24: ((26, 0x4), [(0, 80)]),
    26: ((26, 0x4), [(0, 68), (96, 68), (104, 77), (116, 80), (126, 78), (160, 77), (176, 70), (190, 67)]),
    27: ((16, 0x188), [(0, 69), (112, 95), (146, 95), (150, 62), (232, 61), (252, 68)]),
    28: ((26, 0x4), [(0, 68), (50, 73), (90, 73), (110, 79), (140, 78), (160, 77), (180, 68)]),
    29: ((26, 0x4), [(0, 74), (116, 74), (118, 77), (164, 77), (168, 73)]),
    30: ((29, 0x2A3), [(0, 74), (40, 78), (80, 81), (128, 84), (160, 80), (188, 74)]),
    31: ((33, 0x395), [(0, 67)]),
    32: ((43, 0x2E6), [(0, 80), (52, 80), (54, 85), (112, 85), (116, 79), (130, 81), (144, 83), (152, 86), (186, 85), (192, 81), (204, 84), (252, 84)]),
    34: ((39, 0x2BB), [(0, 78)]),
    35: ((2, 0x295), [(0, 77)]),
    36: ((37, 0x2D3), [(0, 70)]),
    37: ((26, 0x4), [(0, 77), (116, 78), (122, 82), (140, 84), (160, 83), (168, 78), (170, 77)]),
    38: ((39, 0x2BB), [(0, 72), (54, 76), (57, 80), (76, 80), (100, 77), (108, 80), (126, 80), (132, 72), (150, 69), (190, 69), (216, 72)]),
}
for same, n in {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 18: 17, 33: 32}.items():
    STAGE[same] = STAGE[n]


def picture(at, names, n):
    """Backdrop n as colour numbers, 96 x 256. The first file of the two is the right half."""
    half = []
    for k in names[2 * n : 2 * n + 2]:
        d = (BACK / f"background{k:02d}.bin").read_bytes()
        if not half:
            v = np.frombuffer(d[:32], ">u2").astype(int)
            pal = np.dstack([LUT[v >> 1 & 7], LUT[v >> 5 & 7], LUT[v >> 9 & 7]])[0]
            d = d[32:]
        w, h, px = at.dec.decompress(d + bytes(4096))
        half.append(np.frombuffer(px, np.uint8).reshape(h, w) & 15)
    return np.hstack(half[::-1]), pal


def feet(points):
    x, y = np.array(points, float).T
    return np.roll(np.interp(np.arange(256), np.r_[x, x[0] + 256], np.r_[y, y[0]]), 128)


def redraw(tile, bright, ground, pal):
    """The tile in the colours of the painted ground: its darkest spots get the darkest colour there, and so on."""
    lum = lambda p: p.astype(float) @ (0.3, 0.59, 0.11)
    many = np.bincount(ground, minlength=16) / len(ground)
    many[many < 0.03] = 0                                 # stray specks
    order = np.argsort(lum(pal))
    edge = np.cumsum(many[order]) / many.sum()
    out = np.zeros(tile.shape, np.uint8)
    shade = lum(bright)[tile]
    for v in np.unique(shade):
        q = (shade < v).mean() + (shade == v).mean() / 2
        out[shade == v] = order[min(np.searchsorted(edge, q), 15)]
    return out


def make():
    at = Atlas(ROM)
    names = [int(l.split("ackground")[-1]) for l in (BACK / "entries.asm").read_text("latin1").splitlines() if "dc.l" in l]
    out = {}
    for n, ((k, block), points) in STAGE.items():
        art, pal = picture(at, names, n)
        foot = feet(points)
        below = np.arange(96)[:, None] > foot + 2
        tile = draw_words(at.words(k)(np.array([[block]], np.uint16), np.zeros((1, 1), np.uint16), 0), at.tiles(k)) & 15
        out[f"foot{n}"] = foot.astype(np.float32)
        g = art[below]
        out[f"tile{n}"] = redraw(tile, at.palette(k), g[g > 0], pal)
    np.savez_compressed(HERE / "stages.npz", **out)
    print(len(out) // 2, "stages")


if __name__ == "__main__":
    make()
