"""Statues and lamps that stand free and are drawn over more than one square: each is cut out of its squares and set up on the lowest row."""
import numpy as np

SQ = 24
_brick = [[0xB01E, 0xB01E]] * 2
_green = [[0x327, 0x328], [0x335, 0x336]], [[0x327, 0x32B], [0x335, 0x33B]]
# the column and the lowest row, the blocks it is drawn with, those that lie round it (their colours are not its own), and what is left without it
ALL = {31: [(37, 27, [[0x35E], [0x367]], (0x2D6, 0xC1), [[0x82D6], [0x80C1]]), (42, 27, [[0x35E], [0x367]], (0x2D6, 0xC1), [[0x82D6], [0x80C1]]),
            (36, 18, [[0x30E], [0x319]], (0x308, 0x1E), [[0xB308], [0xB01E]]), (43, 18, [[0x312], [0x31D]], (0x308, 0x1E), [[0xB308], [0xB01E]]),
            (36, 20, _green[0], (0x1E,), _brick), (42, 20, _green[1], (0x1E,), _brick), (36, 23, _green[0], (0x1E,), _brick), (42, 23, _green[1], (0x1E,), _brick),
            (39, 20, [[0x329, 0x32A], [0x338, 0x339]], (0x31B, 0x31A, 0x31C, 0x337, 0x33A), [[0xB31B, 0xB31B]] * 2)]}


def clear(number, a, b):
    """Takes them out of the map, before anything is built from it."""
    for x, y, blocks, _, plain in ALL.get(number, ()):
        h, w = np.shape(blocks)
        if (a[y - h + 1 : y + 1, x : x + w] & 0x3FF == np.array(blocks)).all():
            a[y - h + 1 : y + 1, x : x + w], b[y - h + 1 : y + 1, x : x + w] = plain, 0


def cut(number, block):
    """The pictures: [(24 x 24 colours, mask)], and for each figure (x, y, [(picture, steps right of its middle, steps up)])."""
    art, out = [], []
    for x, y, blocks, soil, _ in ALL.get(number, ()):
        img = np.block([[block(k) for k in r] for r in blocks])
        ground = np.unique(np.concatenate([block(k).ravel() for k in soil]))
        m = np.pad(np.isin(img, ground), 1, constant_values=True)
        seen = np.zeros_like(m)
        seen[0] = seen[-1] = True
        seen[:, 0] = seen[:, -1] = True
        while True:
            grown = seen.copy()
            grown[1:] |= seen[:-1]
            grown[:-1] |= seen[1:]
            grown[:, 1:] |= seen[:, :-1]
            grown[:, :-1] |= seen[:, 1:]
            grown &= m
            if (grown == seen).all():
                break
            seen = grown
        keep = ~seen[1:-1, 1:-1]
        parts, (h, w) = [], np.shape(blocks)
        for r in range(h):
            for c in range(w):
                at = np.s_[r * SQ : (r + 1) * SQ, c * SQ : (c + 1) * SQ]
                parts.append((len(art), c - (w - 1) / 2, h - 1 - r))
                art.append((img[at], keep[at]))
        out.append((x + w / 2, y, parts))
    return art, out
