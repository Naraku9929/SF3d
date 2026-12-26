"""Round things: tables, stools, barrels, pots, wells. The game draws each from the front and a little from above, on one or
more squares. Here each is turned on a lathe: a list of rings, each with its place in the picture and its height in the world,
and the picture is wrapped round them. Where they stand is in round_places.py, found by comparing the maps' pictures.
"""
import numpy as np

SIZE = {"table4": (2, 1), "table10": (2, 1), "table11": (3, 2), "table31": (2, 1), "mast40": (1, 3), "caps42": (1, 2), "pod16": (1, 2), "gem37": (1, 2), "pole15": (1, 3)}  # squares, where it is not one
# All picture places are in pixels from the top left of the square the thing stands on, which may be more than one square big.
# cx: middle; flat: how flat a ring looks in the picture (height / width); rings: (y of its middle, radius, height in squares), top one first
# rim: (y, radius, y, radius) in the picture for the edge of a table top or seat, which is thin and dark
# at: where the middle stands, in squares; deep: depth / width in the world; legs: (radius, height, colour spot) or foot: the same for one leg
SHAPES = {
    "stool": dict(cx=12, flat=.70, rings=[(0.3, 5.9, .36), (1.5, 5.9, .29)], rim=(1.0, 6.0, 1.8, 6.0), legs=(4.0, .29, (6.5, 9.5))),
    "stool38": dict(cx=12, flat=.62, rings=[(0.3, 6.2, .36), (2.0, 6.2, .28), (6.5, 5.6, 0)]),
    "greentable": dict(cx=12, flat=.74, rings=[(8.7, 9.8, .55), (9.7, 9.8, .47)], rim=(9.7, 10.0, 10.8, 10.0), legs=(6.8, .47, (6.2, 20.5))),
    "smalltable": dict(cx=12, flat=.74, rings=[(8.7, 9.8, .55), (9.7, 9.8, .47)], rim=(9.7, 10.0, 10.8, 10.0), legs=(6.8, .47, (24, 9))),
    "barrel": dict(cx=12.4, flat=.48, rings=[(5.0, 7.3, .86), (9.0, 8.6, .62), (13.5, 8.8, .36), (18.3, 7.6, 0)]),
    "pot": dict(cx=12, flat=.48, rings=[(5.7, 6.6, .80), (7.6, 5.6, .68), (11.0, 8.3, .48), (15.0, 8.6, .26), (18.6, 6.3, 0)]),
    "well": dict(cx=12, flat=.48, rings=[(6.0, 11.0, .62), (13.6, 10.8, 0)]),
    "well34": dict(cx=11.8, flat=.42, rings=[(5.2, 9.6, .70), (17.2, 9.6, 0)]),
    "stumpwell": dict(cx=12, flat=.62, rings=[(7.6, 11.4, .55), (16.2, 11.6, 0)]),
    "table4": dict(cx=24, flat=.37, rings=[(1.0, 22.6, .62), (1.9, 22.6, .54)], rim=(1.7, 22.8, 2.2, 22.8), at=(1, .40), deep=.50, foot=(5, .54, (24, 11.2))),
    "table10": dict(cx=24, flat=.36, rings=[(9.0, 22.6, .62), (9.8, 22.6, .54)], rim=(9.9, 22.8, 10.4, 22.8), at=(1, .45), deep=.50, foot=(5, .54, (24, 19.5))),
    "table11": dict(cx=36, flat=.57, rings=[(12.0, 34.3, .62), (15.6, 34.3, .50)], rim=(12.6, 34.6, 15.4, 34.6), at=(1.5, .88), deep=.64, foot=(14, .50, (36, 34.6))),
    "table31": dict(cx=24, flat=.31, rings=[(8.0, 23.0, .45), (14.0, 22.6, 0)], at=(1, .5), deep=.46),
    "table15": dict(cx=12, flat=.50, rings=[(10.8, 10.4, .50), (13.0, 10.4, .40)], foot=(2, .40, (12, 21))),
    "urn13": dict(cx=12, flat=.36, rings=[(2.4, 3.6, .98), (4.6, 3.2, .88), (9.5, 5.6, .64), (14.0, 5.8, .38), (20.2, 3.8, 0)]),
    "barrel33": dict(cx=12.2, flat=.44, rings=[(4.8, 7.0, .86), (10.0, 7.8, .56), (14.0, 7.8, .34), (19.2, 7.0, 0)]),
    "cauldron33": dict(cx=12.2, flat=.55, rings=[(5.0, 5.9, .62), (9.0, 6.4, .40), (13.0, 9.8, .24), (16.5, 10.2, 0)]),
    "tub36": dict(cx=11.8, flat=.70, rings=[(8.0, 9.4, .50), (15.6, 9.4, 0)]),
    "amph36": dict(cx=11.8, flat=.42, rings=[(2.7, 3.9, .92), (4.8, 3.0, .82), (10.0, 7.2, .56), (13.5, 7.4, .34), (19.6, 4.4, 0)]),
    "coil29": dict(cx=12.2, flat=1.0, rings=[(11.6, 8.0, .16), (12.0, 8.4, 0)]),
    "coil38": dict(cx=12.6, flat=.55, rings=[(7.8, 4.6, .34), (12.6, 8.2, .16), (16.0, 8.6, 0)]),
    "barrel40": dict(cx=12, flat=.50, rings=[(5.0, 6.8, .80), (8.6, 9.4, .60), (13.0, 9.6, .34), (18.4, 7.0, 0)]),
    "pot40": dict(cx=12, flat=.60, rings=[(5.0, 4.8, .74), (7.0, 8.2, .60), (11.0, 8.4, .40), (18.5, 4.4, 0)]),
    "mast40": dict(cx=12.2, flat=.48, rings=[(6.0, 11.2, 2.9), (64.0, 11.2, 0)], at=(.5, 2.5)),
    "pod16": dict(cx=12, flat=.98, rings=[(11.6, 10.6, .62), (20.4, 10.4, 0)], at=(.5, 1.0)),
    "gem37": dict(cx=12.3, flat=.62, rings=[(22.5, 7.6, .36), (27.6, 11.4, .20), (32.0, 9.2, 0)], at=(.51, 1.18), deep=.8, sides=8),
    "pipelong": dict(cx=0, flat=.98, rings=[(0, 7.4, 1.75), (32.0, 7.2, 0), (32.6, 7.2, -.6)], at=(0, 1.62)),       # counted from the middle of its mouth
    "pipeshort": dict(cx=0, flat=.98, rings=[(0, 7.4, 1.0), (16.5, 7.2, 0), (17.0, 7.2, -.6)], at=(0, .98)),
    "basin13": dict(cx=12, flat=.62, rings=[(12.6, 15.6, .55), (17.0, 16.0, .40), (19.5, 12.5, 0)], at=(.5, .62)),
    "pole15": dict(cx=12, flat=.6, rings=[(3.0, 4.0, 2.7), (69.0, 4.0, 0)], at=(.5, 2.85)),
    "stump12": dict(cx=8.2, flat=.50, rings=[(13.4, 6.4, .36), (17.6, 6.6, 0)], at=(.36, .55), axe=True),
    "barrel15": dict(cx=11.8, flat=.46, rings=[(5.0, 7.0, .84), (9.5, 8.8, .60), (14.0, 9.2, .34), (18.6, 7.6, 0)]),
    "ball15": dict(cx=11.6, flat=.0, rings=[(0.8, 0.0, 0.92), (1.2, 3.1, 0.90), (2.7, 6.1, 0.84), (5.2, 8.8, 0.73), (8.5, 10.5, 0.60), (11.8, 11.0, 0.46), (15.1, 10.5, 0.32), (18.4, 8.8, 0.18), (20.9, 6.1, 0.08), (22.4, 3.1, 0.02), (22.8, 0.0, 0.00)]),
    "urn15": dict(cx=12, flat=.36, rings=[(2.6, 2.8, .92), (6.0, 2.4, .72), (11.0, 6.4, .46), (15.0, 8.4, .24), (18.4, 8.6, 0)]),
    "caps42": dict(cx=11.9, flat=.0, rings=[(0.8, 0.0, 1.95), (1.6, 3.4, 1.91), (4.0, 6.8, 1.79), (8.0, 9.2, 1.6), (12.0, 9.8, 1.4), (27.0, 9.8, .78), (31.0, 9.0, .58), (35.0, 6.4, .4), (37.6, 3.0, .28), (38.4, 0.0, .25)], at=(.5, 1.6)),
}


def outline(name, w, h, spill=8):
    """Which pixels of the picture the thing covers; `spill` rows above its square and below it are counted too."""
    s = SHAPES[name]
    y, x = np.mgrid[-spill : h * 24 + spill, 0 : w * 24] + 0.5
    m, R = np.zeros(y.shape, bool), s["rings"]
    for (y0, r0, _), (y1, r1, _) in zip(R, R[1:]):
        for t in np.linspace(0, 1, 40):
            r = r0 + (r1 - r0) * t
            if r > .3:
                m |= ((x - s["cx"]) / r) ** 2 + ((y - y0 - (y1 - y0) * t) / max(r * s["flat"], .5)) ** 2 < 1
    return m


def build(name, x, y, uv, up=0.0):
    """Its triangles: position, normal, picture place. x, y: its square on the map; uv: from squares on the picture to picture places."""
    s = SHAPES[name]
    out, cx, f, R = [], s["cx"], s["flat"], s["rings"]
    mx, mz = s.get("at", (.5, .5))
    k = s.get("deep", 1.0)
    N = s.get("sides", 24)
    a = np.linspace(0, 2 * np.pi, N + 1) + (np.pi / N if N < 24 else 0)
    sn, cs = np.sin(a), np.cos(a)                          # 0 faces the front
    world = lambda r, h: np.stack([x + mx + r / 24 * sn, np.full(N + 1, up + h), y + mz + r / 24 * k * cs], -1)
    pic = lambda yy, r, c: uv(x + (cx + r * sn) / 24, y + (yy + r * f * c) / 24)

    def tri(p, n, t):
        out.append(np.concatenate([p, n, t], -1).reshape(-1, 8))
    # the top, seen as drawn
    y0, r0, h0 = R[0]
    if r0:
        P, T = world(r0, h0), pic(y0, r0 * .97, cs)
        mid, tm = np.array([x + mx, up + h0, y + mz]), uv(x + cx / 24, y + y0 / 24)
        p = np.stack([np.broadcast_to(mid, (N, 3)), P[:-1], P[1:]], 1)
        t = np.stack([np.broadcast_to(tm, (N, 2)), T[:-1], T[1:]], 1)
        tri(p, np.broadcast_to([0, 1, 0], p.shape), t)
    # the side: the half that is drawn, and again behind
    for (ya, ra, ha), (yb, rb, hb) in zip(R, R[1:]):
        ua, sa, ub, sb = s["rim"] if "rim" in s and ya == y0 else (ya, ra * .95, yb, rb * .95)
        A, B, U, V = world(ra, ha), world(rb, hb), pic(ua, sa, np.abs(cs)), pic(ub, sb, np.abs(cs))
        lean = (rb - ra) / 24 / max(ha - hb, 1e-3)
        n = np.stack([sn, np.full(N + 1, lean), cs / k], -1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        tri(np.stack([A[:-1], B[:-1], B[1:], A[:-1], B[1:], A[1:]], 1), np.stack([n[:-1], n[:-1], n[1:], n[:-1], n[1:], n[1:]], 1),
            np.stack([U[:-1], V[:-1], V[1:], U[:-1], V[1:], U[1:]], 1))

    def post(px, pz, r, h, spot, lean=(0, 0)):
        t = np.broadcast_to(uv(x + spot[0] / 24, y + spot[1] / 24), (6, 2))
        for i in range(4):
            c0, c1 = np.pi / 4 + i * np.pi / 2, np.pi / 4 + (i + 1) * np.pi / 2
            q = [(px + r * np.cos(c) * 1.4142 + l * lean[0], up + e, pz + r * np.sin(c) * 1.4142 + l * lean[1]) for c, e, l in ((c0, h[1], 1), (c0, h[0], 0), (c1, h[0], 0), (c1, h[1], 1))]
            m = (c0 + c1) / 2
            tri(np.array([q[0], q[1], q[2], q[0], q[2], q[3]]), np.broadcast_to([np.cos(m), 0, np.sin(m)], (6, 3)), t)
    if "legs" in s:
        r, h, spot = s["legs"]
        for i, j in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            post(x + mx + i * r / 24 * .8, y + mz + j * r / 24 * .8, .035, (0, h), spot)
    if "foot" in s:
        r, h, spot = s["foot"]
        wide = s["rings"][0][1] / 24
        for u in ((-.45, .45) if len(s) and k < 1 else (0,)):
            post(x + mx + u * wide, y + mz, .05 + r / 24 * .18, (0, h), spot)
    if "axe" in s:                                        # stuck in the top, its handle up to the right
        X, Z, H = x + mx, y + mz, R[0][2]
        post(X, Z, .022, (H + .06, H + .50), (10.5, 7.5), (.26, 0))
        post(X - .02, Z, .06, (H - .02, H + .13), (7.0, 11.5), (.05, 0))
    return np.concatenate(out).astype(np.float32)
