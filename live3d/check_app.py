"""Plays the first battle with random buttons through the real app code and checks the 3D view against memory."""
import hashlib, sys, time
import numpy as np
from app import *

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
a = App(True, (1280, 720), hidden=True)
s, core = a.scene, a.core
start = core.save()


def buttons(rng):
    r = rng.rand()
    return [] if r < .3 else [["UP", "DOWN", "LEFT", "RIGHT"][rng.randint(4)]] if r < .75 else ["C"] if r < .93 else ["B"]


def play(n, seed, each=None, only_core=False):
    rng = np.random.RandomState(seed)
    for f in range(n):
        if f % 12 == 0:
            core.press(*buttons(rng))
        core.run(1) if only_core else a.step()
        if each:
            each(f)


# 1. watching must not change the game
digests = []
for only in (True, False):
    core.load(start)
    play(3000, 5, only_core=only)
    digests.append(hashlib.md5(core.ram().tobytes()).hexdigest())
print("same inputs with and without the 3D view give identical game memory:", digests[0] == digests[1])

# 2. what the 3D view shows is what memory says
core.load(start)
s.shown, s.fixed = {}, 0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 7
n = dict(scenes=0, inscene=False, quits=0, restart=False, walkface=0, still=0, off=0, turned=0, gaps=[], gap=0, gap_lit=0, draw=[], step=[], lag=0.0)
last, since = {}, {}


def each(f):
    v = a.rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"])
    n["scenes"] += v == 0x125F36 and not n["inscene"]
    n["inscene"] = v == 0x125F36
    if v == 0x164010:  # the random player chose to stop the game: start the battle again
        n["quits"] += 1
        core.load(start); s.shown = {}; last.clear(); n["gap"] = n["gap_lit"] = 0
        return
    if a.live and not a.gap:
        if n["gap"]:
            n["gaps"].append((n["gap"], n["gap_lit"]))
            n["gap"] = n["gap_lit"] = 0
        for u in a.battle.units:
            if last.get(u.slot) != (u.x, u.y):
                last[u.slot], since[u.slot] = (u.x, u.y), f
            d = np.abs(s.shown[u.slot][[0, 2]] - (u.x + .5, u.y + .5)).max()
            n["lag"] = max(n["lag"], d)
            if f - since[u.slot] > 12:
                n["still"] += 1
                n["off"] += d > 1e-6
    else:
        n["gap"] += 1
        n["held"] = n.get("held", 0) + a.live
        n["gap_lit"] += core.rgb().max() > 60
    if f % 40 == 0:
        if f % 400 == 0:
            s.cycle() if f % 800 else setattr(s, "follow", None)
        t = time.perf_counter(); a.draw(1 / 60); a.gl.Finish(); n["draw"].append(time.perf_counter() - t)
        t = time.perf_counter(); a.step(); n["step"].append(time.perf_counter() - t)


play(FRAMES, SEED, each)
print('battle scenes seen:', n['scenes'], ' game quits:', n['quits'], ' turn reached:', a.battle.turn, ' units left:', len(a.battle.units))
print("settled characters checked:", n["still"], " not on their memory square in 3D:", n["off"], " furthest behind while walking: %.2f squares" % n["lag"])
print("facings that disagreed with the art in video memory:", s.fixed)
print("times the battlefield left the screen (frames, frames with a visible picture):", n["gaps"][:40])
print("ms per frame: draw %.1f (worst %.1f), game+read %.1f (worst %.1f)" % tuple(1000 * v for v in (np.mean(n["draw"]), max(n["draw"]), np.mean(n["step"]), max(n["step"]))))
