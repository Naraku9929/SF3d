"""Fights the first battle with a simple bot through the real app code, saving pictures along the way.

The bot only presses buttons. Arguments: frames, seed.
"""
import sys
from collections import deque
from PIL import Image
from app import *

FRAMES, SEED = int(sys.argv[1]), int(sys.argv[2])
a = App(True, (1280, 720), hidden=True)
s, core, rd = a.scene, a.core, a.rd
rng = np.random.RandomState(SEED)
out = HERE / "evidence"
count = dict(scenes=0, wrong=0, checked=0, facing_wrong=0, attacks=0, back_in_3d=0)
f, prev, alive = 0, 0, set()
last, since = {}, {}


def tick(keys=(), n=1):
    global f, prev
    core.press(*keys)
    for _ in range(n):
        a.step()
        f += 1
        v = rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"])
        if v == 0x125F36 and prev != v:
            count["scenes"] += 1
        if prev == 0x125F36 and v != prev:
            count["left"] = f
        prev = v
        if a.live and not a.gap:
            if count.pop("left", None):
                count["back_in_3d"] += 1
            alive.clear(); alive.update(u.slot for u in a.battle.units)
            for u in a.battle.units:
                if last.get(u.slot) != (u.x, u.y):
                    last[u.slot], since[u.slot] = (u.x, u.y), f
                if f - since[u.slot] > 12:
                    count["checked"] += 1
                    count["wrong"] += np.abs(s.shown[u.slot][[0, 2]] - (u.x + .5, u.y + .5)).max() > 1e-6
        if f % 30 == 0:
            a.draw(1 / 2)


def shot(name):
    for _ in range(40):
        s.camera(1 / 15, 1280 / 720)
    a.draw(1 / 60)
    three = Image.fromarray(a.gl.read_pixels(1280, 720)).resize((960, 540), 1)
    flat = Image.fromarray(core.rgb())
    flat = flat.resize((720, 540), 0)
    im = Image.new("RGB", (1680, 540)); im.paste(flat, (0, 0)); im.paste(three, (720, 0))
    im.save(out / name)


def walk_to(me, goals):
    """First step of a shortest way over walkable ground (terrain types 2-5) that no one blocks."""
    t, taken = a.battle.terrain, {(u.x, u.y) for u in a.battle.units if u.enemy}
    q, came = deque([(me.x, me.y)]), {(me.x, me.y): None}
    while q:
        c = q.popleft()
        if c in goals:
            while came[c] and came[c] != (me.x, me.y):
                c = came[c]
            return c
        for name, (dx, dy) in dict(DOWN=(0, 1), LEFT=(-1, 0), UP=(0, -1), RIGHT=(1, 0)).items():
            e = (c[0] + dx, c[1] + dy)
            if 0 <= e[0] < 16 and 0 <= e[1] < 22 and e not in came and e not in taken and t[e[1], e[0]] in (2, 3, 4, 5):
                came[e] = c
                q.append(e)


turnsteps, n_shot, menus = 0, 0, 0
tick((), 5 + SEED * 37)  # a different start frame gives a different battle
s.cycle()
while f < FRAMES:
    me = next((u for u in a.battle.units if u.moving), None) if a.live else None
    if me is None:
        turnsteps = 0
        tick(("C",), 4); tick((), 12)
        continue
    if s.follow != me.slot and s.follow is not None:
        s.drop_behind(me.slot)
    foes = [(u.x, u.y) for u in a.battle.units if u.enemy]
    near = any(abs(x - me.x) + abs(y - me.y) == 1 for x, y in foes)
    turnsteps += 1
    goals = {(x + dx, y + dy) for x, y in foes for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0))} if foes else set()
    c = None if near or turnsteps > 9 else walk_to(me, goals)
    if c and c != (me.x, me.y):
        d = {(0, 1): "DOWN", (-1, 0): "LEFT", (0, -1): "UP", (1, 0): "RIGHT"}[(c[0] - me.x, c[1] - me.y)]
        tick((d,), 8); tick((), 10)
        continue
    if near and n_shot < 4:
        shot(f"fight{SEED}_{n_shot}.png"); n_shot += 1
    # open the battle menu, then attack (up) if someone is next to us, otherwise stay (down)
    tick(("C",), 5); tick((), 40)
    if menus < 1:
        shot(f"menu{SEED}.png"); menus += 1
    tick(("UP",) if near else ("DOWN",), 6); tick((), 14)
    tick(("C",), 5); tick((), 40)
    if near:
        count["attacks"] += 1
        tick(("C",), 5); tick((), 60)
    turnsteps = 0
print(f"seed {SEED}: frames {f}, attacks chosen {count['attacks']}, battle scenes {count['scenes']}, returned to 3D after a scene {count['back_in_3d']}")
print("settled characters checked", count["checked"], "not on their memory square", count["wrong"], "| facings corrected from art", s.fixed)
print("turn", a.battle.turn, "| still standing:", ", ".join(f"{u.name} {u.hp}/{u.max_hp}" for u in a.battle.units))
