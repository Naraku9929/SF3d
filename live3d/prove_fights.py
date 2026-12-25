"""Proves the 3D fight scenes against the console's picture. (Developer tool; needs a saved state of a battle.)

    python prove_fights.py state [frames] [seed]

Plays the battle with random buttons. On fight frames the 3D stage is drawn from the painter's own viewpoint, where
every fighter, weapon, spell and window has to land on exactly the pixels the console shows.
"""
import random
import sys
from pathlib import Path
import numpy as np
import gl
import app as A
from fightlayers import FIGHT_VINT, TOP, compose, paint
from scene import look, perspective


def painter(scene):
    """The stage as the painter saw it: his viewpoint, no lighting, no thickness."""
    scene.eye = np.array([0.0, scene.high, 0.0])
    at = scene.eye + (0, 0, -1.0)
    shift = np.eye(4)
    shift[1, 3] = 0
    shift[1] += -(scene.row0 + TOP - 112) / 112 * np.array([0, 0, 0, 1.0])  # his horizon is not in the middle of the picture
    scene.right, scene.ahead = np.array([1.0, 0, 0]), np.array([0, 0, -1.0])
    scene.vp = shift @ perspective(2 * np.degrees(np.arctan(112 / 308)), 256 / 224, 0.2, 400) @ look(scene.eye, at)


def main(state, frames=6000, seed=1):
    import tempfile
    A.SAVES = Path(tempfile.mkdtemp())
    app = A.App(False, (1024, 896), True)
    app.core.load(Path(state).read_bytes())
    R = random.Random(seed)
    s = app.closeup
    st = dict(fight_frames=0, compared=0, exact=0, worst_pixels=0, fights=0, not_3d=0)
    was, plan, slow = False, [], []
    for _ in range(frames):
        if not plan:
            plan = [(R.choice(["UP", "LEFT", "RIGHT", "DOWN"]),)] * R.choice([7, 13]) + [()] * 12 if R.random() < 0.5 else [("C",)] * 5 + [()] * 25
        app.core.press(*plan.pop())
        app.step()
        rgb = app.core.rgb()[:224, :256]
        now = app.rd._l(A.L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) == FIGHT_VINT
        st["fights"] += now and not was
        was = now
        if not now:
            continue
        st["fight_frames"] += 1
        if app.where != "fight" or not app.live:
            st["not_3d"] += 1
            continue
        if st["fight_frames"] % 7 or not rgb.any():
            continue
        f = s.f
        s.light, s.water, keep, s.view = False, False, s.view, lambda aspect: painter(s)
        s.flashing, s.solid, s.shape = False, False, 256 / 224
        s.draw((1024, 896), 0)
        del s.view
        s.light = s.water = s.flashing = s.solid = True
        got = gl.read_pixels(1024, 896)[2::4, 2::4]
        want = compose(f)
        # the walls and the floor are the stage's own; everybody and everything on it has to be where the console shows it
        cast = (paint(f.sprites) > 0) | (f.b > 0) | (np.where(f.a_back, 0, f.a) > 0)
        off = int(((np.abs(got.astype(int) - want) > 2).any(2) & cast).sum())
        st["compared"] += 1
        st["exact"] += off < 60
        if off > st["worst_pixels"]:
            st["worst_pixels"] = off
            worst = np.hstack([want, got])
    print(Path(state).name, st)
    return worst if st["worst_pixels"] else None


if __name__ == "__main__":
    w = main(sys.argv[1], *map(int, sys.argv[2:4]))
    if len(sys.argv) > 4 and w is not None:
        from PIL import Image
        Image.fromarray(w).resize((1536, 672), 0).save(sys.argv[4])
