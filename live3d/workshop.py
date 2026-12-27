"""Builds scenery in separate processes, so that the game never has to wait for it.

Working out a town's walls and roofs takes a third of a second, and it changes with every door that opens and every roof
that lifts. A helper process does that work, ahead of time where it can, and sends back only what has changed.
Run by itself this file is such a helper: it takes jobs on its standard input and answers on its standard output.
"""
import os
import pickle
import struct
import subprocess
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import story

HERE = Path(__file__).resolve().parent
LOOK = ("solid", "trees", "cuts", "box", "rock", "kind", "raised", "Z0", "Z1", "arch", "tall", "clearing", "porch", "slope", "cover", "cover0", "high", "flights", "hung", "stub", "lone", "walk", "own", "fires", "tented", "engine")  # what a door changes


def send(f, thing):
    data = pickle.dumps(thing, 5)
    f.write(struct.pack("<Q", len(data)) + data)
    f.flush()


def receive(f):
    head = f.read(8)
    return pickle.loads(f.read(struct.unpack("<Q", head)[0])) if len(head) == 8 else None


class Helper:
    """The game's side of one helper process. It is given one job at a time."""

    def __init__(self, rom):
        flags = 0x08000000 | 0x4000 if os.name == "nt" else 0  # no window; it steps aside when the PC is busy
        self.p = subprocess.Popen([sys.executable, "-u", str(HERE / "workshop.py"), str(rom)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=flags, cwd=str(HERE))
        self.busy, self.results, self.dead, self.job = False, [], False, None
        self.next, self.go = None, threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._write, daemon=True).start()

    def _read(self):
        while True:
            try:
                got = receive(self.p.stdout)
            except Exception as e:
                print("helper:", e)
                got = None
            if got is None:
                self.dead = True
                return
            self.results.append(got)

    def _write(self):
        while True:
            with self.go:
                while self.next is None:
                    self.go.wait()
                job, self.next = self.next, None
            try:
                send(self.p.stdin, job)
            except OSError:
                self.dead = True
                return

    def give(self, *job):
        self.busy, self.job = True, job
        with self.go:
            self.next = job
            self.go.notify()

    def take(self):
        if not self.results:
            return None
        self.busy = False
        return self.results.pop(0)


# -- in the helper process ------------------------------------------------------------------
class Builder:
    def __init__(self, rom):
        from atlas import Atlas
        self.atlas, self.places, self.drawn, self.land = Atlas(rom), {}, OrderedDict(), None

    def _town(self, k, state, open_=False):
        from town import Town
        a, b, roof = state
        return Town(k, a.shape[1], a.shape[0], a, b, roof, [], None, None, open=open_)

    def _draw(self, name, key, state, tiles, pal):
        """The picture of one state of a map, as colour numbers; the last few are kept."""
        p = self.places[name]
        if (name, key) not in self.drawn:
            t = self._town(p.number, state)
            p.set_state(t)
            self.drawn[name, key] = p.drawing(t, tiles, pal), {k: getattr(p, k) for k in LOOK + (("hills",) if p.number == 32 else ())}      # whose lake may run dry
            while len(self.drawn) > 14:
                self.drawn.popitem(last=False)
        self.drawn.move_to_end((name, key))
        return self.drawn[name, key]

    def place(self, name, key, state, tiles, pal, current):
        """A whole map, ready to draw."""
        import copy
        from townview import Place
        k = name[0]
        if name not in self.places or self.places[name].state != story.state(k, state[0]):     # new, or not the place it was
            for q in [q for q in self.drawn if q[0] == name]:
                del self.drawn[q]
            self.places[name] = Place(self._town(k, state), self.atlas.words(k), tiles, current, self.atlas.ground(k), name[1] or 0)
        img, look = self._draw(name, key, state, tiles, pal)
        p = copy.copy(self.places[name])
        p.__dict__.update(look)
        tree = p.tree_picture(pal)
        cut = p.cut_picture(pal) if p.cuts else None
        for a in ("words", "wet", "art_now", "art"):
            p.__dict__.pop(a, None)
        return p, pal[img], tree, cut

    def change(self, name, old, new, tiles, pal):
        """What differs between two states of a map: (its new shape, the changed pieces of the picture both ways)."""
        (img0, _), (img1, look) = self._draw(name, *old, tiles, pal), self._draw(name, *new, tiles, pal)
        SQ = 24
        d = (img0 != img1).reshape(img0.shape[0] // SQ, SQ, -1, SQ).any((1, 3))
        w, to, back = self.places[name].w, [], []
        for x0, x1 in ((0, w), (w, 2 * w), (2 * w, d.shape[1])):
            ys, xs = d[:, x0:x1].any(1).nonzero()[0], d[:, x0:x1].any(0).nonzero()[0]
            if len(ys):
                x, y, u, v = (x0 + xs[0]) * SQ, ys[0] * SQ, (x0 + xs[-1] + 1) * SQ, (ys[-1] + 1) * SQ
                to.append((int(x), int(y), pal[img1[y:v, x:u]]))
                back.append((int(x), int(y), pal[img0[y:v, x:u]]))
        return look, to, back

    def outlands(self, name, number):
        """The land round a small map."""
        import vista
        from outlands import HOME, build
        if number in HOME:
            return build(self.atlas, number)
        if self.land is None:
            from overland import Overland
            self.land = Overland(self.atlas)
        return vista.build(self.atlas, number, self.land)

    def tile(self, i, j, news):
        """One tile of the overworld. news: maps the game has loaded since the last job."""
        from landview import Tract
        from overland import Overland
        if self.land is None:
            self.land = Overland(self.atlas)
        for n in news:
            self.land.live(*n)
        return Tract(self.land, i, j)


def main(rom):
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                         # anything printed goes to the errors, not into the answers
    b = Builder(Path(rom).read_bytes())
    while True:
        job = receive(sys.stdin.buffer)
        if job is None:
            return
        try:
            made = getattr(b, job[0])(*job[2:])
        except Exception:
            import traceback
            traceback.print_exc()
            made = None
        try:
            send(out, (job[:2], made))
        except OSError:                                   # the game has been closed
            os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1])
