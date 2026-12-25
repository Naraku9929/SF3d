"""A small water simulation: the wave equation on a grid, with banks that reflect."""
import numpy as np


class Ripples:
    def __init__(self, mask, cell):
        """mask: True where there is water; cell: grid cells per map square."""
        self.m, self.cell = mask.astype(np.float32), cell
        self.h = np.zeros_like(self.m)
        self.v = np.zeros_like(self.m)
        self.ys, self.xs = np.nonzero(mask)
        self.rng, self.due, self.gust = np.random.RandomState(3), 0.0, 0.0
        # share of each neighbour that is water: a wall neighbour counts as "same height", which reflects waves
        self.n = sum(np.roll(self.m, s, a) for s, a in ((1, 0), (-1, 0), (1, 1), (-1, 1))) * self.m

    def splash(self, x, z, power=1.0, radius=1.6):
        """Push the surface at a map position given in squares."""
        cx, cz = x * self.cell, z * self.cell
        r = int(radius * 3)
        x0, x1, y0, y1 = int(max(cx - r, 0)), int(min(cx + r + 1, self.m.shape[1])), int(max(cz - r, 0)), int(min(cz + r + 1, self.m.shape[0]))
        if x0 >= x1 or y0 >= y1:
            return
        Y, X = np.mgrid[y0:y1, x0:x1]
        self.v[y0:y1, x0:x1] -= power * np.exp(-((X - cx) ** 2 + (Y - cz) ** 2) / radius**2) * self.m[y0:y1, x0:x1]

    def step(self, dt):
        self.due = min(self.due + dt * 60, 4)
        while self.due >= 1:
            self.due -= 1
            self.gust += len(self.xs) / 9000.0
            while self.gust >= 1 and len(self.xs):  # wind
                self.gust -= 1
                i = self.rng.randint(len(self.xs))
                self.splash(self.xs[i] / self.cell, self.ys[i] / self.cell, self.rng.uniform(-0.35, 0.35), 2.2)
            h, m = self.h, self.m
            near = np.zeros_like(h)
            near[1:] += h[:-1]; near[:-1] += h[1:]; near[:, 1:] += h[:, :-1]; near[:, :-1] += h[:, 1:]
            self.v += 0.16 * (near - self.n * h)
            self.v *= 0.988
            self.h = (h + self.v) * m
            self.h *= 0.9992

    def image(self):
        return np.clip(self.h * 60 + 128, 0, 255).astype(np.uint8)[..., None]
