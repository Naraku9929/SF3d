"""Battles fought inside a town or castle: the scenery is the same map one walks through in peace, without its roofs.
The headquarters is run by the game in the same way: a battlefield without enemies, region -1 (InitializeHeadquarters)."""
from dataclasses import replace

import numpy as np

import joined
import storeys
from scene import FOG, Scene
from sf1state import L, unpack_tiles
from town import Town
from townscene import TownScene
from townview import HANDLED


class StreetScene(TownScene):
    def __init__(self, reader, towns):
        super().__init__(reader, towns)
        self.dist, self.pitch, self.field = 13.0, 52.0, None

    def ready(self, bt):
        """Is this battle on a map built so far, and is it really the map the console has laid out?"""
        rd, at = self.rd, self.atlas
        chapter, region = rd.b("CURRENT_CHAPTER"), rd.b("CURRENT_REGION")
        if region == 0xFF:                                # the headquarters, on land or on the ship (sub_8F5C: flag 35 picks one)
            region = next((n for n in (0x80, 0x81) if at.battlefield(chapter, n)[0] == rd.b("byte_FFF807")), 0xFF)
        if not 1 <= chapter <= 8 or 7 < region < 0x80 or region == 0xFF:
            return False
        key = chapter, region, bt.width, bt.height
        if self.field is None or self.field[0] != key:
            k, x, y = at.battlefield(chapter, region)
            if k not in HANDLED or k != rd.b("byte_FFF807"):
                return False
            a, b = at.layout(k)
            part = a[y : y + bt.height, x : x + bt.width] & 0x3FF
            laid = rd.map_tiles(bt) & 0x1FFF  # without the palette bits, which mark the squares a unit can reach
            if part.shape != (bt.height, bt.width) or (at.words(k)(part, part * 0, 0) & 0x1FFF == laid).mean() < 0.95:
                return False
            tiles = unpack_tiles(bt.vram)
            if tiles[np.unique(laid & 0x7FF)].reshape(-1, 64).any(1).mean() < 0.9:
                return False  # still loading the pictures
            a = at.solid(k)[0]
            self.field = key, k, x, y, Town(k, a.shape[1], a.shape[0], a & 0xF3FF, b * 0, 0, [], None, rd.r, open=region < 0x80)   # the headquarters keeps its stairs
        return True

    def update(self, bt):
        rd, (_, k, x, y, town) = self.rd, self.field
        tiles = unpack_tiles(bt.vram)
        base, now = rd.palettes("PALETTE_1_BASE"), rd.palettes("PALETTE_1_CURRENT")
        self.fade = float(min(1, now[:16].astype(int).sum() / max(1, base[:16].astype(int).sum())))
        me = next((u for u in bt.units if u.slot == 0), None)
        room = storeys.region(k, x + me.x, y + me.y) if k == 28 and me else 0      # the cave under the mountain, which Max looks into after the fight
        key = k, x, y, room, base[:16].tobytes()
        if key != self.key:
            self.key, self.out = key, joined.group(k) is not None
            apart = k in storeys.FIELDS or k in storeys.ROOMS and all(storeys.region(k, u, v) == 0 for u in (x, x + bt.width - 1) for v in (y, y + bt.height - 1))
            self.region = room if k == 28 else 0 if self.out or apart else None        # a battle in the open: without the rooms drawn beside the map
            self.fog = (0.0, 0.0, 0.0) if storeys.dark(k, self.region) else FOG
            self.base = self._hang(k, room if self.out else None) + (x, 0, y)      # the cave hangs behind its door
            town.ram = rd.r
            self.part = self._part(town, tiles, base, k)
            self.now = [self.part]
            for q in joined.neighbours(k, rd.r) if self.out and not room else ():
                self.now.append(self._part(self.atlas.town(q), self.atlas.tiles(q), self.atlas.palette(q), k, 0))
            self.world, self.shown = self.place, {}
        self.flash(bt, rd.map_tiles(bt), self.key)
        Scene._units(self, bt, tiles, np.concatenate([base[:32], base[32:]]))
        if k == 28:                                       # who is not in the same place as Max is out of sight
            bt = replace(bt, units=[u for u in bt.units if storeys.region(k, x + u.x, y + u.y) == room])
            self.shown = {u.slot: self.shown[u.slot] for u in bt.units}
        Scene._hud(self, bt, tiles, now)
        self.bt = bt

    def stand(self, x, y):
        return self.world.stand(x + self.field[2], y + self.field[3])       # a battlefield can begin in the middle of the map

    def rest(self):
        return Scene.rest(self) + (0, 0.3, 0)

    def glides(self):
        return True

    def hero(self):
        return self.shown.get(self.follow, Scene.rest(self))

    def snap(self):
        self.focus = np.array(self.rest(), float)
