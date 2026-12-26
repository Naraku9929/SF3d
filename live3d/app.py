"""Shining Force, live 3D view from the opening town to the first battle.

    python app.py            play the game from the start (keeps the game's own save files)
    python app.py --battle   go straight to the first battle

The Mega Drive core runs the game. The 3D view only reads its memory and never writes to it.
"""
import json
import ctypes as C
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pygame

import check_setup  # stops here with a clear message if the ROM, the disassembly or the core is missing
import joined
from fightlayers import FIGHT_VINT
from overland import AT
from md_core import Core
from prove_positions import start_battle
import skip
from sf1state import FACING_WORD, L, Reader
from town import TownReader
from townview import HANDLED

HERE = Path(__file__).resolve().parent
ROM = HERE.parent / "SHININGF_U.68K"
SAVES = HERE / "saves"
K = pygame
# Where the game comes back to from its cutscenes: the return addresses of every call to them in the ROM.
CUTSCENES = {0x81C4,     # BattleLoop -> the scene before a battle (code/common/scripting/beforebattlecutscenes.asm)
             0x82F6,     # BattleLoop -> ExecuteAfterBattleScript (afterbattlecutscenes.asm)
             0x124806,   # the battle scene engine -> sub_12A4C4, an enemy leader's last words (endofbattlecutscenes.asm)
             0x11282, 0x15CE0, 0x17AE0, 0x17B0E, 0x17B88}   # walking about -> sub_17CCA, all the scripts of a town: by a step, a talk or a search
BUTTONS = {K.K_UP: "UP", K.K_DOWN: "DOWN", K.K_LEFT: "LEFT", K.K_RIGHT: "RIGHT", K.K_z: "A", K.K_x: "B", K.K_c: "C", K.K_RETURN: "START"}
HELP = """TAB   original picture / 3D
Arrows  move     Z X C  = A B C     Enter  = Start
F     drop behind the next character   (Shift+F  previous)
Click a character to drop behind them
O     back to the overview
Drag or Q E turn     Wheel zoom
V     water on / off     L  lighting on / off
H     behind things: faded / bubble / mixed
K     win this battle at once (press twice)
F5 save state     F9 load state
F11 full screen     F1 hide this"""


class Sound:
    """Queues the core's samples straight to SDL."""

    def __init__(self, rate):
        self.dev = 0
        try:
            self.sdl = sdl = C.CDLL(os.path.join(os.path.dirname(pygame.__file__), "SDL2.dll"))

            class Spec(C.Structure):
                _fields_ = [("freq", C.c_int), ("format", C.c_uint16), ("channels", C.c_uint8), ("silence", C.c_uint8),
                            ("samples", C.c_uint16), ("pad", C.c_uint16), ("size", C.c_uint32), ("cb", C.c_void_p), ("ud", C.c_void_p)]
            sdl.SDL_OpenAudioDevice.argtypes = [C.c_char_p, C.c_int, C.POINTER(Spec), C.POINTER(Spec), C.c_int]
            sdl.SDL_QueueAudio.argtypes = [C.c_uint32, C.c_char_p, C.c_uint32]
            sdl.SDL_GetQueuedAudioSize.restype = C.c_uint32
            sdl.SDL_InitSubSystem(0x10)
            want, got = Spec(int(rate), 0x8010, 2, 0, 512), Spec()
            self.dev = sdl.SDL_OpenAudioDevice(None, 0, C.byref(want), C.byref(got), 0)
            self.per_sec = int(rate) * 4
            if self.dev:
                sdl.SDL_PauseAudioDevice(self.dev, 0)
        except OSError as e:
            print("no sound:", e)

    def queued(self):
        return self.sdl.SDL_GetQueuedAudioSize(self.dev) / self.per_sec if self.dev else 0.06

    def push(self, core):
        data = np.frombuffer(bytes(core.audio), "<i2").reshape(-1, 2)
        core.audio.clear()
        if self.dev and len(data) > 1 and self.queued() < 0.12:
            # the picture keeps time with the screen; the sound is stretched by less than half a percent to stay with it
            n = round(len(data) * (1 + max(-0.005, min(0.005, (0.06 - self.queued()) * 0.2))))
            if n != len(data):
                at, old = np.linspace(0, len(data) - 1, n), np.arange(len(data))
                data = np.stack([np.interp(at, old, data[:, k]) for k in (0, 1)], 1).astype("<i2")
            data = data.tobytes()
            self.sdl.SDL_QueueAudio(self.dev, data, len(data))


class Pace:
    """How many console frames to run for each picture. On a 60 Hz screen that is one each, always: clocks that
    disagree by a hair must not make it none and then two, which shows as a stutter."""

    def __init__(self, refresh, fps):
        self.refresh, self.due, self.lag = refresh, 0.0, 0.0
        self.fps = refresh if abs(refresh - fps) < 1.5 else fps

    def frames(self, dt):
        """dt: seconds since the last picture. Returns the console frames to run and the time the picture stands for."""
        k = round(dt * self.refresh)
        even = k / self.refresh if k and abs(dt * self.refresh - k) < 0.45 else dt
        self.lag += dt - even
        if abs(self.lag) > 1.5 / self.refresh:            # really out of step: make up for it once
            even, self.lag = max(0.0, even + self.lag), 0.0
        self.due += even * self.fps
        n = min(int(self.due + 1e-3), 6)
        self.due = min(self.due - n, 1.0)
        return n, even


class App:
    def __init__(self, battle, size=(1280, 800), hidden=False, helpers=False):
        SAVES.mkdir(exist_ok=True)
        self.battle_mode = battle
        self.core = Core(ROM, SAVES)
        self.rd = Reader(self.core, ROM)
        self.srm = SAVES / "game.srm"
        self.state = SAVES / ("battle.state" if battle else "game.state")
        if battle:
            start_battle(self.core)
        elif self.srm.exists():
            self.core.sram(self.srm.read_bytes())
        self.kept = self.core.sram()
        pygame.display.init()
        pygame.font.init()
        A = pygame.display.gl_set_attribute
        for k, v in ((K.GL_CONTEXT_MAJOR_VERSION, 3), (K.GL_CONTEXT_MINOR_VERSION, 3), (K.GL_CONTEXT_PROFILE_MASK, K.GL_CONTEXT_PROFILE_CORE),
                     (K.GL_DEPTH_SIZE, 24), (K.GL_MULTISAMPLEBUFFERS, 1), (K.GL_MULTISAMPLESAMPLES, 4)):
            A(k, v)
        pygame.display.set_mode(size, K.OPENGL | K.DOUBLEBUF | (K.HIDDEN if hidden else K.RESIZABLE), vsync=0 if hidden else 1)
        import gl
        from scene import HIDING, Scene
        from fightscene import FightScene
        from landview import LandScene
        from streetscene import StreetScene
        from townscene import TownScene
        self.towns = TownReader(self.rd)
        self.gl, self.fight = gl, Scene(self.rd)
        self.walk = TownScene(self.rd, self.towns)
        self.land = LandScene(self.rd, self.towns)
        self.street = StreetScene(self.rd, self.towns)
        self.closeup = FightScene(self.rd)
        if helpers:
            from workshop import Helper
            self.walk.crew, self.land.crew = [Helper(ROM), Helper(ROM)], [Helper(ROM)]
        self.scene, self.where = self.fight, None
        self.choice = HERE / "settings.json"
        try:
            Scene.hiding = json.loads(self.choice.read_text())["hiding"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        Scene.hiding = Scene.hiding if Scene.hiding in HIDING else HIDING[0]
        self.t_text = gl.Texture()
        self.font = pygame.font.SysFont("consolas", 17)
        self.view3d, self.help, self.note, self.note_until = True, battle and not hidden, "", 0
        self.battle, self.live, self.gap, self.label = None, False, 0, None
        self.crossing = False
        self.skipping, self.asked = None, 0
        self.core.audio.clear()

    # -- the game --------------------------------------------------------------
    def first_battle(self, bt):
        b = self.rd.b
        return bt is not None and (bt.width, bt.height) == (16, 22) and b("CURRENT_CHAPTER") == 1 and b("CURRENT_REGION") == 1 and b("CURRENT_MAP_VERSION") == 0

    def overworld(self, bt):
        b = self.rd.b
        return bt is not None and b("byte_FFF807") in AT

    def opening_town(self):
        """The town or castle on screen, if it is one of those built so far and really is what the console shows."""
        b = self.rd.b
        here = b("byte_FFF807")
        if here not in HANDLED:  # the map itself is compared with the console below
            return None
        if self.rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) not in (0, 0x8034):  # walking, or someone speaking
            return None
        t = self.towns.read()
        return t if t is not None and self.towns.match > 0.93 else None

    def settled(self, town):
        """While the screen is dark the game may still be unpacking the map: wait until it stays the same."""
        now, was = (town.number, town.a.tobytes(), town.b.tobytes()), getattr(self, "unpacked", None)
        self.unpacked = now
        return now == was or bool(self.core.rgb().any())

    def still_there(self):
        """Max's square in memory is still where the view has him (not already moved to another place)."""
        at = self.walk.square(0)
        return at is not None and np.abs(at - self.max_at()).max() <= 1.01

    def max_at(self):
        p = L["MAP_SPRITE_POSITION"] & 0xFFFF
        return self.rd.r[p : p + 2].astype(int)

    def dimming(self):
        """The game is fading out, or the screen is dark while it loads: fade the 3D view with it, never show 2D."""
        rd = self.rd
        base, now = (rd.palettes(k)[:16].astype(int).sum() for k in ("PALETTE_1_BASE", "PALETTE_1_CURRENT"))
        dark = not self.core.rgb().any()
        if dark or now < 0.99 * base:
            self.scene.fade = 0.0 if dark else min(self.scene.fade, now / max(1, base))
            return self.gap < 400
        return self.gap < 10  # a fade starts a few frames after the game has moved Max

    def enter(self, scene, where):
        if self.scene is not scene:
            self.scene.still = None
            scene.light, scene.water = self.scene.light, self.scene.water
            self.scene, self.label = scene, None
        self.where = where

    def fighting(self):
        """A fight close-up is on the screen: from the moment the game starts its routine for it until the screen is dark again."""
        rd, on = self.rd, self.where == "fight" and self.live
        now = rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) == FIGHT_VINT
        if not (now or on and rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) == 0) or not self.closeup.update(rd.r):
            return False
        if not on:
            self.closeup.begin(rd.r)
        self.live, self.gap, self.crossing = True, 0, False
        self.enter(self.closeup, "fight")
        return True

    def step(self):
        """One console frame. Memory is read after the frame, so it matches the picture just drawn."""
        self.look()
        if self.live and self.where in ("battle", "land", "street", "town"):
            self.scene.stage(self.scripted())

    def scripted(self):
        """Is the game playing one of its cutscenes? True while a call to them is on the program's stack."""
        s = self.core.stack()
        return any(int.from_bytes(s[i : i + 4], "big") in CUTSCENES for i in range(0, len(s) - 3, 2))

    def skip_on(self):
        """One frame of skipping a battle: the app presses the buttons until the game has declared it won."""
        now = self.skipping.buttons(self.core, self.rd)
        if now is None:
            self.asked, self.skipping = 0, None
            self.core.press()
            self.say("Battle won. Walk on when the talking is over" if self.rd.b("byte_FFB4D7") else "The battle is over")
        elif not self.scripted():                         # people talking are left to the player
            self.core.press(*now)

    def look(self):
        if self.skipping:
            self.skip_on()
        self.core.run(1)
        self.walk.tend()
        self.land.tend()
        bt = self.rd.read()
        if self.fighting():
            return
        town = None if bt is not None else self.opening_town()
        if self.first_battle(bt) and self.fight.ready(bt):
            self.live, self.battle, self.gap = True, bt, 0
            self.enter(self.fight, "battle")
            self.scene.update(bt)
        elif self.overworld(bt) and self.land.ready(bt):
            self.live, self.battle, self.gap = True, bt, 0
            fresh = self.where != "land"
            self.enter(self.land, "land")
            self.scene.update(bt)
            if fresh:
                self.land.snap()
        elif bt is not None and self.street.ready(bt):
            self.live, self.battle, self.gap = True, bt, 0
            fresh = self.where != "street"
            self.enter(self.street, "street")
            self.scene.update(bt)
            if fresh:
                self.street.snap()
        elif town is not None and self.settled(town):
            before = self.walk.shown.get(0) if self.where == "town" else None
            if self.walk.update(town) is False:           # its scenery is still being built: stay dark that long
                if self.crossing:
                    self.walk.glide()
                elif self.live:
                    self.scene.fade = 0.0
                return
            self.live, self.gap, self.crossing = True, 0, False
            self.enter(self.walk, "town")
            now = self.walk.shown.get(0)
            if before is None or now is None or np.abs(before - now).max() > 3:
                self.walk.snap()
        elif self.live and self.where == "town":
            # a door, a roof or a stair redraws the map over a few frames: hold the view that long
            self.gap += 1
            if not self.crossing and self.walk.out and self.rd.b("byte_FFF807") == self.walk.last and 0 in self.walk.shown:
                way = joined.crossing(self.walk.last, np.round(self.walk.square(0)), self.max_at())
                if way is not None:
                    self.crossing = True
                    self.walk.cross(way)
            if self.crossing:  # over to the map next door, which is already in view: stay as we are while the game loads it
                self.walk.glide()
                self.live = self.crossing = self.gap < 300
            else:
                self.live = self.gap < 12 and self.rd.b("byte_FFF807") == self.walk.last and self.still_there() or self.dimming()
        elif self.live and self.where == "fight":
            self.gap += 1
            self.scene.fade = 0.0
            self.live = self.gap < 400 and not self.core.rgb().any()
        elif self.live:
            # between turns the game drops its battlefield handler for about 24 frames with the map still up;
            # keep the 3D view for as long as the map in memory is untouched
            self.gap += 1
            rd, w = self.rd, L["MAP_SPRITE_POSITION"] & 0xFFFF
            n = self.battle.width * self.battle.height * 18
            same = (rd.r[w : w + n] == self.battle.ram[w : w + n]).all()
            self.live = bool(rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) == 0 and same and self.gap < 40) or self.dimming()

    def hurry(self):
        """Runs the load between two joined maps (about two seconds of black screen), or the turns before a battle
        can be skipped, as fast as the PC can."""
        until = time.perf_counter() + 0.012
        while (self.crossing or self.skipping and not self.scripted()) and time.perf_counter() < until:
            self.step()
            self.core.audio.clear()

    def keep_sram(self):
        if self.battle_mode:
            return  # the battle test marks a save slot of its own; keep that out of the real saves
        now = self.core.sram()
        if now != self.kept:
            tmp = self.srm.with_suffix(".tmp")
            tmp.write_bytes(now)
            tmp.replace(self.srm)
            self.kept = now

    # -- the window ------------------------------------------------------------
    def draw(self, dt):
        size = pygame.display.get_window_size()
        if self.view3d and self.live:
            self.scene.draw(size, dt)
        else:
            self.scene.original(self.core.rgb(), size)
        self.text(size)

    def text(self, size):
        lines = HELP.split("\n") if self.help else []
        if time.time() < self.note_until:
            lines = [self.note] + lines
        s = self.scene
        compass = self.view3d and self.live and not s.fixed_camera
        if not lines and not compass:
            return
        yaw = round(getattr(s, "cam_yaw", 0) / 3) * 3 % 360
        key = (tuple(lines), compass, yaw, size)
        if key != self.label:
            self.label = key
            img = pygame.Surface(size, pygame.SRCALPHA)
            if lines:
                rows = [self.font.render(t, True, (240, 240, 235)) for t in lines]
                h, w = self.font.get_linesize(), max(r.get_width() for r in rows)
                pygame.draw.rect(img, (12, 14, 30, 215), (12, size[1] - h * len(rows) - 28, w + 24, h * len(rows) + 16), border_radius=6)
                for i, r in enumerate(rows):
                    img.blit(r, (24, size[1] - h * (len(rows) - i) - 20))
            if compass:  # which way the Up arrow moves things from this camera
                c = pygame.Vector2(size[0] - 46, size[1] - 46)
                pygame.draw.circle(img, (12, 14, 30, 200), c, 34)
                up = pygame.Vector2(0, -1).rotate(-yaw)
                side = up.rotate(90)
                pygame.draw.polygon(img, (255, 214, 90, 255), [c + up * 27, c - up * 8 + side * 10, c - up * 8 - side * 10])
                t = self.font.render("Up", True, (240, 240, 235))
                img.blit(t, t.get_rect(center=c - up * 19))
            self.t_text.set(np.frombuffer(pygame.image.tobytes(img, "RGBA"), np.uint8).reshape(size[1], size[0], 4))
        gl = self.gl
        gl.Disable(0x0B71)
        gl.Enable(0x0BE2)
        gl.BlendFunc(0x302, 0x303)
        s.overlay(self.t_text, size, size[0] / size[1])
        gl.Disable(0x0BE2)

    def say(self, text):
        self.note, self.note_until = text, time.time() + 2.5

    def say_follow(self):
        u = next((u for u in self.scene.bt.units if u.slot == self.scene.follow), None)
        if u:
            self.say(f"Behind {u.name}, facing {FACING_WORD[u.facing]}")

    def key(self, e):
        s, k = self.scene, e.key
        if k == K.K_TAB:
            self.view3d = not self.view3d
            if self.view3d and not self.live:
                self.say("No 3D for this screen yet")
            else:
                self.say("3D view" if self.view3d else "Original picture")
        elif k in (K.K_f, K.K_o) and self.live and s.fixed_camera:
            self.say("The camera is fixed during a fight")
        elif k == K.K_f and self.live:
            s.cycle(-1 if e.mod & K.KMOD_SHIFT else 1)
            self.say_follow()
        elif k == K.K_o:
            if s.follow is not None:
                s.yaw = 0.0
            s.follow = None
            self.say("Overview")
        elif k == K.K_v:
            s.water = not s.water
            self.say("Water " + ("on" if s.water else "off"))
        elif k == K.K_l:
            s.light = not s.light
            self.say("Lighting " + ("on" if s.light else "off"))
        elif k == K.K_h:
            from scene import HIDING, Scene
            Scene.hiding = HIDING[(HIDING.index(Scene.hiding) + 1) % len(HIDING)]
            self.choice.write_text(json.dumps({"hiding": Scene.hiding}))
            self.say("Behind things: " + {"faded": "shown faded", "bubble": "walls open around you", "mixed": "bubble and faded mixed"}[Scene.hiding])
        elif k == K.K_k:
            if self.skipping:
                self.skipping.stop(self.core, self.rd)
                self.skipping = None
                self.say("Not skipping")
            elif self.where == "fight" and self.live or not skip.on(self.rd):
                self.say("No battle to skip here" if self.where != "fight" else "Wait until this fight is over")
            elif time.time() > self.asked:
                self.asked = time.time() + 4
                self.say("Press K again to win this battle at once (no experience or gold for it)")
                self.note_until = self.asked
            else:
                self.asked, self.skipping = 0, skip.Skip()
                self.say("Skipping: it ends with this turn")
        elif k == K.K_F1:
            self.help = not self.help
        elif k == K.K_F5 and self.skipping:
            self.say("Wait until the battle is skipped")
        elif k == K.K_F5:
            self.state.write_bytes(self.core.save())
            self.say("State saved")
        elif k == K.K_F9 and self.state.exists():
            self.core.load(self.state.read_bytes())
            self.skipping = None
            s.shown = {}
            self.say("State loaded")
        elif k == K.K_F11:
            pygame.display.toggle_fullscreen()

    def turn(self, dx, dy=0):
        s = self.scene
        if s.follow is not None:
            s.orbit = (s.orbit + dx) % 360
            s.f_pitch = min(70, max(6, s.f_pitch + dy))
        else:
            s.yaw = (s.yaw + dx) % 360
            s.pitch = min(85, max(15, s.pitch + dy))

    def zoom(self, n):
        s = self.scene
        if s.follow is not None:
            s.f_dist = min(9, max(2, s.f_dist * 0.9 ** n))
        else:
            s.dist = min(s.farthest, max(5, s.dist * 0.9 ** n))

    def event(self, e):
        """Returns False when the window should close."""
        if e.type == K.QUIT:
            return False
        in3d = self.view3d and self.live
        if e.type == K.KEYDOWN:
            self.key(e)
        elif e.type == K.MOUSEWHEEL and in3d:
            self.zoom(e.y)
        elif e.type == K.MOUSEBUTTONDOWN and e.button in (1, 3):
            self.dragged = 0
        elif e.type == K.MOUSEMOTION and any(e.buttons) and in3d:
            self.dragged = getattr(self, "dragged", 0) + abs(e.rel[0]) + abs(e.rel[1])
            self.turn(e.rel[0] * 0.3, e.rel[1] * 0.2)
        elif e.type == K.MOUSEBUTTONUP and e.button == 1 and in3d and getattr(self, "dragged", 99) < 6:
            slot = None if self.scene.fixed_camera else self.scene.pick(*e.pos, pygame.display.get_window_size())
            if slot is not None:
                self.scene.drop_behind(slot)
                self.say_follow()
        return True

    def loop(self):
        sound = Sound(self.core.rate)
        pygame.display.set_caption("Shining Force live 3D   (TAB switches, F1 help)")
        self.step()
        self.draw(0)  # builds the scene now, so play does not start with a hitch
        self.core.audio.clear()
        pace = Pace(pygame.display.get_current_refresh_rate() or 60, self.core.fps)
        last, ticks = time.perf_counter(), 0
        gc.collect()                                      # Python's own tidying up takes a few milliseconds: only while the screen is dark
        gc.freeze()
        gc.disable()
        tidy = 0
        going = True
        while going:
            for e in pygame.event.get():
                going = self.event(e) and going
            held = pygame.key.get_pressed()
            self.core.press(*[b for k, b in BUTTONS.items() if held[k]])
            now = time.perf_counter()
            dt, last = min(now - last, 0.1), now
            if self.live and self.view3d:
                self.turn((held[K.K_e] - held[K.K_q]) * 110 * dt)
            n, dt = pace.frames(dt)
            for _ in range(n):
                self.step()
                sound.push(self.core)
                if self.crossing and self.view3d and not self.walk.gliding() or self.skipping:
                    self.hurry()
                ticks += 1
                if ticks % 60 == 0:
                    self.keep_sram()
            self.draw(dt)
            pygame.display.flip()
            if ticks > tidy + 600 and self.scene.fade < 0.02:
                gc.collect()
                tidy = ticks
            if n == 0:
                time.sleep(0.001)
        self.keep_sram()
        pygame.quit()


if __name__ == "__main__":
    App("--battle" in sys.argv, helpers=True).loop()
