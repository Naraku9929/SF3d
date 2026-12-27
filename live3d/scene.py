"""Draws the 3D view. It is handed a Battle read from memory and only ever looks at it."""
import time

import numpy as np
import gl
from sf1state import FACING_VEC, L, draw_words, paint_sprites, sprite_list, sprite_pixels, unpack_tiles, window_layer
from world import FLOOR, WATER, World, W, H, SQ

COMMON = """
uniform mat4 view_proj, sun_proj; uniform vec3 sun, eye, fog; uniform vec2 haze; uniform float fade, lit, time;
"""
SHADE = """
uniform sampler2DShadow shadow;
float sunlight(vec4 sp, float slope){
  vec3 q = sp.xyz/sp.w*0.5+0.5; if(q.z>1.0||any(lessThan(q.xy,vec2(0)))||any(greaterThan(q.xy,vec2(1)))) return 1.0;
  float s=0.0; for(int i=-1;i<=1;i++) for(int j=-1;j<=1;j++) s+=texture(shadow, vec3(q.xy+vec2(i,j)*1.2/2048.0, q.z-0.0012-0.003*slope));
  return s/9.0;
}
vec3 finish(vec3 c, vec3 p){ float d=length(p-eye); return mix(c, fog, smoothstep(haze.x,haze.y,d))*fade; }
"""
VS = COMMON + """
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec2 uv;
out vec3 P, N; out vec2 T; out vec4 S;
void main(){ P=pos; N=nrm; T=uv; S=sun_proj*vec4(pos,1); gl_Position=view_proj*vec4(pos,1); }
"""
# People and trees are flat pictures. Seen from above they would look squashed and lean over at the edges of the picture, so each is
# drawn turned to face the camera, up from its foot (nrm.y: height above it); depth and shadow are those of the upright picture.
VS_SPRITE = COMMON + """
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec2 uv; uniform vec3 cam_up;
out vec3 P, N; out vec2 T; out vec4 S;
void main(){ P=pos; N=vec3(0,1,0); T=uv; S=sun_proj*vec4(pos,1); vec4 u=view_proj*vec4(pos,1);
  gl_Position=view_proj*vec4(pos-vec3(0,nrm.y,0)+cam_up*nrm.y,1); if(u.w>0.01) gl_Position.z=u.z/u.w*gl_Position.w; }
"""
FS_WORLD = COMMON + SHADE + """
in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D art; uniform float water_on;
void main(){
  vec3 n=normalize(N), c=texture(art,T).rgb;
  float nl=max(dot(n,sun),0.0), s=sunlight(S,1.0-nl);
  vec3 sky=mix(vec3(0.38,0.36,0.42), vec3(0.50,0.55,0.70), n.y*0.5+0.5);
  float deep = smoothstep(0.4,-2.4,P.y);
  vec3 light=mix(vec3(1.0), sky*(1.0-0.55*deep) + vec3(0.86,0.72,0.50)*nl*s, lit);
  c*=light;
  if(water_on>0.5 && P.y<-0.95){ float w=smoothstep(-0.95,-1.3,P.y); c*=mix(vec3(1),vec3(0.35,0.62,0.75),w); }
  o=vec4(finish(c,P),1);
}"""
FS_SPRITE = COMMON + SHADE + """
in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D art; uniform vec4 tint;
uniform float cut; uniform vec3 hero;
void main(){ if(cut>0.02){ vec3 u=hero-eye; float L=length(u); u/=L; float t=dot(P-eye,u), r=length(P-eye-u*t)*L/max(t,0.1);
    float soft=fract(dot(floor(gl_FragCoord.xy/2.0),vec2(0.5,0.25)))*0.2; if(t<L-0.55 && r<(1.15+soft)*cut) discard; } vec4 c=texture(art,T); if(c.a<0.5) discard;
  float s=sunlight(S,0.3); vec3 light=mix(vec3(1.0), vec3(0.62,0.64,0.76)+vec3(0.46,0.38,0.24)*s, lit);
  o=vec4(finish(c.rgb*light*tint.rgb,P),1); }"""
FS_SHADOW = """in vec2 T; uniform sampler2D art; uniform float cut; void main(){ if(cut>0.5 && texture(art,T).a<0.5) discard; }"""
FS_GHOST = COMMON + """in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D art;
void main(){ vec4 c=texture(art,T); if(c.a<0.5) discard; o=vec4(mix(c.rgb,vec3(0.55,0.80,1.0),0.35)*fade,0.62); }"""
FS_WATER = COMMON + SHADE + """
in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D bed;
float h(vec2 p){ return sin(p.x*3.1+time*1.1)*0.5+sin(p.y*4.3-time*1.4+p.x)*0.35+sin((p.x+p.y)*7.7+time*2.3)*0.16+sin((p.x-p.y*1.3)*12.0-time*2.9)*0.08; }
void main(){
  float d=texture(bed,T).r; if(d<0.30) discard;
  vec2 e=vec2(0.03,0); vec3 n=normalize(vec3((h(P.xz-e.xy)-h(P.xz+e.xy))*2.0,1.0,(h(P.xz-e.yx)-h(P.xz+e.yx))*2.0));
  vec3 v=normalize(eye-P); float fr=0.04+0.96*pow(1.0-max(dot(n,v),0.0),4.0);
  float s=sunlight(S,0.0), sp=pow(max(dot(reflect(-sun,n),v),0.0),90.0)*s;
  vec3 c=mix(vec3(0.03,0.16,0.22), vec3(0.08,0.36,0.42), 0.5+0.5*h(P.xz*0.6))*(1.0+0.5*h(P.xz*1.7+3.0));
  c=mix(c, vec3(0.55,0.70,0.88), fr*0.7)*(0.62+0.38*s)+vec3(1.0,0.93,0.75)*sp;
  float shore=1.0-smoothstep(0.40,0.56,d+0.035*h(P.xz*2.0)); c=mix(c,vec3(0.80,0.92,0.95),shore*0.55);
  o=vec4(finish(c,P),0.86); }"""
FS_REACH = COMMON + "in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform vec4 tint; void main(){ o=vec4(tint.rgb*fade,tint.a); }"
FS_GLOW = COMMON + """in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform vec4 tint;
void main(){ vec2 q=abs(T-0.5)*2.0; float m=max(q.x,q.y); float corner=step(0.45,min(q.x,q.y)); if(m<0.84||corner<0.5) discard; o=vec4(tint.rgb*fade,tint.a); }"""
VS_FLAT = "layout(location=0) in vec2 pos; layout(location=1) in vec2 uv; out vec2 T; void main(){ T=uv; gl_Position=vec4(pos,0,1); }"
FS_FLAT = "in vec2 T; out vec4 o; uniform sampler2D art; void main(){ o=texture(art,T); }"
FS_SKY = """in vec2 T; out vec4 o; uniform vec3 fog; uniform float fade, tilt, inner; void main(){ float t=clamp(T.y*0.9+tilt,0.0,1.0); o=vec4(mix(fog,vec3(0.24,0.36,0.62)*(1.0-inner),t)*fade,1); }"""

FOG = (0.60, 0.68, 0.76)
HAZE = (16.0, 46.0)                                       # where the haze begins, and where nothing shows through it


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def look(eye, at, up=(0, 1, 0)):
    f = unit(np.subtract(at, eye))
    r = unit(np.cross(f, up))
    q = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, q, -f
    m[:3, 3] = -m[:3, :3] @ np.asarray(eye, float)
    return m


def perspective(fov, aspect, near, far):
    t = 1 / np.tan(np.radians(fov) / 2)
    return np.array([[t / aspect, 0, 0, 0], [0, t, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def ortho(r, near, far):
    return np.array([[1 / r, 0, 0, 0], [0, 1 / r, 0, 0], [0, 0, -2 / (far - near), -(far + near) / (far - near)], [0, 0, 0, 1]])


class Poses:
    """All four directions of every map sprite, unpacked from the ROM by its own code (unpack.py).

    Only used so a unit shows its correct side when the camera is not looking north.
    """

    def __init__(self, reader):
        self.rd, self.cache, self.dec = reader, {}, None
        try:
            from unpack import Decoder
            self.dec = Decoder(reader.rom)
        except Exception as e:
            print("pose unpacker unavailable, using the pose in video memory only:", e)

    def index(self, u):
        rom, rd = self.rd.rom, self.rd
        if not u.enemy:
            return u.entity
        kind = rom[rd._l(L["ENEMIES_LIST_POINTER"]) + (u.entity & 0x7F) * 4]
        return rom[rd._l(L["ENEMY_DATA_POINTER"]) + kind * 16 + 12]  # ENEMY_OFFSET_MAPSPRITE

    def get(self, u, live):
        """-> [front, left, back, right], each two 24x24 frames; None if it does not match the live sprite."""
        if self.dec is None:
            return None
        k = self.index(u)
        if k not in self.cache:
            self.cache[k] = self._unpack(k)
        p = self.cache[k]
        if p is not None and not any((live == f).all() for d in p for f in d):
            return None  # promoted, transformed or otherwise dressed differently: trust video memory
        return p

    def _unpack(self, k):
        rom = self.rd.rom
        l = lambda a: int.from_bytes(rom[a : a + 4], "big")
        sheets = []
        for table in self.tables():
            w, h, px = self.dec.decompress_mapsprite(rom[l(table + 4 * k) :][:4096])
            a = np.frombuffer(px, np.uint8).reshape(h, w)
            sheets.append([a[:, :24], a[:, 24:]])
        front, back, side = sheets
        return [front, side, back, [f[:, ::-1] for f in side]]

    def tables(self):
        if not hasattr(self, "_t"):
            rom = self.rd.rom
            # sub_9BD0 loads its three tables with "movea.l (p_pt_Mapsprites_x).l,a0" = 2079 pppppppp
            found, a = [], 0x9BD0
            while len(found) < 3:
                if rom[a : a + 2] == b"\x20\x79":
                    p = int.from_bytes(rom[a + 2 : a + 6], "big")
                    found.append(int.from_bytes(rom[p : p + 4], "big"))
                    a += 6
                else:
                    a += 2
            self._t = found
        return self._t


HIDING = ("faded", "bubble", "mixed")                    # how somebody shows behind a wall, a roof or a tree


AROUND = sorted(((x, y) for x in range(-14, 15) for y in range(-14, 15)), key=lambda q: abs(q[0]) + abs(q[1]))


class Scene:
    fixed_camera = False
    hiding = "faded"       # one for all scenes, set by the app: shown faded through it | it opens round him | both, as it was at first
    see_in = False         # can the scenery open? Not on the overworld and the first battlefield: there "bubble" shows him faded too
    farthest = 32  # how far the wheel can pull the overview camera back
    base = np.zeros(3)  # where the battle map's square (0, 0) lies in the scenery

    def __init__(self, reader):
        gl.load()
        self.rd, self.poses, self.world = reader, Poses(reader), None
        P = gl.program
        self.p_world, self.p_sprite, self.p_water, self.p_glow = P(VS, FS_WORLD), P(VS_SPRITE, FS_SPRITE), P(VS, FS_WATER), P(VS, FS_GLOW)
        self.p_ghost, self.m_ghost = P(VS_SPRITE, FS_GHOST), gl.Mesh((3, 3, 2))
        self.p_shadow, self.p_flat, self.p_sky = P(VS, FS_SHADOW), P(VS_FLAT, FS_FLAT), P(VS_FLAT, FS_SKY)
        self.shadow = gl.Shadow()
        self.t_map, self.t_units, self.t_tree = gl.Texture(mip=True), gl.Texture(), gl.Texture()
        self.t_hud, self.t_pic, self.t_bed = gl.Texture(), gl.Texture(), gl.Texture(smooth=True)
        self.m_trees, self.m_units, self.m_cursor = gl.Mesh((3, 3, 2)), gl.Mesh((3, 3, 2)), gl.Mesh((3, 3, 2))
        self.m_flat = gl.Mesh((2, 2))
        self.sun = unit((-0.52, 0.80, 0.42))
        centre = np.array([W / 2, 0, H / 2])
        self.sun_proj = ortho(17, 1, 70) @ look(centre + self.sun * 35, centre)
        self.p_reach, self.m_reach, self.reach = gl.program(VS, FS_REACH), gl.Mesh((3, 3, 2)), None
        self.cells, self.lay, self.short, self.aim, self.set = {}, None, False, None, None
        self.tree_at, self.m_sun_trees = None, None
        self.floor, self.worlds, self.fade = None, {}, 0.0
        self.shown, self.key, self.light, self.water = {}, None, True, True
        self.yaw, self.pitch, self.dist, self.focus = 0.0, 50.0, 13.0, np.array([8.5, 1.0, 17.5])
        self.follow, self.f_yaw, self.orbit = None, 0.0, 0.0
        self.still = None                                 # where the camera stands during a cutscene
        self.f_pitch, self.f_dist = 21.0, 4.3
        self.t, self.fixed, self.fog, self.haze = 0.0, 0, FOG, HAZE

    # -- per emulated frame ----------------------------------------------------
    def update(self, bt):
        rd = self.rd
        tiles = unpack_tiles(bt.vram)
        words = rd.map_tiles(bt)
        base, now = rd.palettes("PALETTE_1_BASE"), rd.palettes("PALETTE_1_CURRENT")
        self.fade = float(min(1, now[:16].astype(int).sum() / max(1, base[:16].astype(int).sum())))
        hole = words[36:48, 12:18] & 0x7FF  # the floor the earthquake opens
        seen = hole.tobytes() + tiles[hole.ravel()].tobytes()
        if self.world is None or seen != self.floor:
            self.floor = seen
            plain = base.copy()
            plain[16:32] = plain[:16]
            flat = plain[draw_words(words, tiles)]
            if self.world is None or self.world.broken != World.is_broken(flat):
                self._build(flat, bt)
        # the fade is applied once in the shader, so take palette 1 at full strength; palette 2 marks the squares
        # a unit can reach: they are drawn like the others, and flash() lays its own light over them
        self.flash(bt, words, id(self.world))
        words = np.where((words >> 13 & 3) == 1, words & ~0x2000, words)
        pal = np.concatenate([base[:16], base[:16], base[32:]])
        used = np.unique(words & 0x7FF)
        key = (words.tobytes(), pal[:32].tobytes(), tiles[used].tobytes())
        if key != self.key:
            self.key = key
            self.t_map.set(self.world.texture(pal[draw_words(words, tiles)]))
        self._units(bt, tiles, pal)
        self._hud(bt, tiles, now)
        self.bt = bt

    def flash(self, bt, words, lay):
        """The squares the active unit can move to or hit: the game gives them palette 2. lay: changes when the land does.
        Finding how the land lies in a square takes time, so it is done ahead, a few squares each frame."""
        lit = (words >> 13 & 3).reshape(bt.height, 3, bt.width, 3)[:, 1, :, 1] == 1
        if lay != self.lay:
            self.lay, self.cells, self.reach = lay, {}, None
        until, cx, cy = time.perf_counter(), *bt.cursor
        if self.reach is None or self.short or not np.array_equal(lit, self.reach):
            self.reach, self.short, v = lit, False, []
            for y, x in sorted(np.argwhere(lit).tolist(), key=lambda q: abs(q[0] - cy) + abs(q[1] - cx)):
                if (x, y) not in self.cells and time.perf_counter() > until + 0.004:
                    self.short = True                     # the rest with the next frame
                    break
                v.append(self.cell(x, y))
            self.m_reach.set(np.concatenate(v) if v else np.zeros((0, 8), np.float32))
        elif not lit.any():
            for dx, dy in AROUND:
                x, y = cx + dx, cy + dy
                if (x, y) not in self.cells and 0 <= x < bt.width and 0 <= y < bt.height:
                    self.cell(x, y)
                    if time.perf_counter() > until + 0.001:
                        break

    def cell(self, x, y):
        """A thin sheet that lies on the ground of one square."""
        if (x, y) not in self.cells:
            X, Z, n = x + self.base[0], y + self.base[2], 4
            g = np.linspace(0.02, 0.98, n + 1)
            h = np.array([[self.ground(X + a, Z + b) for a in g] for b in g]) + 0.035
            if np.ptp(h) < 1e-4:                          # flat: one piece will do
                g, h, n = g[[0, -1]], h[:2, :2], 1
            p = lambda j, i: (X + g[i], h[j][i], Z + g[j], 0, 1, 0, 0, 0)
            self.cells[x, y] = np.array([q for j in range(n) for i in range(n) for q in
                                         (p(j, i), p(j + 1, i), p(j + 1, i + 1), p(j, i), p(j + 1, i + 1), p(j, i + 1))], np.float32)
        return self.cells[x, y]

    def draw_reach(self, common):
        """A soft light on them that slowly swells and fades. (The console flickers them light and dark twice a second.)"""
        if self.reach is None or not self.reach.any():
            return
        self.p_reach.use(view_proj=common["view_proj"], sun_proj=common["sun_proj"], fade=self.fade, tint=(0.80, 0.92, 1.0, 0.25 + 0.08 * np.sin(self.t * 2 * np.pi / 2.4)))
        gl.DepthMask(0)
        self.m_reach.draw()
        gl.DepthMask(1)

    def ready(self, bt):
        """False while the console is still loading the battle map's pictures into video memory."""
        if self.world is not None and self.fade > 0.98:
            return True
        tiles = unpack_tiles(bt.vram)
        words = self.rd.map_tiles(bt) & 0x7FF
        return bool(tiles[np.unique(words)].reshape(-1, 64).any(1).mean() > 0.9)

    def _build(self, flat, bt):
        if flat.tobytes() not in self.worlds:
            self.worlds[flat.tobytes()] = World(flat, bt.terrain)
            World.prepare(bt.terrain)  # both shapes now, while the screen is dark, so the earthquake does not stall play
        w = self.world = self.worlds[flat.tobytes()]
        w.activate()
        self.m_world = gl.Mesh((3, 3, 2), w.solid)
        self.t_bed.set((w.depth * 255).astype(np.uint8)[..., None])
        self.t_tree.set(np.dstack([w.tree_art, w.tree_mask * np.uint8(255)]))
        q = lambda x, z: (x, WATER, z, 0, 1, 0, x / W, z / H)
        self.m_water = gl.Mesh((3, 3, 2), [q(-5, 9), q(-5, 20), q(8, 20), q(-5, 9), q(8, 20), q(8, 9)])
        self.tree_at, self.m_sun_trees, self.key = None, None, None

    def _units(self, bt, tiles, pal):
        sheet = np.zeros((24 * 4, 24 * 32, 4), np.uint8)
        words = {n: w for n, _, _, _, _, w in sprite_list(bt.vram)}
        self.art = {}
        for u in bt.units:
            word = words.get(3 if u.moving else 22 + u.slot, 0)
            frame = int((word & 0x7FF) - u.tile >= 9) if u.tile <= (word & 0x7FF) < u.tile + 18 else 0
            live = sprite_pixels(tiles, 3, 3, u.tile + 9 * frame)
            p = self.poses.get(u, live)
            if p:
                # the art loaded in video memory says which way the unit is turned, also right after a loaded state
                seen = [d for d in range(4) if any((live == f).all() for f in p[d])]
                if u.facing not in seen:
                    self.fixed += 1
                    u.facing = self.rd.facing[u.slot] = seen[0]
            for d in range(4):
                img = p[d][frame] if p else live
                rgba = np.dstack([pal[img + u.pal * 16], (img != 0) * np.uint8(255)])
                sheet[d * 24 : d * 24 + 24, u.slot * 24 : u.slot * 24 + 24] = rgba
            # glide between squares: the game walks one square in several frames, memory jumps at once
            goal = np.array([u.x + 0.5, self.stand(u.x, u.y), u.y + 0.5]) + self.base
            if u.drift != (0, 0):
                goal += (u.drift[0], 0, u.drift[1])
                goal[1] = self.ground(goal[0], goal[2])
                self.shown[u.slot] = goal
                continue
            if u.walked:                                  # on its way between two squares
                x, y = u.walked
                i, j = int(np.floor(x)), int(np.floor(y))
                rise = max(x - i, y - j)
                high = [self.stand(*q) for q in ((i, j), (i + (x > i), j + (y > j)))]
                self.shown[u.slot] = np.array([x + 0.5, high[0] + (high[1] - high[0]) * rise, y + 0.5]) + self.base
                continue
            at = self.shown.get(u.slot, goal)
            step = goal - at
            far = np.abs(step[[0, 2]]).max()
            self.shown[u.slot] = goal if far > 1.6 or far < 1e-3 else at + step * min(1, 0.14 / far)
        alive = {u.slot for u in bt.units}
        self.shown = {k: v for k, v in self.shown.items() if k in alive}
        self.t_units.set(sheet)
        if self.follow not in alive:
            self.follow = None

    def _hud(self, bt, tiles, now):
        """The game's own windows, menus and icons, lifted from its window layer."""
        img = window_layer(bt.ram, bt.vram, tiles)
        vint = self.rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"])
        chain = sprite_list(bt.vram)
        if vint == 0x9A8A:
            chain = [s for s in chain if s[0] != 3 and not 22 <= s[0] <= 63]
        elif vint == 0xB4F8:
            chain = [s for s in chain if s[0] != 3 and not 22 <= s[0] <= 53]
        # in the scenes before and after a battle other routines run, and people still stand on the field: they are in the 3D view already
        own = {22 + u.slot: u.tile for u in bt.units}
        chain = [s for s in chain if not (s[0] in own and own[s[0]] <= s[5] & 0x7FF < own[s[0]] + 18)]
        icons, _ = paint_sprites(tiles, chain)
        img = np.where(icons != 0, icons, img)
        cram = np.frombuffer(self.rd.core.save(), "<u2", 64, self._cram()).astype(int)
        lut = np.array([0, 36, 73, 109, 146, 182, 219, 255], np.uint8)
        pal = np.dstack([lut[cram & 7], lut[cram >> 3 & 7], lut[cram >> 6 & 7]])[0]
        self.t_hud.set(np.dstack([pal[img], (img != 0) * np.uint8(255)]))

    @staticmethod
    def _cram():
        from sf1state import CRAM_IN_STATE
        return CRAM_IN_STATE

    # -- camera ----------------------------------------------------------------
    def cycle(self, step=1):
        slots = sorted(self.shown)
        if slots:
            i = slots.index(self.follow) + step if self.follow in slots else (0 if step > 0 else -1)
            self.drop_behind(slots[i % len(slots)])

    def drop_behind(self, slot):
        fresh = self.follow is None
        self.follow, self.orbit = slot, 0.0
        if fresh:
            self.f_yaw = self.yaw

    def stage(self, on):
        """Called every frame of the game. While one of its cutscenes runs, the camera stands still where the scene is set. When the
        game takes its own view somewhere else, the camera waits until it has arrived there and then cuts to that place."""
        if not on:
            self.still = None
            return
        now = np.array(self.rest(), float)
        if self.still is None:
            self.still, self.was, self.rested, self.away = now, now, 0, 0
            if np.abs(now - self.focus).max() > 3:
                self.focus, self.aim = now, None
            return
        self.rested = self.rested + 1 if np.abs(now - self.was).max() < 0.02 else 0
        self.was = now
        dx, _, dz = np.abs(now - self.still)
        self.away = self.away + 1 if dx > 4.5 or dz > 3.5 else 0
        if self.away and self.rested >= 12 or self.away > 300:
            self.still = self.focus = now
            self.aim, self.away = None, 0

    def camera(self, dt, aspect):
        bt = self.bt
        follow = self.follow if self.still is None else None
        if follow is not None:
            u = next(u for u in bt.units if u.slot == self.follow)
            fx, fz = FACING_VEC[u.facing]
            want = np.degrees(np.arctan2(fx, -fz)) + self.orbit  # 0 = looking north
            self.f_yaw += ((want - self.f_yaw + 180) % 360 - 180) * (1 - np.exp(-dt * 5))
            yaw, pitch, dist, fov = self.f_yaw, self.f_pitch, self.f_dist, 58
            goal = self.shown[self.follow] + (0, 0.95, 0)
        else:
            yaw, pitch, dist, fov = self.yaw, self.pitch, self.dist, 42
            goal = self.rest() if self.still is None else self.still
        k = 1 - np.exp(-dt * 7)
        if follow is None and self.glides():         # in a battle the camera also sets off gently when the turn goes to somebody else
            if self.aim is None or self.set is not self.focus:
                self.aim = np.array(self.focus, float)
            q = 1 - np.exp(-dt * 14)
            self.aim = self.aim + (goal - self.aim) * q
            self.focus = self.set = self.focus + (self.aim - self.focus) * q
        else:
            self.aim, self.focus = None, self.focus + (goal - self.focus) * k
        now = np.array([pitch, dist, fov])
        self.lens = now if not hasattr(self, "lens") else self.lens + (now - self.lens) * k
        pitch, dist, fov = self.lens
        a, b = np.radians(yaw), np.radians(pitch)
        ahead = np.array([np.sin(a), 0, -np.cos(a)])
        back = -ahead * np.cos(b) + (0, np.sin(b), 0)
        eye = self.focus + back * dist
        if follow is not None:  # pull in rather than look through a wall
            for t in np.linspace(0.12, 1, 40):
                q = self.focus + back * dist * t
                if q[1] < self.ground(q[0], q[2]) + 0.15:
                    eye = self.focus + back * dist * max(0.12, t - 0.06) + (0, 0.25, 0)
                    break
            at = self.focus + ahead * 1.2
        else:
            at = self.focus
            x, _, z = eye - self.base                     # looking back from the cliffs: stay above them
            eye[1] = max(eye[1], self.ground(x, z) + self.base[1] + 1.2) if z < 7.75 or getattr(self.world, "hills", None) else eye[1]
        self.eye, self.ahead, self.right = eye, unit(np.subtract(at, eye)), np.array([np.cos(a), 0, np.sin(a)])
        self.cam_yaw = yaw
        self.vp = perspective(fov, aspect, max(0.1, dist * 0.01), max(120, dist * 2.5, self.haze[1] * 1.3)) @ look(eye, at)

    def rest(self):
        """What the overview camera looks at: whoever stands or walks at the cursor, himself and not his square. The square
        changes at once, and the camera would lurch from square to square."""
        c = self.bt.cursor
        u = next((u for u in self.bt.units if (u.x, u.y) == tuple(c)), None)
        if u is not None and u.slot in self.shown:
            return np.array(self.shown[u.slot], float)
        return np.array([c[0] + 0.5, self.stand(*c), c[1] + 0.5]) + self.base

    def glides(self):
        return True

    def stand(self, x, y):
        """How high somebody on this square of the map stands."""
        return self.world.stand(x, y)

    def ground(self, x, z):
        if not (0 <= x < W and 0 <= z < H):
            return max(0.0, (7.75 - z) * 0.95) if z < 7.75 else 0.0
        return self.world.height(int(x), int(z), x % 1, z % 1)

    def pick(self, px, py, size):
        """Slot of the character drawn under a window position, or None."""
        best = None
        for slot, at in self.shown.items():
            v = self.vp @ np.append(at + (0, 0.55, 0), 1)
            if v[3] <= 0.1:
                continue
            x, y = (v[0] / v[3] + 1) / 2 * size[0], (1 - v[1] / v[3]) / 2 * size[1]
            reach = 0.62 * size[1] / v[3]
            if abs(px - x) < reach and abs(py - y) < reach and (best is None or v[3] < best[0]):
                best = (v[3], slot)
        return best and best[1]

    # -- drawing ---------------------------------------------------------------
    def billboard(self, foot, right, w, h, uv, up=(0, 1, 0)):
        r, up = np.asarray(right) * w / 2, np.asarray(up, float) * h
        (u0, v0, u1, v1) = uv
        a, b, c, d = foot - r + up, foot - r, foot + r, foot + r + up
        return [(*p, 0, y, 0, *t) for p, y, t in ((a, h, (u0, v0)), (b, 0, (u0, v1)), (c, 0, (u1, v1)), (a, h, (u0, v0)), (c, 0, (u1, v1)), (d, h, (u1, v0)))]

    def unit_mesh(self, right, yaw):
        """right: horizontal axis of the quads. The pose shown depends on where the camera looks."""
        out = []
        turn = int(np.round(yaw / 90)) % 4  # 0 north, 1 east, 2 south, 3 west
        blink = self.rd.r[L["ACTOR_BLINKING_TOGGLE"] & 0xFFFF]
        for u in self.bt.units:
            # facing codes run down, left, up, right: a quarter turn of the camera to the right moves every pose on by one
            pose = (u.facing - turn) % 4
            s, p = 1 / (24 * 32), 1 / 96
            uv = ((u.slot * 24 + .02) * s, (pose * 24 + .02) * p, (u.slot * 24 + 23.98) * s, (pose * 24 + 23.98) * p)
            out += self.billboard(self.shown[u.slot] + (0, 0.02, 0), right, 1.15, 1.15, uv)
        return np.array(out, np.float32) if out else np.zeros((0, 8), np.float32)

    def tree_mesh(self, right):
        at = np.array([(x, -0.04, z) for x, z in self.world.trees + self.world.extra]) if self.tree_at is None else self.tree_at
        self.tree_at = at
        one = np.array(self.billboard(np.zeros(3), right, 1.5, 1.6, (0.01, 0.01, 0.99, 0.93)), np.float32)
        out = np.tile(one, (len(at), 1))
        out[:, :3] += np.repeat(at, 6, 0)
        return out

    def draw(self, size, dt, fbo=0):
        w, h = size
        self.t += dt
        self.camera(dt, w / h)
        E, D = gl.Enable, gl.Disable
        D(0x0BE2)
        E(0x0B71)
        gl.DepthMask(1)
        sun_right = unit(np.cross((0, 1, 0), self.sun))
        # shadows
        gl.BindFramebuffer(0x8D40, self.shadow.fbo)
        gl.Viewport(0, 0, self.shadow.n, self.shadow.n)
        gl.Clear(0x100)
        E(0x8037)
        gl.PolygonOffset(1.5, 3.0)
        self.p_shadow.use(view_proj=self.sun_proj, sun_proj=self.sun_proj, art=0, cut=0.0)
        self.cast(sun_right)
        self.t_units.bind(0)
        self.m_units.set(self.unit_mesh(sun_right, self.cam_yaw))
        self.m_units.draw()
        D(0x8037)
        # picture
        gl.BindFramebuffer(0x8D40, fbo)
        gl.Viewport(0, 0, w, h)
        gl.ClearColor(0, 0, 0, 1)
        gl.Clear(0x4100)
        D(0x0B71)
        self.m_flat.set([-1, -1, 0, 0, 1, -1, 1, 0, 1, 1, 1, 1, -1, -1, 0, 0, 1, 1, 1, 1, -1, 1, 0, 1])
        self.p_sky.use(fog=self.fog, inner=1.0 if max(self.fog) < 0.1 else 0.0, fade=self.fade, tilt=float(self.ahead[1]) * 0.9)
        self.m_flat.draw()
        E(0x0B71)
        for p in (self.p_sprite, self.p_ghost):
            p.use(cam_up=tuple(np.cross(self.right, self.ahead)))
        common = dict(view_proj=self.vp, sun_proj=self.sun_proj, sun=self.sun, eye=self.eye, fog=self.fog, haze=self.haze, fade=self.fade,
                      lit=1.0 if self.light else 0.0, time=self.t, art=0, shadow=1)
        self.shadow.bind(1)
        self.scenery(common)
        self.p_sprite.use(cut=0.0)
        self.t_units.bind(0)
        self.m_units.set(self.unit_mesh(self.right, self.cam_yaw))
        if self.all_faded():                              # everybody on the field; before the others are drawn, so that nobody shows through a comrade
            self.ghosts(common, range(len(self.bt.units)))
            self.p_sprite.use()
        self.m_units.draw()
        E(0x0BE2)
        gl.BlendFunc(0x302, 0x303)
        self.draw_hidden(common)
        if self.water:
            self.draw_water({k: v for k, v in common.items() if k != "art"})
        if self.bt.cursor_visible and self.rd._l(L["VINT_CONTEXTUAL_FUNCTION_ADDRESS"]) == 0x9A8A:
            x, z = self.bt.cursor
            y = self.stand(x, z) + 0.05
            x, z = x + self.base[0], z + self.base[2]
            q = lambda a, b: (x + a, y, z + b, 0, 1, 0, a, b)
            self.m_cursor.set([q(0, 0), q(0, 1), q(1, 1), q(0, 0), q(1, 1), q(1, 0)])
            gl.DepthFunc(0x203)
            pulse = 0.75 + 0.25 * np.sin(self.t * 6)
            self.p_glow.use(**{k: common[k] for k in ("view_proj", "sun_proj", "fade")}, tint=(1, 1, pulse, 0.95))
            self.m_cursor.draw()
            gl.DepthFunc(0x201)
        D(0x0B71)
        self.overlay(self.t_hud, size)
        D(0x0BE2)

    def cast(self, sun_right):
        """The scenery's shadows."""
        self.m_world.draw()
        self.p_shadow.use(cut=1.0)
        self.t_tree.bind(0)
        if self.m_sun_trees is None:
            self.m_sun_trees = gl.Mesh((3, 3, 2), self.tree_mesh(sun_right))
        self.m_sun_trees.draw()

    def scenery(self, common):
        self.t_map.bind(0)
        self.p_world.use(**common, water_on=1.0 if self.water else 0.0)
        self.m_world.draw()
        self.p_sprite.use(**common, tint=(1, 1, 1, 1))
        self.t_tree.bind(0)
        self.m_trees.set(self.tree_mesh(self.right))
        self.m_trees.draw()

    def fighting(self):
        return any(getattr(u, "enemy", False) for u in self.bt.units)

    def all_faded(self):
        """In a battle everybody behind something is shown, elsewhere only Max (see draw_hidden in townscene.py)."""
        return self.fighting() and (self.hiding == "faded" or self.hiding == "bubble" and not self.see_in)

    def ghosts(self, common, which):
        """The people with these places in the list, faded, only where something nearer has been drawn over them."""
        which = list(which)
        if not which:
            return
        mesh = self.unit_mesh(self.right, self.cam_yaw)
        self.m_ghost.set(np.concatenate([mesh[i * 6 : i * 6 + 6] for i in which]))
        gl.Enable(0x0BE2)
        gl.BlendFunc(0x302, 0x303)
        gl.DepthFunc(0x204)
        gl.DepthMask(0)
        self.p_ghost.use(view_proj=common["view_proj"], sun_proj=common["sun_proj"], fade=self.fade, art=0)
        self.t_units.bind(0)
        self.m_ghost.draw()
        gl.DepthMask(1)
        gl.DepthFunc(0x201)
        gl.Disable(0x0BE2)

    def draw_hidden(self, common):
        """Towns and the overworld also use this to show the player through a roof."""
        self.draw_reach(common)

    def draw_water(self, common):
        self.p_water.use(**common, bed=2)
        self.t_bed.bind(2)
        self.m_water.draw()

    def overlay(self, tex, size, aspect=4 / 3):
        """A console-sized image over the window, at the console's 4:3 shape."""
        w, h = size
        k = min(w / aspect, h)
        x, y = k * aspect / w, k / h
        self.m_flat.set([-x, -y, 0, 1, x, -y, 1, 1, x, y, 1, 0, -x, -y, 0, 1, x, y, 1, 0, -x, y, 0, 0])
        tex.bind(0)
        self.p_flat.use(art=0)
        self.m_flat.draw()

    def original(self, rgb, size, fbo=0):
        gl.BindFramebuffer(0x8D40, fbo)
        gl.Viewport(0, 0, *size)
        gl.Disable(0x0B71)
        gl.Disable(0x0BE2)
        gl.ClearColor(0, 0, 0, 1)
        gl.Clear(0x4100)
        self.t_pic.set(rgb)
        self.overlay(self.t_pic, size)
