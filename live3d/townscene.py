"""Draws the towns and castles walked through before the first battle. Like scene.py, it only looks at memory."""
import numpy as np
import gl
from scene import COMMON, FOG, FS_SPRITE, FS_WORLD, SHADE, VS, VS_SPRITE, Scene, look, ortho, unit
from sf1state import L, draw_words, paint_sprites, sprite_list, sprite_pixels, unpack_tiles, window_layer
import camp
import joined
import keep
import icesteps
import story
import storeys
import vista
from atlas import Atlas
from townview import ALONE, PAD, WATER, Place
from water import Ripples
from workshop import LOOK

CELL = 4  # water cells per map square
HAZE = (28.0, 75.0)
OUTLANDS = 1000  # added to a map's number: the land round it
far = lambda src: src.replace("smoothstep(haze.x,haze.y,d)", "smoothstep(haze.x,haze.y,d)*0.85")  # towns are wider than the battlefield
FS_TOWN = FS_WORLD.replace("uniform float water_on;", "uniform float water_on, sea_x, cut, floor_y, sunny; uniform vec3 hero;").replace(
    "smoothstep(0.4,-2.4,P.y)", "smoothstep(0.4,-2.4,P.y)*(1.0-sunny)").replace(
    "smoothstep(0.4,-2.4,P.y)", "smoothstep(0.2,-1.6,P.y-(P.x>sea_x?floor_y:0.0))").replace(
    "if(water_on>0.5 && P.y<-0.95){ float w=smoothstep(-0.95,-1.3,P.y);",
    "float up=P.y-(P.x>sea_x?floor_y:0.0), high=length(N); if(high>1.3) up=-0.1-0.4*(high-1.5); if(water_on>0.5 && up<-0.1 && dot(N,N)>0.7){ float w=smoothstep(-0.1,-0.5,up);")
assert FS_TOWN.count("sea_x") == 3
# falling water (pools.py marks it with a very short normal): the drawing runs down, dot by dot, inside each of its squares
assert FS_TOWN.count("c=texture(art,T).rgb;") == 1
FS_TOWN = FS_TOWN.replace("c=texture(art,T).rgb;", """c; { vec2 t=T; if(dot(N,N)<0.15){ float n=float(textureSize(art,0).y)/24.0, v=T.y*n;
    t.y=(floor(v)+fract(v-floor(time*36.0)/24.0))/n; } c=textureGrad(art,t,dFdx(T),dFdy(T)).rgb; }""")
# walls between the camera and Max open up around him, with a dotted edge
FS_TOWN = FS_TOWN.replace("void main(){", """void main(){
  if(cut>0.02 && P.y>0.12){ vec3 u=hero-eye; float L=length(u); u/=L; float t=dot(P-eye,u), r=length(P-eye-u*t)*L/max(t,0.1);
    float soft=fract(dot(floor(gl_FragCoord.xy/2.0),vec2(0.5,0.25)))*0.2; if(t<L-0.55 && r<(1.15+soft)*cut) discard; }""", 1)
# where a room of the same building is shown, the storeys that would lie on top of it are left out (see TownScene._open_up)
AWAY = """uniform sampler2D over; uniform vec4 lid; uniform float lids;
bool away(vec3 p){ if(lids<0.5) return false; vec2 q=(p.xz-lid.xy)*lid.zw; if(any(lessThan(q,vec2(0)))||any(greaterThan(q,vec2(1)))) return false;
  vec2 c=texture(over,q).rg; return p.y>(floor(c.r*255.0+0.5)*256.0+floor(c.g*255.0+0.5))/512.0-32.0; }
"""
FS_TOWN = FS_TOWN.replace("void main(){", AWAY + "void main(){ if(away(P)) discard;", 1)
FS_SHADE = "in vec3 P; in vec2 T; uniform sampler2D art; uniform float cut;" + AWAY + "void main(){ if(cut>0.5 && texture(art,T).a<0.5 || away(P)) discard; }"
FS_RIPPLE = COMMON + SHADE + """
in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D bed, wave; uniform vec2 cells; uniform vec4 pool;  // pool: corner and 1/size of the piece of water that moves
float h(vec2 t){ vec2 q=abs(t-0.5)*2.0; return (texture(wave,t).r-0.502)*7.0*(1.0-smoothstep(0.9,1.0,max(q.x,q.y))); }
float fine(vec2 p){ return sin(p.x*5.1+time*1.3+p.y)*0.5+sin(p.y*6.7-time*1.7+p.x*2.0)*0.4+sin((p.x+p.y)*11.0+time*2.6)*0.2; }
"""+AWAY+"""void main(){ if(away(P)) discard;
  float d=texture(bed,T).r; if(d<0.22) discard;
  vec2 W=(P.xz-pool.xy)*pool.zw, a=vec2(1.0/cells.x,0), b=vec2(0,1.0/cells.y), e=vec2(0.03,0);
  vec2 g=vec2(h(W-a)-h(W+a), h(W-b)-h(W+b))*1.5 + vec2(fine(P.xz-e.xy)-fine(P.xz+e.xy), fine(P.xz-e.yx)-fine(P.xz+e.yx))*0.45;
  vec3 n=normalize(vec3(g.x,1.0,g.y)), v=normalize(eye-P);
  float fr=0.04+0.96*pow(1.0-max(dot(n,v),0.0),4.0), s=sunlight(S,0.0), sp=pow(max(dot(reflect(-sun,n),v),0.0),70.0)*s;
  vec3 c=mix(vec3(0.05,0.24,0.50), vec3(0.13,0.46,0.78), clamp(0.5+0.35*h(W)+g.y*1.1-g.x*0.6,0.0,1.0));
  c=mix(c, vec3(0.60,0.76,0.95), fr*0.65)*(0.60+0.40*s)+vec3(1.0,0.95,0.82)*sp*0.8;
  float foam=1.0-smoothstep(0.30,0.52,d+0.10*h(W)+0.03*fine(P.xz*1.4)); c=mix(c,vec3(0.86,0.95,1.0),foam*0.6);
  o=vec4(finish(c,P),0.85); }"""

# a hearth fire: flames on a grid of square dots in the game's four fire colours, a new picture ten times a second; and its light on the floor
FS_FIRE = COMMON + """in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform float glow;
float r(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); }
float n(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(r(i),r(i+vec2(1,0)),f.x),mix(r(i+vec2(0,1)),r(i+vec2(1,1)),f.x),f.y); }
void main(){
  float t=floor(time*10.0)/10.0;
  if(glow>0.5){ vec2 q=vec2((T.x-0.5)*2.0,T.y); float a=max(0.0,1.0-length(q)); a=floor(a*a*12.0)/12.0;
    o=vec4(vec3(1.0,0.50,0.14)*fade,a*(0.42+0.30*n(vec2(t*3.0,1.0)))); return; }
  vec2 q=(floor(T*vec2(22.0,18.0))+0.5)/vec2(22.0,18.0); float x=(q.x-0.5)*2.0;
  float f=0.62*n(vec2(q.x*5.5,q.y*3.2-t*2.6))+0.38*n(vec2(q.x*12.0+3.0,q.y*6.0-t*4.4));
  float high=(1.0-x*x)*(0.50+0.34*n(vec2(q.x*4.0,t*1.7+7.0))+0.20*n(vec2(t*2.3,3.0)));
  float h=high+0.55*(f-0.45)-q.y*0.92; if(h<0.03) discard;
  vec3 c=h<0.14?vec3(0.55,0.10,0.0):h<0.33?vec3(0.92,0.18,0.02):h<0.52?vec3(0.98,0.52,0.10):vec3(1.0,0.86,0.45);
  o=vec4(c*fade,1.0); }"""



class View:
    """What the shared drawing code expects of a map: the people, and no cursor."""
    cursor_visible = False

    def __init__(self, units):
        self.units = units


class Part:
    """One map of the world on the graphics card, at its place in the world."""

    lids, lid, over, floor_y, name = 0.0, (0.0, 0.0, 1.0, 1.0), None, -7.0, None

    def __init__(self, place, at, sea_x=1e9, moving=True, bank=None):
        """at: (x, z) or (x, height, z). bank: how deep the water is, where the land beyond the map says so (outlands.py)"""
        self.place, self.at, self.sea_x, self.key = place, np.array(at if len(at) == 3 else (at[0], 0, at[1]), np.float32), sea_x, None
        self.shape = None
        self.looks, self.pieces, self.failed = {}, {}, False  # other states of this map: shapes, and how the picture changes
        self.t_map, self.t_tree, self.t_bed, self.t_wave = gl.Texture(mip=True), gl.Texture(), gl.Texture(smooth=True), gl.Texture(smooth=True)
        self.m_world, self.m_water, self.m_trees, self.m_sun_trees = (gl.Mesh((3, 3, 2)) for _ in range(4))
        self.ripples = None
        self.sea(place.bank if bank is None else bank, place.own if bank is None else np.ones_like(place.own), moving)

    def sea(self, bank, where, moving):
        """The water: how deep it is, four samples to a square, and which squares of it are drawn."""
        p = self.place
        self.t_bed.set((bank * 255).astype(np.uint8)[..., None])
        if moving:
            self.ripples = Ripples(bank > 0.22, CELL)
        self.pool = self.at[0] - PAD, self.at[2] - PAD, 1 / p.W, 1 / p.H
        y, x = np.nonzero((bank.reshape(p.H, CELL, p.W, CELL).max((1, 3)) > 0) & where)
        z = WATER + p.low[y, x]
        v = [np.stack([x + a - PAD, z, y + b - PAD, 0 * z, 0 * z + 1, 0 * z, (x + a) / p.W, (y + b) / p.H], -1) for a, b in ((0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0))]
        self.wet = len(y) > 0
        v = np.concatenate([np.stack(v, 1).astype(np.float32).reshape(-1, 8), getattr(p, "open_sea", np.zeros((0, 8), np.float32))])
        self.m_water.set(self.move(p.hills.float(v) if hasattr(getattr(p, "hills", None), "float") else v))

    def look(self):
        return {k: getattr(self.place, k) for k in LOOK if k != "solid"} | {"solid": self.move(self.place.solid)}

    def planted(self, trees):
        """Where the trees stand: a little into the ground."""
        return [(x, getattr(self.place, "soil", lambda x, z: 0.0)(x, z) - 0.04, z) for x, z in trees]

    def turn(self, key):
        """A door has opened or a roof has lifted."""
        look = self.looks[key]
        self.t_map.patch(self.pieces[self.key, key])
        self.place.__dict__.update(look)
        self.m_world.set(look["solid"])
        self.trees = np.array(self.planted(look["trees"]), np.float32).reshape(-1, 3) + self.at
        self.cuts, self.lit, self.key = look["cuts"], False, key

    def stand_up(self, place, pal, picture=None):
        """Things that stand on their squares by themselves, each cut out of the game's own picture."""
        self.cuts = getattr(place, "cuts", [])
        if self.cuts:
            if not hasattr(self, "t_cuts"):
                self.t_cuts, self.m_cuts, self.m_sun_cuts = gl.Texture(), gl.Mesh((3, 3, 2)), gl.Mesh((3, 3, 2))
            self.t_cuts.set(place.cut_picture(pal) if picture is None else picture)

    def cut_mesh(self, billboard, right):
        n = len(self.place.cut_ids)
        cuts = [(spot, i, *more) for spot, i, *more in self.cuts if not TownScene._gone(self, *(np.array(spot) + self.at + (0, 0.3, -0.2)))] if self.lids else self.cuts
        side = np.array(right, float)
        return [v for spot, i, dx, dy in ((*c, 0, 0)[:4] for c in cuts) for v in billboard(np.array(spot) + self.at + side * dx + (0, dy, 0), right, 1, 1, ((i + 0.01) / n, 0.01, (i + 0.99) / n, 0.99))]

    def footprint(self):
        """Which spots of the map this room covers, 8 to a square, and how high its floor is there. For rooms only."""
        if self.shape is None:
            from PIL import Image, ImageDraw
            p = self.place
            img = Image.new("1", (p.w * 8, p.h * 8))
            draw = ImageDraw.Draw(img)
            t = np.asarray(p.solid).reshape(-1, 3, 8)
            v, u = (np.floor(t[:, :, k].mean(1) + 1e-3).astype(int) + 12 for k in (2, 0))
            end = np.full(p.W, 1e9)                       # the floor ends at the last wall, though its front is drawn further down
            for x in range(p.W) if self.at[1] < -0.5 else ():
                ys = np.nonzero(p.raised[:, x] & p.own[:, x])[0]
                if len(ys) and not (p.walk[ys[-1] + 1 :, x] & p.own[ys[-1] + 1 :, x]).any() and p.Z1[ys[-1], x]:
                    end[x] = p.Z1[ys[-1], x]
            t = t[(t[:, 0, 4] > 0.5) & (t[:, :, 2].max(1) <= np.maximum(end[np.clip(u, 0, p.W - 1)], v - 11) + 0.01) & (t[:, :, 2].min(1) < end[np.clip(u, 0, p.W - 1)] - 0.01)]
            for t in (t[:, :, [0, 2]] * 8).round(1).tolist():
                draw.polygon([tuple(v) for v in t], fill=1)
            on = np.array(img)
            on[:, :-1] &= on[:, 1:]                       # the drawing takes in the right and lower edge as well
            on[:-1] &= on[1:]
            down = np.logical_or.reduce([np.pad(on, ((k, 0), (0, 0)))[: on.shape[0]] for k in range(1, 5)])
            on |= down & np.logical_or.reduce([np.pad(on, ((0, k), (0, 0)))[k:] for k in range(1, 5)])   # the seam between a floor and the wall before it
            floor = np.full((p.h * 8, p.w * 8), self.at[1], np.float32)
            for f in p.flights:                           # the shaft of a staircase goes on below the floor
                if not f.up:
                    floor[f.y * 8 : f.y * 8 + 8, f.x * 8 : f.x * 8 + 8] -= 2.0
            self.shape = on, floor
        return self.shape

    def free(self):
        """Gives the graphics card its memory back."""
        for v in self.__dict__.values():
            if isinstance(v, (gl.Texture, gl.Mesh)):
                v.free()

    def move(self, mesh):
        mesh = np.array(mesh, np.float32)
        mesh[:, :3] += self.at
        return mesh

    def fill(self, picture, tree, trees):
        """The map changed: new art, new shape. trees: where each one stands, (n, 3)."""
        self.t_map.set(picture)
        self.t_tree.set(tree)
        self.m_world.set(self.move(self.place.solid))
        self.trees, self.lit = np.asarray(trees, np.float32).reshape(-1, 3) + self.at, False
        if self.name and self.name[1]:
            self.footprint()


def parked(town, p):
    """People the story has no use for now are kept by the game on closed squares along the edge of the map, in the sea or a wood."""
    return p.slot > 0 and 0 <= p.x < town.width and 0 <= p.y < town.height and bool(town.a[p.y, p.x] & 0x8000) and (p.x in (0, town.width - 1) or p.y in (0, town.height - 1))


class TownScene(Scene):
    see_in = True  # open walls that stand between the camera and Max

    def __init__(self, reader, towns):
        super().__init__(reader)
        self.towns, self.atlas, self.parts, self.now, self.part = towns, Atlas(reader.rom), {}, [], None
        self.places, self.states, self.bright, self.out, self.was_out = {}, {}, False, False, None
        self.goal, self.strides = None, None
        self.crew, self.wanted, self.post, self.shapes = [], {}, {}, {}  # helper processes, and what they are to do
        self.name, self.near_me, self.key_now, self.kit, self.dark = None, None, None, None, False
        self.origin = np.zeros(3, np.float32)
        self.p_world, self.p_ripple = gl.program(VS, far(FS_TOWN)), gl.program(VS, far(FS_RIPPLE))
        self.p_sprite = gl.program(VS_SPRITE, far(FS_SPRITE))
        self.p_shadow = gl.program(VS, FS_SHADE)
        self.region, self.was_region, self.origins = None, None, {}   # which room of the map Max is in; and where each room that is shown hangs
        self.p_fire, self.m_fire, self.m_glow = gl.program(VS, FS_FIRE), gl.Mesh((3, 3, 2)), gl.Mesh((3, 3, 2))
        self.dist, self.pitch = 12.0, 52.0
        self.last, self.gap = None, 0.0                   # gap: how far the walls round Max have opened, 0 to 1

    tree_size, tree_uv = (1.5, 1.6), (0.01, 0.01, 0.99, 0.93)

    @property
    def place(self):
        return self.part and self.part.place

    def square(self, slot):
        """Where someone is drawn, as a square of the map the game has loaded (with fractions), or None."""
        at = self.shown.get(slot)
        return None if at is None else (at - self.places.get(slot, self.origin))[[0, 2]] - 0.5

    # -- per emulated frame ----------------------------------------------------
    def update(self, town):
        """Returns False while the scenery of a new map is not ready yet."""
        rd = self.rd
        tiles = unpack_tiles(town.vram)
        base, now = rd.palettes("PALETTE_1_BASE"), rd.palettes("PALETTE_1_CURRENT")
        self.fade = float(min(1, now[:16].astype(int).sum() / max(1, base[:16].astype(int).sum())))
        if self.fade > 0.99:
            self.bright = False
        elif self.bright:  # just walked over from the map next door: the world does not blink
            self.fade = 1.0
        me = town.people[0]
        self.region = storeys.region(town.number, me.x, me.y)
        self.out = joined.group(town.number) is not None and self.region == 0
        origin = self._hang(town.number, self.region)
        self.dark = self.fade < 0.02
        key = (town.number, self.region, town.a.tobytes(), town.b.tobytes(), town.roof, base[:16].tobytes())
        if key != self.key:
            if not self._map(town, tiles, base):
                return False
            self.key = key if not self.wanted else None   # else look again in the next frame
        self.origin = origin
        self.fog = (0.0, 0.0, 0.0) if storeys.dark(town.number, self.region) else FOG
        self.last = town.number
        self._people(town, tiles, base)
        self._hud(town, tiles, now)
        self.bt = View([p for p in town.people if p.slot in self.shown])
        self.near_me, self.key_now, self.kit = town, self.part.key, (tiles, base)
        return True

    @staticmethod
    def _hang(number, room):
        """Where a room, or the place itself, stands in the world."""
        x, z = joined.offset(number) if room is not None else (0, 0)
        return np.array([x, 0, z], np.float32) + np.array(storeys.offset(number, room or 0), np.float32)

    def _map(self, town, tiles, pal):
        k, room = town.number, self.region
        new = (k, room) != (self.last, self.was_region)
        self.states[k], self.now_people = town, town.people
        self.wanted.clear()                               # what was wanted for the frame before
        land = [self._outlands(k)] if k in ALONE else []
        view = self._outlands(k) if k in vista.OF and not room else None
        if k in vista.OF and not room:
            land.append(view)
        part = self._part(town, tiles, pal, k, room)
        now, rooms = [part], [room]
        if room is not None:
            for r in storeys.shown(k, room) + self._tops(k, room, town.roof):
                now.append(self._part(town, tiles, pal, k, r))
                rooms.append(r)
            # the map next door as it was left, or as the ROM has it if nobody has been there yet
            near = joined.neighbours(k, town.ram) if not storeys.dark(k, room) else []
            next_door = lambda q, current, r=0: self._part(self.states.get(q) or self.atlas.town(q), self.atlas.tiles(q), self.atlas.palette(q), current, r)
            for q in near:
                for r in [0] + self._tops(q, 0):
                    now.append(next_door(q, k, r))
        now += land
        if any(p is None for p in now):
            return False
        self.haze = vista.HAZE if view is not None else HAZE
        self.part, self.now, self.was_out, self.was_region = part, now, self.out, room
        self.name = part.name
        self.origins = {r: (q.at, q.place) for r, q in zip(rooms, now)}
        self._open_up(k, room)
        if new and self.out and k in joined.SEAM:  # and get everything ready for walking over there, while the screen is still dark
            for q in near:
                next_door(q, q)
                self._part(town, tiles, pal, q)
        self.world = self.place
        self._forget(k)
        return True

    @staticmethod
    def _tops(number, room, roof=0):
        """The top of a tower, seen from anywhere but the tower itself. roof: the one that is off."""
        if number in storeys.SPIRES:
            floors, under = storeys.SPIRES[number]
            return list(floors) if room == 0 and roof != under else []
        return [storeys.TOPS[number]] if number in storeys.TOPS and room not in storeys.INSIDE[number] else []

    def _open_up(self, k, room):
        """Whatever would lie on top of a room that is shown is left out: the floors above it, the ground over a cellar."""
        shown = [q for q in self.now if q.name[0] == k and q.name[1]]
        way = storeys.path(k, room) if room else []
        for q in self.now:
            if q.name[0] >= OUTLANDS and q.name[2] not in ALONE:
                continue
            over = [p for p in shown if p is not q and (q.name[1] == 0 or q.name[0] != k or p.name[1] in way and q.name[1] in way and way.index(p.name[1]) > way.index(q.name[1]))]
            q.lids = 0.0
            if not over:
                continue
            sig = tuple((p.name, p.key[2]) for p in over)
            if q.over is None or q.over[0] != sig:
                w, h, corner = (q.place.w + 24) * 8, (q.place.h + 24) * 8, q.at - (12, 0, 12)
                top = np.full((h, w), 31.9, np.float32)
                own = np.zeros(top.shape, bool)
                for p in over:
                    on, floor = p.footprint()
                    ys, xs = np.nonzero(on)
                    dx, dz = np.round((p.at - corner)[[0, 2]] * 8).astype(int)
                    low, cellar = floor[ys, xs], p.at[1] < q.at[1] - 0.5
                    lid = float(p.at[1]) + p.place.high       # a room two floors down: the ground before it opens far enough to look in
                    # nothing stands right against a room, nor between a cellar and the camera, but the ground there stays
                    ground = np.kron(q.place.lift, np.ones((8, 8), np.float32)) + q.at[1] + 0.06
                    for s, side in ([(s, 0) for s in range(1, 25 if cellar else 2)] + [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]):
                        y, x = ys + dz + s, xs + dx + side
                        m = (y >= 0) & (y < h) & (x >= 0) & (x < w)
                        g = ground[y[m], x[m]]
                        if not cellar:
                            g = np.maximum(g, float(p.at[1]))
                        elif lid < q.at[1] - 0.5 and s * 0.125 < q.at[1] - lid:
                            g = np.full_like(g, lid - 0.02)
                        top[y[m], x[m]] = np.minimum(top[y[m], x[m]], g)
                    y, x = ys + dz, xs + dx
                    m = (y >= 0) & (y < h) & (x >= 0) & (x < w)
                    top[y[m], x[m]] = np.minimum(top[y[m], x[m]], low[m])
                    own[y[m], x[m]] = True
                v = np.round((top + 32) * 512).astype(int)
                t = q.over[1] if q.over else gl.Texture()
                t.set(np.dstack([v >> 8, v & 255, v * 0, v * 0 + 255]).astype(np.uint8))
                q.over = sig, t, top, corner
                self._bank(q, top, own, min([float(p.at[1]) + p.place.high - 0.02 for p in over if float(p.at[1]) + p.place.high < q.at[1] - 0.5], default=None))
            elif q.eaves[0] != q.key[2]:                  # its own roof has lifted or closed: the side of the cut goes or comes with it
                self._sides_of(q, *q.eaves[1:])
            q.lids, q.lid = 1.0, (float(q.over[3][0]), float(q.over[3][2]), 8 / q.over[2].shape[1], 8 / q.over[2].shape[0])

    def _bank(self, q, top, own, deep=None):
        """Where a room was cut into a cliff, the rock beside it is seen from the side."""
        out, p, C = [], q.place, 4
        gone = top < 31
        near = np.kron((p.rock[:-1, :-1] > 0.05) | (p.lift > 0), np.ones((8, 8), bool))
        if (gone & near).any():
            def high(x, z):                               # corner values of the rock, in between by eighths
                j, i = min(int(z), p.H - 1), min(int(x), p.W - 1)
                a, b, r = x - i, z - j, p.rock
                if p.lift[j, i] and not r[j, i]:
                    return float(p.lift[j, i])
                return float((r[j, i] * (1 - a) + r[j, i + 1] * a) * (1 - b) + (r[j + 1, i] * (1 - a) + r[j + 1, i + 1] * a) * b)
            for d in (0, 1):
                g = gone if d == 0 else gone.T
                H, W = g.shape
                for v in range(0, H - C, C):
                    row = g[v + C // 2]
                    for u in np.nonzero(row[1:] != row[:-1])[0] + 1:
                        ends = [(u / 8, v / 8), (u / 8, (v + C) / 8)] if d == 0 else [(v / 8, u / 8), ((v + C) / 8, u / 8)]
                        (xa, za), (xb, zb) = ends
                        ya, yb = high(xa, za), high(xb, zb)
                        if max(ya, yb) < 0.1:
                            continue
                        s = 1 if row[u] else -1           # it faces the room
                        n = (s, 0, 0) if d == 0 else (0, 0, s)
                        j, i = min(int(za), p.H - 1), min(int(xa), p.W - 1)
                        t = lambda a, y: p.uv(np.float32(p.sx[j, i] + 0.02 + 0.96 * a), np.float32(p.sy[j, i] + 0.02 + 0.96 * (y % 1)))
                        for lo in np.arange(0, max(ya, yb), 1.0):
                            A, B = (min(ya, lo + 1), min(yb, lo + 1))
                            c = [(xa - PAD, max(A, lo), za - PAD), (xa - PAD, lo, za - PAD), (xb - PAD, lo, zb - PAD), (xb - PAD, max(B, lo), zb - PAD)]
                            w = [t(0, 0), t(0, .98), t(1, .98), t(1, 0)] if (v // C) % 2 == 0 else [t(1, 0), t(1, .98), t(0, .98), t(0, 0)]
                            out += [(*c[e], *n, *w[e]) for e in (0, 1, 2, 0, 2, 3)]
        # where a wall or a rock was taken away the ground shows the top of that wall: draw it like the nearest square one can walk on
        R = np.zeros((p.H, p.W), bool)
        for m in (p.raised, p.hung, p.cover, p.stub, p.lone, p.rock[:-1, :-1] > 0.05, p.box > 0):
            R |= m
        bare = (gone & ~own & np.kron(R, np.ones((8, 8), bool)))
        if deep is not None:
            bare &= top > deep + 0.02
        if p.room and q.at[1] > 0.5:                      # an upper floor ends at its own walls
            bare[PAD * 8 : -PAD * 8, PAD * 8 : -PAD * 8] &= q.footprint()[0]
        J, I = np.nonzero(bare.reshape(p.H * 4, 2, p.W * 4, 2).any((1, 3)))
        good = np.argwhere(p.walk & (p.rock[:-1, :-1] < 0.05) & ~R)
        if len(J) and len(good):
            sq, back = np.unique(np.stack([J // 4, I // 4], 1), axis=0, return_inverse=True)
            near_ = good[((sq[:, None] - good[None]) ** 2).sum(2).argmin(1)][back.ravel()]
            for j, i, (v, u) in zip(J.tolist(), I.tolist(), near_.tolist()):
                x, z, y = i / 4, j / 4, float(p.lift[v, u]) + 0.03
                t = [p.uv(np.float32(p.sx[v, u] + p.w + .01 + .98 * (x % 1 + a)), np.float32(p.sy[v, u] + .01 + .98 * (z % 1 + b))) for a, b in ((0, 0), (0, .25), (.25, .25), (.25, 0))]
                c = [(x + a - PAD, y, z + b - PAD) for a, b in ((0, 0), (0, .25), (.25, .25), (.25, 0))]
                out += [(*c[e], 0, 1, 0, *t[e]) for e in (0, 1, 2, 0, 2, 3)]
        if deep is not None:                              # bare earth round a room two floors down, and the sides of the pit
            y0 = float(deep - q.at[1])
            js, is_ = np.nonzero(np.abs(top - deep) < 0.01)
            w, h = 2.0 * p.w, p.h
            dark, side = p.uv(np.float32(w + .5), np.float32(15.5)), lambda a, b: p.uv(np.float32(w + .02 + .96 * a), np.float32(8 + b))
            open_ = np.zeros((top.shape[0] + 2, top.shape[1] + 2), bool)
            open_[1:-1, 1:-1] = top < deep + 0.01
            hole = set(zip((js // 2).tolist(), (is_ // 2).tolist()))
            for j, i in hole:
                xa, za = i / 4 - PAD, j / 4 - PAD
                c = [(xa, y0, za), (xa, y0, za + .25), (xa + .25, y0, za + .25), (xa + .25, y0, za)]
                out += [(*c[e], 0, 1, 0, *dark) for e in (0, 1, 2, 0, 2, 3)]
            for d in (0, 1):
                g = open_ if d == 0 else open_.T
                v, u = np.nonzero(g[1:-1, 1:] != g[1:-1, :-1])
                for a, b in zip(v.tolist(), u.tolist()):
                    s = 1 if g[a + 1, b + 1] else -1
                    e0, e1 = ((b / 8, a / 8), (b / 8, a / 8 + .125)) if d == 0 else ((a / 8, b / 8), (a / 8 + .125, b / 8))
                    f = (a % 8) / 8
                    c = [(e0[0] - PAD, 0, e0[1] - PAD), (e0[0] - PAD, y0, e0[1] - PAD), (e1[0] - PAD, y0, e1[1] - PAD), (e1[0] - PAD, 0, e1[1] - PAD)]
                    t = [side(f, 0), side(f, min(-y0, 1.9)), side(f + .125, min(-y0, 1.9)), side(f + .125, 0)]
                    out += [(*c[e], *((s, 0, 0) if d == 0 else (0, 0, s)), *t[e]) for e in (0, 1, 2, 0, 2, 3)]
        if not hasattr(q, "m_bank"):
            q.m_bank = gl.Mesh((3, 3, 2))
        self._sides_of(q, gone, own, np.array(out, np.float32).reshape(-1, 8))

    def _sides_of(self, q, gone, own, out):
        q.eaves = q.key[2], gone, own, out
        gable = self._gable(q.place, gone, own) if q.place.cover.any() else np.zeros((0, 8), np.float32)
        q.m_bank.set(q.move(np.concatenate([out, gable])))

    @staticmethod
    def _gable(p, gone, own):
        """Where a room stands in a roof that is higher than its walls, the roof ends in a side laid with tiles, down to the eaves."""
        none = np.zeros((0, 8), np.float32)
        T = np.asarray(p.solid).reshape(-1, 3, 8)
        T = T[T[:, 0, 4] > 0.2][:, :, :3]
        T = T[T[:, :, 1].max(1) > p.high + 0.1].astype(float)
        v, u = (np.clip(np.floor(T[:, :, k].mean(1)).astype(int) + PAD, 0, n - 1) for k, n in ((2, p.H), (0, p.W)))
        T = T[p.cover[v, u]]
        cut = np.zeros((2,) + gone.shape, bool)
        cut[0][:, 1:], cut[1][1:] = gone[:, 1:] != gone[:, :-1], gone[1:] != gone[:-1]
        if not len(T) or not own.any():
            return none
        many = np.pad((cut[0] | cut[1]).reshape(p.H, 8, p.W, 8).any((1, 3)).cumsum(0).cumsum(1), ((1, 0), (1, 0)))        # only what lies over a cut
        (z0, x0), (z1, x1) = ([np.clip(np.floor(f(T[:, :, k], axis=1) + e).astype(int) + PAD + n, 0, m) for k, m in ((2, p.H), (0, p.W))]
                              for f, e, n in ((np.min, -0.02, 0), (np.max, 0.02, 1)))
        T = T[many[z1, x1] - many[z0, x1] - many[z1, x0] + many[z0, x0] > 0]
        if not len(T):
            return none
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (b[:, 2] - a[:, 2])
        a, b, c, area = (m[np.abs(area) > 1e-6] for m in (a, b, c, area))

        tile = (getattr(p, "sides", None) or {}).get(0)
        if tile is None:
            tile = np.argwhere(p.cover & p.light)[0] if (p.cover & p.light).any() else np.argwhere(p.cover)[0]
        X, Y, low, out = float(p.sx[tuple(tile)]), float(p.sy[tuple(tile)]), p.high - 0.1, []
        roofed = np.kron(p.cover, np.ones((8, 8), bool))
        for d in (0, 1):
            j, i = np.nonzero(cut[d] & (roofed | np.roll(roofed, 1, 1 - d)))
            s = np.where(gone[j, i], 1.0, -1.0)           # it faces the room
            x0, z0 = i / 8 - PAD - (0.01 * s if d == 0 else 0), j / 8 - PAD - (0.01 * s if d else 0)         # just on the side of the roof that stays
            x1, z1 = x0 + 0.125 * d, z0 + 0.125 * (1 - d)
            high = []
            for x, z in ((x0 + 0.02 * d, z0 + 0.02 * (1 - d)), (x1 - 0.02 * d, z1 - 0.02 * (1 - d))):
                x, z = x[:, None], z[:, None]
                f = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (z - a[:, 2])) / area
                g = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (x - a[:, 0]) * (b[:, 2] - a[:, 2])) / area
                on = (f > -1e-3) & (g > -1e-3) & (f + g < 1.001)
                high.append(np.where(on, a[:, 1] + f * (b[:, 1] - a[:, 1]) + g * (c[:, 1] - a[:, 1]), 0.0).max(1, initial=0.0))
            ya, yb = high
            n, f = np.stack([s * (d == 0), s * 0, s * d], 1), ((j if d == 0 else i) % 8) / 8
            for y0 in np.arange(low, max(ya.max(initial=0), yb.max(initial=0)), 1.0):
                m = (np.minimum(ya, yb) > low + 0.02) & (np.maximum(ya, yb) > y0)
                A, B, e = np.clip(ya, y0, y0 + 1)[m], np.clip(yb, y0, y0 + 1)[m], np.full(m.sum(), y0)
                q = [np.stack(v, 1) for v in ((x0[m], A, z0[m]), (x0[m], e, z0[m]), (x1[m], e, z1[m]), (x1[m], B, z1[m]))]
                t = [np.asarray(p.uv(np.float32(X + 0.02 + 0.96 * (f[m] + k)), np.float32(Y + 0.02 + 0.96 * v)), np.float32).reshape(-1, 2)
                     for k, v in ((0, y0 + 1 - A), (0, 0 * e + 1), (0.125, 0 * e + 1), (0.125, y0 + 1 - B))]
                out.append(np.stack([np.concatenate([q[k], n[m], t[k]], 1) for k in (0, 1, 2, 0, 2, 3)], 1).reshape(-1, 8))
        return np.concatenate(out).astype(np.float32) if out else none

    @staticmethod
    def _gone(q, x, y, z):
        """Is this point of the world left out of a map, because a room is shown there?"""
        if not q.lids:
            return False
        top, corner = q.over[2:]
        j, i = int(np.floor((z - corner[2]) * 8)), int(np.floor((x - corner[0]) * 8))
        return 0 <= j < top.shape[0] and 0 <= i < top.shape[1] and y > top[j, i]

    def _forget(self, k):
        """Scenery of places left behind some time ago."""
        keep = {q.name for q in self.now} | {n for n in self.parts if n[0] == k or joined.group(k) and n[0] in joined.group(k)}
        old = [n for n in self.parts if n not in keep]
        for n in old[: max(0, len(old) - 4)]:
            self.parts.pop(n).free()

    def _part(self, town, tiles, pal, current, room=-1):
        """The scenery of one map, or of one room beside it, in the state it is in. With helpers: None, or the way it was a moment
        ago, until it is ready."""
        k = town.number
        room = self.region if room == -1 else room
        name = (k, room, current if room == 0 and joined.group(k) else k)
        t = self._drawn(town, room)
        roof = town.roof if k == current and room == self.region else storeys.lifted(k, self.region, town.a) if k == current and room == 0 and self.region else keep.lifted(k, current, getattr(self, "now_people", None))
        state = t.a, t.b, roof
        key = (t.a.tobytes(), t.b.tobytes(), state[2], pal[:16].tobytes())
        q = self.parts.get(name)
        if q is not None and q.key == key:
            return q
        if q is not None and q.place.state != story.state(k, t.a) and not self.crew:
            self.parts.pop(name).free()                   # the story has changed the whole place
            q = None
        if self.crew:
            if q is not None and (q.key, key) in q.pieces:
                q.turn(key)
                return q
            self.wanted[name], self.shapes[k] = (key, state, tiles, pal), t.a.shape
            return None if q is None or self.dark or q.key[3] != key[3] else q
        if q is None:
            place = Place(t, self.atlas.words(k), tiles, name[2] if room == 0 and joined.group(k) else None, self.atlas.ground(k), room or 0)
            q = self.parts[name] = self._new_part(name, place)
        t.roof = roof
        q.place.set_state(t)
        if not name[1] and hasattr(q.place.hills, "float") and q.key is None:
            q.sea(q.place.bank, q.place.own, True)        # now it is known how high each water lies
        q.fill(q.place.paint(t, tiles, pal), q.place.tree_picture(pal), q.planted(q.place.trees))
        q.stand_up(q.place, pal)
        q.key = key
        return q

    @staticmethod
    def _drawn(town, room):
        """A map without the rooms beside it, or a copy of it all."""
        from town import Town
        if not room and (town.number in joined.ISLANDS or town.number in storeys.ROOMS or town.number in storeys.ASIDE or town.number in storeys.PATCH or town.open and town.number in storeys.FIELDS):
            return joined.outdoors(town)
        return Town(town.number, town.width, town.height, town.a, town.b, town.roof, town.people, town.vram, town.ram, open=town.open)

    def _outlands(self, k):
        """The land round a small map, or None until a helper has made it."""
        k = vista.OF.get(k, k)
        name = (OUTLANDS + k, 0, k)
        if name in self.parts:
            return self.parts[name]
        if self.crew:
            self.wanted[name] = None
            return None
        from outlands import build
        return self._settle(name, *(build if k in ALONE else vista.build)(self.atlas, k))

    def _settle(self, name, land, picture, tree):
        q = self.parts[name] = Part(land, land.corner, moving=False)
        if name[2] in ALONE:
            q.sea(land.bank, ~land.covered, False)                # the water of the small map itself is drawn, and moves, with that map
        q.t_wave.set(np.full((1, 1, 1), 128, np.uint8))
        q.fill(picture, tree, q.planted(land.trees))
        q.name, q.key, q.cuts = name, (b"", b"", 0, b""), []
        for n, p in self.parts.items():
            if n[0] == name[2] and name[2] in ALONE:                               # it was ready first
                p.sea(land.shore, np.ones_like(p.place.own), True)
        return q

    def _new_part(self, name, place):
        k, room = name[:2]
        at = self._hang(k, room)
        land = self.parts.get((OUTLANDS + k, 0, k)) if k in ALONE else None
        q = Part(place, at, 36.0 if k == 0 and room is None else -1e9 if room and at[1] < -0.5 else 1e9, bank=land and land.place.shore)
        q.name, q.floor_y = name, float(at[1]) if room else -7.0
        return q

    # -- the helpers -----------------------------------------------------------
    def tend(self):
        """Takes in what the helpers have finished and gives them the next thing to do. Called every frame."""
        for h in self.crew:
            got = h.take()
            if got:
                self._arrived(*got[0], got[1])
            if h.dead:                                    # do without them from now on
                self.crew, self.parts, self.wanted, self.key = [], {}, {}, None
                return
        for i, h in enumerate(self.crew):
            if not h.busy:
                mine = [n for n in self.wanted if self.post.setdefault(n, len(self.post) % len(self.crew)) == i]
                if mine:
                    n = mine[0]
                    job = self.wanted.pop(n)
                    if job is None:
                        h.give("outlands", (n,), n, n[2])
                        continue
                    key, state, tiles, pal = job
                    q = self.parts.get(n)
                    if q is not None and q.key[3] == key[3] and not q.failed and q.place.state == story.state(n[0], state[0]):
                        self._ask(h, n, q.key, key, tiles, pal)
                    else:
                        h.give("place", (n, key), n, key, state, tiles, pal, n[2] if n[1] == 0 and joined.group(n[0]) else None)
                elif self.part is not None and self.post.get(self.name) == i:
                    self._foresee(h)

    def _ask(self, h, name, old, new, tiles, pal):
        h.give("change", (name, old, new), name, (old, self._state(name, old)), (new, self._state(name, new)), tiles, pal)

    def _state(self, name, key):
        shape = self.shapes[name[0]]
        grid = lambda b: np.frombuffer(b, np.uint16).reshape(shape)
        return grid(key[0]), grid(key[1]), key[2]

    def _arrived(self, kind, about, got):
        name = about[0]
        q = self.parts.get(name)
        if kind == "outlands":
            if got is None:
                self.crew[0].dead = True
            else:
                self._settle(name, *got)
            return
        if kind == "place":
            if got is None:                               # leave it to this process
                self.crew[0].dead = True
                return
            place, picture, tree, cut = got
            place.words = self.atlas.words(name[0])
            new = self.parts[name] = self._new_part(name, place)
            new.fill(picture, tree, new.planted(place.trees))
            new.stand_up(place, None, cut)
            new.key = about[1]
            new.looks[about[1]] = new.look()
            if self.part is q and q is not None:
                self.key = None                           # draw the new one from the next frame on
        elif q is not None:
            old, new = about[1:]
            if got is None:
                q.failed = True
                return
            look, to, back = got
            look["solid"] = q.move(look["solid"])
            q.looks[new] = look
            q.pieces[old, new], q.pieces[new, old] = to, back
            while len(q.looks) > 24:                      # forget the oldest
                gone = next(k for k in q.looks if k != q.key and k != new)
                del q.looks[gone]
                q.pieces = {e: v for e, v in q.pieces.items() if gone not in e}

    def _foresee(self, h):
        """Doors near Max may open and roofs near him may lift or close: have that ready before it happens."""
        q, t = self.part, self.near_me
        if t is None or q.failed or q.key != self.key_now:
            return
        me, (a, b, roof) = t.people[0], self._state(self.name, q.key)
        d = lambda y, x: abs(y - me.y) + abs(x - me.x)
        here = lambda y, x: (slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2))
        todo = []
        y0, x0 = max(0, me.y - 9), max(0, me.x - 9)
        part = a[y0 : me.y + 10, x0 : me.x + 10]
        near = {}
        for y, x in np.argwhere((part & 0x7000) != 0) + (y0, x0):
            r = int(a[y, x] & 0x7000)
            near[r] = min(near.get(r, 99), d(y, x))
        for y, x in np.ndindex(part.shape):               # the same for tents, and for houses without a roof of the game's own
            r = camp.inside(self.name[0], x + x0, y + y0) if not self.name[1] else 0
            if r:
                near[r] = min(near.get(r, 99), d(y + y0, x + x0))
        if roof:
            near[0] = 0.5
        todo += [(n, q.key, (q.key[0], q.key[1], r, q.key[3])) for r, n in near.items() if r != roof]
        before = q.key
        for i, (a1, b1) in enumerate(story.coming(self.name[0], a, b, me.x, me.y, t.a, t.b) if not self.name[1] else ()):
            after = (a1.tobytes(), b1.tobytes(), roof, q.key[3])
            todo.append((-9 + i, before, after))
            before = after
        shut = (a & 0x0C00) != 0
        seen = set()
        for y, x in sorted(map(tuple, np.argwhere(shut[y0 : me.y + 10, x0 : me.x + 10]) + (y0, x0)), key=lambda p: d(*p)):
            if (y, x) in seen:
                continue
            leaf = [(y, x)]                               # a door can be several squares
            for v, u in leaf:
                leaf += [p for p in ((v + 1, u), (v - 1, u), (v, u + 1), (v, u - 1)) if 0 <= p[0] < a.shape[0] and 0 <= p[1] < a.shape[1] and shut[p] and p not in leaf]
            seen |= set(leaf)
            a1, b1 = a.copy(), b.copy()
            for p in leaf:
                a1[p] &= 0xF3FF
                b1[p] &= 0x803F
            opened = (a1.tobytes(), b1.tobytes(), roof, q.key[3])
            todo.append((d(y, x) - 0.6, q.key, opened))
            for r in {int(v) for p in leaf for v in np.unique(a[here(*p)] & 0x7000)} | {0}:
                if r != roof:
                    todo.append((d(y, x) - 0.5, opened, (opened[0], opened[1], r, opened[3])))
        for _, old, new in sorted(todo, key=lambda v: v[0]):
            if (old, new) not in q.pieces:
                self._ask(h, self.name, old, new, self.kit[0], self.kit[1])
                return
        self._next_rooms(h)

    def _next_rooms(self, h):
        """The rooms Max can get to from here, so that they are there when he does."""
        k, t = self.name[0], self.near_me
        for r in storeys.next_to(k, self.region) if self.region is not None and k in storeys.ROOMS else ():
            n = (k, r, k)
            if r and n not in self.parts and self.crew[self.post.setdefault(n, len(self.post) % len(self.crew))] is h:
                key = (t.a.tobytes(), t.b.tobytes(), t.roof if r == self.region else 0, self.kit[1][:16].tobytes())
                self.shapes[k] = t.a.shape
                h.give("place", (n, key), n, key, (t.a, t.b, 0), self.kit[0], self.kit[1], None)
                return

    def cross(self, way):
        """The game is taking Max to the map next door: he walks the way there while it loads."""
        self.bright, self.goal = True, self.shown[0] + (way[0], 0, way[1])
        self.pace = max(1 / 12, np.abs(way).max() / 70)
        self.steps = 0
        tiles, pal, sheet, me = self.stride  # both of Max's steps, for the walk
        self.strides = [sheet.copy(), sheet.copy()]
        for f, s in enumerate(self.strides):
            t = 0x100 + me.look * 0x36 + 9 * f
            back, front, side = (sprite_pixels(tiles, 3, 3, t + k) for k in (0, 0x12, 0x24))
            for d, img in enumerate((front, side, back, side[:, ::-1])):
                s[d * 24 : d * 24 + 24, :24] = np.dstack([pal[img + me.pal * 16], (img != 0) * np.uint8(255)])

    def gliding(self):
        """Is there more than a step between where Max was and where the game has put him?"""
        return self.goal is not None and np.abs(self.goal - self.shown[0]).max() > 1.01

    def glide(self):
        way = self.goal - self.shown[0]
        far = np.abs(way).max()
        self.shown[0] = self.shown[0] + way * min(1, self.pace / max(far, 1e-6))
        self.steps += 1
        if far > 0.01 and self.steps % 8 == 1 and self.strides:
            self.t_units.set(self.strides[self.steps // 8 % 2])
        return far > self.pace

    def _people(self, town, tiles, pal):
        was = self.shown.get(0)
        sheet = np.zeros((96, 24 * 32, 4), np.uint8)
        self.shown, self.places = {}, {}
        for p in town.people:
            t = 0x100 + p.look * 0x36 + 9 * p.frame
            back, front, side = (sprite_pixels(tiles, 3, 3, t + k) for k in (0, 0x12, 0x24))
            first = t - 9 * p.frame
            if not tiles[first + 0x24 : first + 0x2D].any() and tiles[first + 0x12 : first + 0x1B].any():
                back = side = front                       # a picture made for one scene (the burning ship) has a front only; behind it lies rubbish
            room = self.region if p.slot == 0 or self.region is None else storeys.region(town.number, p.x, p.y)
            if room not in self.origins:
                continue
            at, place = self.origins[room]
            for d, img in enumerate((front, side, back, side[:, ::-1])):
                sheet[d * 24 : d * 24 + 24, p.slot * 24 : p.slot * 24 + 24] = np.dstack([pal[img + p.pal * 16], (img != 0) * np.uint8(255)])
            here = np.array([p.px / 24 + 0.5, self._height(p, place), p.py / 24 + 0.5]) + at
            if p.slot == 0 or not parked(town, p) and not place.hidden(p.x, p.y) and not any(q.at is at and self._gone(q, here[0], here[1] + 0.3, here[2]) for q in self.now):
                self.shown[p.slot], self.places[p.slot] = here, at
        self.t_units.set(sheet)
        me = town.people[0]
        if self.goal is None:
            self.stride = tiles, pal, sheet, me
        elif 0 in self.shown and was is not None:  # still on the way over
            self.goal, self.shown[0] = self.shown[0], was
            if not self.glide():
                self.shown[0], self.goal = self.goal, None
        if self.follow not in self.shown:
            self.follow = None

    def _height(self, p, place=None):
        """How high someone stands: between two squares, that much of the way from one height to the other."""
        x, y, stand = p.px / 24, p.py / 24, (place or self.place).stand
        i, j = int(np.floor(x + 1e-6)), int(np.floor(y + 1e-6))
        a, b = x - i, y - j
        if a < 1e-3 and b < 1e-3:
            return stand(i, j)
        low, high = stand(i, j), stand(i + (a > 1e-3), j + (b > 1e-3))
        return low + (high - low) * max(a, b)

    def _hud(self, town, tiles, now):
        img = window_layer(town.ram, town.vram, tiles)
        icons, _ = paint_sprites(tiles, [s for s in sprite_list(town.vram) if not 22 <= s[0] <= 53])
        img = np.where(icons != 0, icons, img)
        cram = np.frombuffer(self.rd.core.save(), "<u2", 64, self._cram()).astype(int)
        lut = np.array([0, 36, 73, 109, 146, 182, 219, 255], np.uint8)
        pal = np.dstack([lut[cram & 7], lut[cram >> 3 & 7], lut[cram >> 6 & 7]])[0]
        self.t_hud.set(np.dstack([pal[img], (img != 0) * np.uint8(255)]))

    # -- camera and drawing ----------------------------------------------------
    def glides(self):
        return False

    def rest(self):
        return self.shown.get(0, self.focus) + (0, 0.3, 0)

    def ground(self, x, z):
        best = 0.0
        for q in self.now:
            u, v, p = x - q.at[0], z - q.at[2], q.place
            j, i = int(np.floor(v)) + PAD, int(np.floor(u)) + PAD
            if 0 <= j < p.H and 0 <= i < p.W:
                high = p.ground(u, v) + float(q.at[1])
                best = max(best, high) if not self._gone(q, x, high - 0.05, z) else best
        return best

    def snap(self):
        """After a change of map: put the camera there at once."""
        self.focus = np.array(self.shown.get(0, self.focus), float)

    def draw(self, size, dt, fbo=0):
        c = np.round(self.focus)
        self.sun_proj = ortho(24, 1, 90) @ look(c + self.sun * 45, c)
        me = self.hero()
        want = 0.0
        if me is not None and self.see_in and self.hiding != "faded" and hasattr(self, "right"):
            want = 1.0 if self.behind_wall(me) or self.hiding == "bubble" and self.behind_tree(me) else 0.0
        self.gap += np.clip(want - self.gap, -dt * 5, dt * 5)
        spot = tuple(np.add(me, (0, 0.5, 0))) if me is not None else (0.0, 0.0, 0.0)
        self.p_world.use(cut=float(self.gap), hero=spot)
        self.p_sprite.use(cut=0.0, hero=spot)
        if self.water:
            for q in self.now:
                if q.wet and q.ripples:
                    q.ripples.step(dt)
                    q.t_wave.set(q.ripples.image())
        super().draw(size, dt, fbo)

    def behind_wall(self, me):
        """Does a wall, a roof or the top of a doorway stand between the camera and any part of him?"""
        if np.cos(np.radians(self.cam_yaw)) > 0.7:        # in the open doorway of a closed building he can be seen from the front
            for q in self.now:
                j, i = int(np.floor(me[2] - q.at[2])) + PAD, int(np.floor(me[0] - q.at[0])) + PAD
                if 0 <= j < q.place.H and 0 <= i < q.place.W and q.place.porch[j, i]:
                    return False
        for side, up in ((0, 0.25), (0, 0.6), (0, 1.0), (-0.35, 0.5), (0.35, 0.5)):
            at = me + self.right * side + (0, up, 0)
            way = self.eye - at
            way = way / max(way[1], 0.05) if way[1] > 0.05 else way / max(np.linalg.norm(way), 1e-6)
            for t in np.arange(0.15, 5.0, 0.12):        # nothing in a town is higher than that above his head
                x, y, z = at + way * t
                if y > 4.6 or y > self.eye[1]:
                    break
                if any(q.place.blocks(x - q.at[0], y - q.at[1], z - q.at[2]) and not self._gone(q, x, y, z) for q in self.now):
                    return True
        return False

    def behind_tree(self, me):
        """Does a tree, or another thing cut out of the picture, stand before him?"""
        toward = np.array([self.eye[0] - me[0], self.eye[2] - me[2]])
        far = max(np.linalg.norm(toward), 1e-6)
        toward, climb = toward / far, (self.eye[1] - me[1] - 0.5) / far
        side = np.array([self.right[0], self.right[2]])
        for q in self.now:
            for spots, high in ((q.trees, 1.4), ([c[0] for c in getattr(q, "cuts", [])], 0.9)):
                if len(spots):
                    at = np.asarray(spots, float).reshape(len(spots), -1)
                    d = at[:, [0, -1]] + (0 if spots is q.trees else np.array([q.at[0], q.at[2]])) - (me[0], me[2])
                    along, off = d @ toward, np.abs(d @ side)
                    if ((along > 0.2) & (along < 4) & (off < 0.8) & (0.15 + along * climb < high)).any():
                        return True
        return False

    def hero(self):
        """Walls open around this spot."""
        return self.shown.get(0)

    def draw_hidden(self, common):
        """Max's outline where a house stands between him and the camera."""
        self.draw_fires(common, True)
        self.draw_reach(common)
        if self.hiding == "bubble" and self.see_in or self.all_faded():
            return
        self.ghosts(common, [i for i, u in enumerate(self.bt.units) if u.slot == 0])
        gl.Enable(0x0BE2)

    def draw_fires(self, common, glow):
        """The flames in a hearth, or the light they throw on the floor."""
        v = []
        for q in self.now:
            for x0, y0, x1, y1, z, size, *wall in getattr(q.place, "fires", ()):
                (a, b, c), m = q.at, (x0 + x1) / 2
                uv = ((0, 0), (0, 1), (1, 1), (1, 0))
                if glow and size:                         # a torch lights the wall behind it
                    mid = y0 + (y1 - y0) * 0.45
                    lo, hi = max(mid - size, 0.02), min(mid + size, wall[0])
                    p, n = [(m - size, hi, z + .02), (m - size, lo, z + .02), (m + size, lo, z + .02), (m + size, hi, z + .02)], (0, 0, 1)
                    uv = ((0, (mid - hi) / size), (0, (mid - lo) / size), (1, (mid - lo) / size), (1, (mid - hi) / size))
                elif glow:
                    p, n = [(m - 2.6, .025, z + .02), (m - 2.6, .025, z + 2.9), (m + 2.6, .025, z + 2.9), (m + 2.6, .025, z + .02)], (0, 1, 0)
                else:
                    p, n = [(x0, y0, z + .05), (x0, y1, z + .05), (x1, y1, z + .05), (x1, y0, z + .05)], (0, 0, 1)
                v += [(p[i][0] + a, p[i][1] + b, p[i][2] + c, *n, *uv[i]) for i in (0, 1, 2, 0, 2, 3)]
                if len(wall) > 1:                         # a candle in the open: once more, crosswise
                    p = [(m + (e[2] - z - .05), e[1], z + .05 + (e[0] - m)) for e in p]
                    v += [(p[i][0] + a, p[i][1] + b, p[i][2] + c, *n, *uv[i]) for i in (0, 1, 2, 0, 2, 3)]
        if not v:
            return
        mesh = self.m_glow if glow else self.m_fire
        mesh.set(np.array(v, np.float32))
        self.p_fire.use(view_proj=common["view_proj"], sun_proj=common["sun_proj"], fade=self.fade, time=self.t, glow=1.0 if glow else 0.0)
        if glow:                                          # light is added to what lies there
            gl.DepthMask(0)
            gl.BlendFunc(0x302, 1)
        mesh.draw()
        if glow:
            gl.BlendFunc(0x302, 0x303)
            gl.DepthMask(1)

    def draw_water(self, common):
        for q in self.now:
            if q.wet:
                self.p_ripple.use(**common, bed=2, wave=3, cells=(q.place.W * CELL, q.place.H * CELL), pool=q.pool)
                self._lid(self.p_ripple, q)           # a room shown below or beside the map has none of its water
                q.t_bed.bind(2)
                q.t_wave.bind(3)
                q.m_water.draw()

    def tree_mesh(self, right, q):
        one = np.array(self.billboard(np.zeros(3), right, *self.tree_size, self.tree_uv), np.float32)
        trees = q.trees
        if q.lids and len(trees):                         # none where a room is shown
            if getattr(q, "left", (None,) * 3)[:2] != (q.over[0], id(trees)):
                q.left = q.over[0], id(trees), trees[[not self._gone(q, x, y + 0.3, z - 0.2) for x, y, z in trees]]
            trees = q.left[2]
        out = np.tile(one, (len(trees), 1))
        out[:, :3] += np.repeat(trees, 6, 0)
        return out

    @staticmethod
    def _lid(program, q):
        program.use(lids=q.lids, lid=q.lid, over=4)
        if q.lids:
            q.over[1].bind(4)

    def cast(self, sun_right):
        for q in self.now:
            self._lid(self.p_shadow, q)
            q.m_world.draw()
        self.p_shadow.use(cut=1.0)
        for q in self.now:
            self._lid(self.p_shadow, q)
            if not q.lit:
                q.m_sun_trees.set(self.tree_mesh(sun_right, q))
                if hasattr(q, "m_sun_cuts") and q.cuts:
                    q.m_sun_cuts.set(q.cut_mesh(self.billboard, sun_right))
                q.lit = True
            q.t_tree.bind(0)
            q.m_sun_trees.draw()
            if hasattr(q, "m_sun_cuts") and q.cuts:
                q.t_cuts.bind(0)
                q.m_sun_cuts.draw()
        self.p_shadow.use(lids=0.0)

    def scenery(self, common):
        for q in self.now:
            q.t_map.bind(0)
            self.p_world.use(**common, water_on=1.0 if self.water else 0.0, sea_x=q.sea_x, floor_y=q.floor_y,
                             sunny=float(getattr(q.place, "site", 0) in (-story.SEA, icesteps.NUMBER)))       # the wide bed of the lake lies in the sun, unlike a pit; so does the ice
            self._lid(self.p_world, q)
            q.m_world.draw()
            if q.lids:
                self.p_world.use(lids=0.0)
                q.m_bank.draw()
        self.p_sprite.use(**common, tint=(1, 1, 1, 1), cut=float(self.gap) if self.hiding == "bubble" else 0.0)
        for q in self.now:
            q.t_tree.bind(0)
            q.m_trees.set(self.tree_mesh(self.right, q))
            q.m_trees.draw()
            if hasattr(q, "m_cuts") and q.cuts:
                q.m_cuts.set(q.cut_mesh(self.billboard, self.right))
                q.t_cuts.bind(0)
                q.m_cuts.draw()
        self.draw_fires(common, False)
