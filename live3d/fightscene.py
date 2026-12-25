"""The fight close-ups on a stage: standing walls that meet a level floor, and fighters that stand on it and cast shadows.

Every fighter, weapon, spell and wall is what the console is showing now, taken from memory by fightlayers. A backdrop is a
painting with its ground drawn in perspective. Only the part above the ground is used, standing up, each column of it as
far away as the place where it meets the ground says. The floor in front is made up: one of the game's own floor pictures,
laid out evenly, in the colours of the painted ground (see make_stages.py). The camera is fixed.
"""
from pathlib import Path
import numpy as np
import gl
from fightlayers import ROWS, TOP, kind, paint, read
from scene import COMMON, SHADE, VS, Scene, look, ortho, perspective, unit
from sf1state import L

FOCAL = 308.0                    # of the painter's eye: 224 rows are 40 degrees high
VIEW, AIM = 32.0, 110           # the camera's angle, and the row of the original picture it looks at
FOE = 10.0                       # how far away the enemy stands
STAGES = Path(__file__).resolve().parent / "stages.npz"
if not STAGES.exists():          # made once from the game's own pictures
    import make_stages
    make_stages.make()
STAGES = np.load(STAGES)
SKY = (25,)                      # nothing but clouds: a fight in the air
EYE = 60.0                       # the row of the backdrop at the height of the painter's eye
HIGH = (88 - EYE) / FOCAL * FOE  # that height; the enemy's feet are on row 88
FAR, SIZE, MID = 74.0, 1.45, 4  # the row where the walls' foot goes, how much larger the painting is, how far it moves right
SQUARE = 1.7                     # the size of a floor tile
SOFT = (0, 1, 2, 3, 4, 5, 6, 7, 15, 17, 18, 22, 24)       # no shade along the foot of these: hills, waves
SEA = (15, 22)
WIDE, SIDE = 384, 64             # the cards reach past the screen's edges, so that a fighter can slide in

FS_STAGE = COMMON + SHADE + """
in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D art, tile; uniform float wet; uniform vec3 flash;
vec3 floor_(vec2 q){ return texelFetch(tile, ivec2(floor(fract(q)*24.0)), 0).rgb; }
void main(){
  if(N.x>0.5){ o=vec4(0,0,0,0.55*T.x*T.x); return; }             // the shade where a wall meets the floor
  if(N.y>0.5){
    vec2 q=T; if(wet>0.5) q+=vec2(sin(q.y*2.1+time*1.1)*0.10+time*0.05, sin(q.x*1.7+time*1.4)*0.08);
    vec2 a=dFdx(q), b=dFdy(q); vec3 c=vec3(0);
    for(int i=0;i<4;i++) for(int j=0;j<6;j++) c+=floor_(q+a*((float(i)+0.5)/4.0-0.5)+b*((float(j)+0.5)/6.0-0.5));
    o=vec4(c/24.0*mix(1.0,0.40+0.60*sunlight(S,0.2),lit)+flash*0.35,1); return; }
  float y=mod(abs(T.y),190.0); if(y>95.0) y=190.0-y;              // past its top the painting goes on mirrored: only ever sky
  o=vec4(texelFetch(art, ivec2(int(floor(mod(T.x,256.0))), int(clamp(y,0.0,95.0))), 0).rgb+flash*0.35,1); }"""
FS_CARD = COMMON + SHADE + """
in vec3 P,N; in vec2 T; in vec4 S; out vec4 o; uniform sampler2D art; uniform float glow;
void main(){ vec4 c=texture(art,T); if(c.a<0.5) discard;
  if(N.x>0.5){                    // the thickness behind the front: the colour just inside the black outline, in shade
    vec2 e=1.0/vec2(384.0,224.0);
    for(int i=0;i<8;i++){ vec4 n=texture(art,T+e*vec2[8](vec2(1,0),vec2(-1,0),vec2(0,1),vec2(0,-1),vec2(2,0),vec2(-2,0),vec2(0,2),vec2(0,-2))[i]);
      if(n.a>0.5 && dot(n.rgb,vec3(1))>dot(c.rgb,vec3(1))) c=n; }
    c.rgb*=mix(1.0,0.38,lit); }
  o=vec4(c.rgb,1); }"""


class NoUnits:
    units, cursor_visible = [], False


def touching(sprites):
    """Boxes round the sprites that touch each other: one picture made of several pieces must not be pulled apart."""
    boxes = []
    for _, x, y, w, h, _, p in sprites:
        if not p.any():
            continue
        new = [max(x, 0), max(y, 0), min(x + w, WIDE), min(y + h, 224)]
        if new[0] >= new[2] or new[1] >= new[3]:
            continue
        again = True
        while again:
            again = False
            for b in boxes:
                if b[0] <= new[2] and new[0] <= b[2] and b[1] <= new[3] and new[1] <= b[3]:
                    boxes.remove(b)
                    new = [min(b[0], new[0]), min(b[1], new[1]), max(b[2], new[2]), max(b[3], new[3])]
                    again = True
                    break
        boxes.append(new)
    return boxes


class FightScene(Scene):
    fixed_camera, flashing, solid, shape = True, True, True, 4 / 3

    def __init__(self, reader):
        super().__init__(reader)
        self.p_stage, self.p_card = gl.program(VS, FS_STAGE), gl.program(VS, FS_CARD)
        self.t_back, self.t_tile, self.cards, self.mark = gl.Texture(), gl.Texture(), {}, {}
        self.m_stage, self.bt, self.f, self.number = gl.Mesh((3, 3, 2)), NoUnits(), None, None
        self.built, self.sky = None, False
        self.sun = unit((-0.55, 0.78, -0.42))  # from behind, so that the shadows fall towards us
        self.cam_yaw = 0.0

    # -- what the game says ------------------------------------------------------
    def backdrop(self, ram):
        """GetTerrainBackgrounds for the square of the enemy, or of the ally when there is none."""
        rd, w = self.rd, lambda k: rd._w(L[k])
        who = w("BATTLESCENE_ENEMY")
        if who == 0xFFFF:
            who = w("BATTLESCENE_ALLY")
        a = (L["COMBATANT_DATA"] & 0xFFFF) + (who & 31) * 16
        x, y = int(ram[a + 1]), int(ram[a + 2])
        here = int(ram[(L["TERRAIN_DATA"] & 0xFFFF) + y * w("MAP_WIDTH") + x])
        near = rd.rom[0x269FE + 4 * here + 2]
        return None if near == 0xFF else near & 0x7F      # the top bit asks for the chapter's own sky behind it

    def begin(self, ram):
        """The game picks the backdrop once, when the fight starts."""
        self.number, self.mark = self.backdrop(ram), {}

    def update(self, ram):
        """One frame of the fight; False while the screen is not set up as a fight."""
        f = read(self.rd.core, ram)
        if f is None:
            return False
        self.f = f
        self.fade = 1.0
        return True

    # -- the stage ---------------------------------------------------------------
    def build(self, number):
        """The walls, the floor and the shade between them. The painter's eye is at (0, high, 0) and looks along -z."""
        self.row0, self.high = EYE, HIGH
        self.friend = FOCAL * HIGH / (116 - EYE)
        self.sky = number in SKY or f"foot{number}" not in STAGES
        out = []
        def quad(p, n, t):
            out.extend((*p[i], *n, *t[i]) for i in (0, 1, 2, 0, 2, 3))
        if self.sky:
            x, y, z = 420 / FOCAL * 30, 300 / FOCAL * 30, -30.0
            k = FOCAL / 30 / 1.9
            quad([(-x, HIGH + y, z), (-x, HIGH - y, z), (x, HIGH - y, z), (x, HIGH + y, z)], (0, 0, 1),
                 [(128 + a * x * k, 50 - b * y * k) for a, b in ((-1, 1), (-1, -1), (1, -1), (1, 1))])
        else:
            foot = STAGES[f"foot{number}"]
            main = np.percentile(foot, 30)
            foot = np.clip(foot, main - 4, main + 10)
            row = lambda v: FAR + SIZE * (v - main)
            depth, eye = FOCAL * HIGH / (FAR - EYE), self.stand()
            top = 0.0 - (row(-70.0) - FAR) / FOCAL * depth
            def spot(x, v):
                """Where a column of the painting stands: it hangs in front of the camera, and is pushed away or pulled
                closer along the line of sight until its foot is on the floor. So the painting stays whole."""
                t = eye[1] / (eye[1] + (row(v) - FAR) / FOCAL * depth)
                return eye[0] + t * ((MID + SIZE * (x - 128)) / FOCAL * depth - eye[0]), eye[2] + t * (-depth - eye[2]), eye[1] + t * (top - eye[1])
            for x in range(-256, 512):
                a, b = foot[x % 256], foot[(x + 1) % 256]
                (xa, za, ya), (xb, zb, yb) = spot(x, a), spot(x + 1, b)
                quad([(xa, ya, za), (xa, 0, za), (xb, 0, zb), (xb, yb, zb)], (0, 0, 1), [(x + .01, -70), (x + .01, a), (x + .99, b), (x + .99, -70)])
            w, near, far = 160.0, 3.0, -200.0
            quad([(-w, 0, far), (-w, 0, near), (w, 0, near), (w, 0, far)], (0, 1, 0), [(a / SQUARE, b / SQUARE) for a, b in ((-w, far), (-w, near), (w, near), (w, far))])
            if number not in SOFT:
                for x in range(-256, 512):
                    (xa, za, _), (xb, zb, _) = spot(x, foot[x % 256]), spot(x + 1, foot[(x + 1) % 256])
                    quad([(xa, .01, za), (xa, .01, za + 1.3), (xb, .01, zb + 1.3), (xb, .01, zb)], (1, 0, 0), [(1, 0), (0, 0), (0, 0), (1, 0)])
        self.m_stage.set(np.array(out, np.float32))
        mid = np.array([0, self.high, -(FOE + self.friend) / 2])
        self.sun_proj = ortho(7.5, 1, 40) @ look(mid + self.sun * 18, mid)

    def at(self, x, y, z):
        """The point at a distance z that the painter sees at a place on the console's screen."""
        return np.array([(x - 128) / FOCAL * z, self.high - (y - TOP - self.row0) / FOCAL * z, -z])

    def card(self, name, img, z, thick=0, gap=0.0, groups=()):
        """A piece of the picture standing at a distance; `thick` more copies behind it give it a body."""
        if name not in self.cards:
            self.cards[name] = gl.Texture(), gl.Mesh((3, 3, 2))
        tex, mesh = self.cards[name]
        if not img.any():
            return None
        key = (img.tobytes(), self.f.pal.tobytes())
        if self.mark.get(name) != key:
            self.mark[name] = key
            tex.set(np.dstack([self.f.pal[img], (img != 0) * np.uint8(255)]))
        out = []
        if callable(z):              # spells: each group of touching sprites is as far away as the fighter it is near
            for x0, y0, x1, y1 in groups:
                d = z(x1 - SIDE)
                q = [(*self.at(x - SIDE, y, d), 0, 0, 1, x / WIDE, y / 224) for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))]
                out += [q[0], q[1], q[2], q[0], q[2], q[3]]
            mesh.set(out)
            return tex, mesh
        a, b = self.at(-SIDE, 0, z), self.at(WIDE - SIDE, 224, z)
        for k in range(thick if self.solid else 0, -1, -1):
            d, n = a[2] - k * gap, (1.0 if k else 0.0, 0, 1)
            p = [(a[0], a[1], d, *n, 0, 0), (a[0], b[1], d, *n, 0, 1), (b[0], b[1], d, *n, 1, 1), (b[0], a[1], d, *n, 1, 0)]
            out += [p[0], p[1], p[2], p[0], p[2], p[3]]
        mesh.set(out)
        return tex, mesh

    def pieces(self):
        f = self.f
        group = {k: [] for k in ("ally", "block", "front", "behind", "window")}
        first_ally = None
        for i, s in enumerate(f.sprites):
            k = kind(s[5] & 0x7FF)
            s = (s[0], s[1] + SIDE) + s[2:]
            if k in ("ally", "weapon"):
                first_ally = i if first_ally is None else first_ally
                group["ally"].append(s)
            elif k == "block":
                group["block"].append(s)
            elif k in ("spell", "sign"):
                group["front" if first_ally is None or k == "sign" else "behind"].append(s)
            else:
                group["window"].append(s)
        img = {k: paint(v, WIDE) for k, v in group.items()}
        enemy = np.zeros((224, WIDE), np.uint8)
        enemy[:, SIDE : SIDE + 256] = f.b
        zf, za = FOE, self.friend
        solid = [self.card("enemy", enemy, zf, 4, zf * 0.0022), self.card("block", img["block"], za * 1.045, 10, za * 0.012),
                 self.card("ally", img["ally"], za, 4, za * 0.0022)]
        lean = lambda near, far: lambda x: near + (far - near) * float(np.clip((130 - x) / 40, 0, 1))
        glow = [self.card("behind", img["behind"], lean(za * 1.035, zf * 0.97), groups=touching(group["behind"])), self.card("front", img["front"], lean(za * 0.97, zf * 0.97), groups=touching(group["front"]))]
        hud = np.where(f.a_back, 0, f.a)
        top = img["window"][:, SIDE : SIDE + 256]
        return [c for c in solid if c], [c for c in glow if c], (hud, top)

    def stand(self):
        """Where the camera is: a little to the left of the painter's eye and above it."""
        z = (FOE + self.friend) / 2
        return np.array([-0.16 * z, self.high + 0.10 * z, 0.02 * z])

    def view(self, aspect):
        z = (FOE + self.friend) / 2
        mid = np.array([0.0, self.high - (AIM - TOP - self.row0) / FOCAL * z, -z])
        self.eye = self.stand()
        self.right, self.ahead = np.array([1.0, 0, 0]), unit(mid - self.eye)
        self.vp = perspective(VIEW, aspect, 0.2, 400) @ look(self.eye, mid)

    def draw(self, size, dt, fbo=0):
        w, h = size
        self.t += dt
        f = self.f
        number = self.number
        if self.built != number:
            self.build(number)
            self.built = number
        self.view(w / h)
        E, D = gl.Enable, gl.Disable
        back = np.roll(np.where(f.a_back, f.a, 0), (-f.drop, -f.slide), (0, 1))[TOP : TOP + ROWS]
        self.t_back.set(f.pal[back])
        if not self.sky:
            self.t_tile.set(f.pal[STAGES[f"tile{number}"]])
        solid, glow, hud = self.pieces()
        D(0x0BE2)
        E(0x0B71)
        gl.DepthMask(1)
        gl.BindFramebuffer(0x8D40, self.shadow.fbo)
        gl.Viewport(0, 0, self.shadow.n, self.shadow.n)
        gl.Clear(0x100)
        self.p_shadow.use(view_proj=self.sun_proj, sun_proj=self.sun_proj, art=0, cut=1.0)
        for tex, mesh in solid:
            tex.bind(0)
            mesh.draw()
        gl.BindFramebuffer(0x8D40, fbo)
        gl.Viewport(0, 0, w, h)
        gl.ClearColor(0, 0, 0, 1)
        gl.Clear(0x4100)
        if f.shown and self.fade:
            common = dict(view_proj=self.vp, sun_proj=self.sun_proj, sun=self.sun, eye=self.eye, lit=1.0 if self.light else 0.0, time=self.t, art=0, shadow=1)
            self.shadow.bind(1)
            self.t_back.bind(0)
            if not self.sky:
                self.t_tile.bind(2)
            jolt = np.eye(4)                 # the game slides and shakes the backdrop
            jolt[0, 3], jolt[1, 3] = 2 * SIZE * f.slide / (224 * w / h), -2 * SIZE * f.drop / 224
            self.p_stage.use(**{**common, "view_proj": jolt @ self.vp}, tile=2, flash=tuple(f.pal[0] / 255 * self.flashing), wet=1.0 if self.water and number in SEA else 0.0)
            E(0x0BE2)
            gl.BlendFunc(0x302, 0x303)
            self.m_stage.draw()
            D(0x0BE2)
            gl.Clear(0x100)              # a jolt may push a fighter's feet a little below the ground: never cut them off
            self.p_card.use(**common, glow=0.0)
            for tex, mesh in solid:
                tex.bind(0)
                mesh.draw()
            self.windows(hud[0], size)
            self.p_card.use()
            for tex, mesh in glow:           # spells pass in front of the status windows, but not of the message
                tex.bind(0)
                mesh.draw()
            self.windows(hud[1], size)

    def windows(self, img, size):
        if img.any():
            gl.Disable(0x0B71)
            gl.Enable(0x0BE2)
            gl.BlendFunc(0x302, 0x303)
            self.t_hud.set(np.dstack([self.f.pal[img], (img != 0) * np.uint8(255)]))
            self.overlay(self.t_hud, size, self.shape)
            gl.Disable(0x0BE2)
            gl.Enable(0x0B71)
