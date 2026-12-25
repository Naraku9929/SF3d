"""Just enough OpenGL 3.3, straight from the graphics driver (no extra packages)."""
import ctypes as C
import numpy as np

_dll = C.WinDLL("opengl32")
_dll.wglGetProcAddress.restype = C.c_void_p
_dll.wglGetProcAddress.argtypes = [C.c_char_p]
u, i, f, p, sz = C.c_uint, C.c_int, C.c_float, C.c_void_p, C.c_ssize_t
_SIG = dict(
    Finish=(None,), Enable=(None, u), Disable=(None, u), Clear=(None, u), ClearColor=(None, f, f, f, f), Viewport=(None, i, i, i, i),
    BlendFunc=(None, u, u), DepthMask=(None, C.c_ubyte), DepthFunc=(None, u), GetError=(u,), PolygonOffset=(None, f, f), CullFace=(None, u),
    GenTextures=(None, i, p), BindTexture=(None, u, u), TexImage2D=(None, u, i, i, i, i, i, u, u, p),
    TexSubImage2D=(None, u, i, i, i, i, i, u, u, p), TexParameteri=(None, u, u, i), TexParameterf=(None, u, u, f), PixelStorei=(None, u, i),
    DrawArrays=(None, u, i, i), ReadPixels=(None, i, i, i, i, u, u, p), GetString=(C.c_char_p, u),
    DrawBuffer=(None, u), ReadBuffer=(None, u),
    ActiveTexture=(None, u), GenerateMipmap=(None, u), CreateShader=(u, u), ShaderSource=(None, u, i, p, p), CompileShader=(None, u),
    GetShaderiv=(None, u, u, p), GetShaderInfoLog=(None, u, i, p, p), CreateProgram=(u,), AttachShader=(None, u, u), LinkProgram=(None, u),
    GetProgramiv=(None, u, u, p), GetProgramInfoLog=(None, u, i, p, p), UseProgram=(None, u), GetUniformLocation=(i, u, C.c_char_p),
    Uniform1i=(None, i, i), Uniform1f=(None, i, f), Uniform2f=(None, i, f, f), Uniform3f=(None, i, f, f, f), Uniform4f=(None, i, f, f, f, f),
    UniformMatrix4fv=(None, i, i, C.c_ubyte, p), GenVertexArrays=(None, i, p), BindVertexArray=(None, u), GenBuffers=(None, i, p),
    BindBuffer=(None, u, u), BufferData=(None, u, sz, p, u), EnableVertexAttribArray=(None, u),
    VertexAttribPointer=(None, u, i, u, C.c_ubyte, i, p), GenFramebuffers=(None, i, p), BindFramebuffer=(None, u, u),
    FramebufferTexture2D=(None, u, u, u, u, i), CheckFramebufferStatus=(u, u), BlitFramebuffer=(None, i, i, i, i, i, i, i, i, u, u),
    GenRenderbuffers=(None, i, p), BindRenderbuffer=(None, u, u), RenderbufferStorageMultisample=(None, u, i, u, i, i),
    FramebufferRenderbuffer=(None, u, u, u, u), DeleteTextures=(None, i, p), DeleteBuffers=(None, i, p), DeleteVertexArrays=(None, i, p),
)


def load():
    """Call once a GL context exists."""
    for name, (res, *args) in _SIG.items():
        addr = _dll.wglGetProcAddress(b"gl" + name.encode())
        proto = C.WINFUNCTYPE(res, *args)
        globals()[name] = proto(addr) if addr and addr > 3 else proto(("gl" + name, _dll))


def gen(fn):
    n = u()
    fn(1, C.byref(n))
    return n.value


def program(vs, fs):
    pr = CreateProgram()
    for kind, src in ((0x8B31, vs), (0x8B30, fs)):
        s = CreateShader(kind)
        raw = C.c_char_p(("#version 330 core\n" + src).encode())
        ShaderSource(s, 1, C.byref(raw), None)
        CompileShader(s)
        ok = i()
        GetShaderiv(s, 0x8B81, C.byref(ok))
        if not ok.value:
            log = C.create_string_buffer(4096)
            GetShaderInfoLog(s, 4096, None, log)
            raise RuntimeError(log.value.decode())
        AttachShader(pr, s)
    LinkProgram(pr)
    ok = i()
    GetProgramiv(pr, 0x8B82, C.byref(ok))
    if not ok.value:
        log = C.create_string_buffer(4096)
        GetProgramInfoLog(pr, 4096, None, log)
        raise RuntimeError(log.value.decode())
    return Program(pr)


class Program:
    def __init__(self, n):
        self.n, self.loc = n, {}

    def use(self, **vals):
        UseProgram(self.n)
        for k, v in vals.items():
            if k not in self.loc:
                self.loc[k] = GetUniformLocation(self.n, k.encode())
            at = self.loc[k]
            if isinstance(v, np.ndarray) and v.shape == (4, 4):
                m = np.asarray(v, np.float32)
                UniformMatrix4fv(at, 1, 1, m.ctypes.data)  # row-major in, transposed by GL
            elif isinstance(v, (bool, int, np.integer)):
                Uniform1i(at, int(v))
            elif isinstance(v, (float, np.floating)):
                Uniform1f(at, float(v))
            else:
                (None, None, Uniform2f, Uniform3f, Uniform4f)[len(v)](at, *map(float, v))


class Mesh:
    """Interleaved float vertices; sizes such as (3, 3, 2) for position, normal, uv."""

    def __init__(self, sizes, data=None):
        self.stride = sum(sizes)
        self.vao, self.vbo, self.n = gen(GenVertexArrays), gen(GenBuffers), 0
        BindVertexArray(self.vao)
        BindBuffer(0x8892, self.vbo)
        off = 0
        for k, s in enumerate(sizes):
            EnableVertexAttribArray(k)
            VertexAttribPointer(k, s, 0x1406, 0, self.stride * 4, off * 4)
            off += s
        if data is not None:
            self.set(data)

    def set(self, data):
        a = np.ascontiguousarray(data, np.float32)
        self.n = a.size // self.stride
        BindBuffer(0x8892, self.vbo)
        BufferData(0x8892, a.nbytes, a.ctypes.data, 0x88E8)

    def free(self):
        DeleteBuffers(1, C.byref(u(self.vbo)))
        DeleteVertexArrays(1, C.byref(u(self.vao)))

    def draw(self):
        if self.n:
            BindVertexArray(self.vao)
            DrawArrays(4, 0, self.n)


class Texture:
    def __init__(self, smooth=False, mip=False):
        self.id, self.size, self.mip = gen(GenTextures), None, mip
        BindTexture(0xDE1, self.id)
        TexParameteri(0xDE1, 0x2800, 0x2601 if smooth else 0x2600)
        TexParameteri(0xDE1, 0x2801, 0x2703 if mip else (0x2601 if smooth else 0x2600))
        TexParameteri(0xDE1, 0x2802, 0x812F)
        TexParameteri(0xDE1, 0x2803, 0x812F)
        if mip:
            TexParameterf(0xDE1, 0x84FE, 8.0)  # anisotropic
            TexParameteri(0xDE1, 0x813D, 3)    # keep 24-px squares from bleeding together

    def set(self, img):
        a = np.ascontiguousarray(img, np.uint8)
        h, w, ch = a.shape
        fmt = {1: 0x1903, 3: 0x1907, 4: 0x1908}[ch]
        BindTexture(0xDE1, self.id)
        PixelStorei(0x0CF5, 1)
        if self.size == (w, h, ch):
            TexSubImage2D(0xDE1, 0, 0, 0, w, h, fmt, 0x1401, a.ctypes.data)
        else:
            TexImage2D(0xDE1, 0, {1: 0x8229, 3: 0x8051, 4: 0x8058}[ch], w, h, 0, fmt, 0x1401, a.ctypes.data)
            self.size = (w, h, ch)
        if self.mip:
            GenerateMipmap(0xDE1)

    def free(self):
        DeleteTextures(1, C.byref(u(self.id)))

    def patch(self, pieces):
        """Changes parts of the picture: [(x, y, pixels)]."""
        BindTexture(0xDE1, self.id)
        PixelStorei(0x0CF5, 1)
        for x, y, img in pieces:
            a = np.ascontiguousarray(img, np.uint8)
            TexSubImage2D(0xDE1, 0, x, y, a.shape[1], a.shape[0], {1: 0x1903, 3: 0x1907, 4: 0x1908}[a.shape[2]], 0x1401, a.ctypes.data)
        if self.mip and pieces:
            GenerateMipmap(0xDE1)

    def bind(self, unit):
        ActiveTexture(0x84C0 + unit)
        BindTexture(0xDE1, self.id)


class Shadow:
    def __init__(self, n=2048):
        self.n, self.tex, self.fbo = n, gen(GenTextures), gen(GenFramebuffers)
        BindTexture(0xDE1, self.tex)
        TexImage2D(0xDE1, 0, 0x81A6, n, n, 0, 0x1902, 0x1406, None)
        for k, v in ((0x2800, 0x2601), (0x2801, 0x2601), (0x2802, 0x812F), (0x2803, 0x812F), (0x884C, 0x884E)):
            TexParameteri(0xDE1, k, v)
        BindFramebuffer(0x8D40, self.fbo)
        FramebufferTexture2D(0x8D40, 0x8D00, 0xDE1, self.tex, 0)
        DrawBuffer(0)
        ReadBuffer(0)
        assert CheckFramebufferStatus(0x8D40) == 0x8CD5
        BindFramebuffer(0x8D40, 0)

    def bind(self, unit):
        ActiveTexture(0x84C0 + unit)
        BindTexture(0xDE1, self.tex)


def read_pixels(w, h):
    a = np.empty((h, w, 3), np.uint8)
    PixelStorei(0x0D05, 1)
    ReadPixels(0, 0, w, h, 0x1907, 0x1401, a.ctypes.data)
    return a[::-1]
