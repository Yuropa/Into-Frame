#!/usr/bin/env python3
"""Run Unity's Ripples.compute here, as GLSL on Mesa's software GL (no GPU, no Unity), and
compare it with the exact solution for waves made by a blow on still water.

    ~/miniconda3/envs/frame/bin/python scripts/test-ripples.py
    ~/miniconda3/envs/frame/bin/python scripts/test-ripples.py --picture out.png [scene]

--picture draws a thrown rock's rings on a scene's river with the real water shader
(docs/viewer/water.glsl), without and with the ripples.
"""
import os, re, sys
from pathlib import Path
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import ctypes
import numpy as np
from OpenGL import EGL, GL
from scipy.special import j0

SRC = Path(__file__).resolve().parent.parent / "Into Frame/Assets/Simulation Client/Resources/IntoFramePhysics/Ripples.compute"
UNITS = {"_In": 0, "_Out": 1, "_Static": 2}


def glsl(kernel):
    s = re.sub(r"#pragma kernel.*", "", SRC.read_text())
    s = re.sub(r"(?m)^Texture2D<float4>\s+(\w+);", lambda m: f"layout(rgba32f, binding={UNITS[m[1]]}) readonly uniform image2D {m[1]};", s)
    s = re.sub(r"(?m)^RWTexture2D<float4>\s+(\w+);", lambda m: f"layout(rgba32f, binding={UNITS[m[1]]}) writeonly uniform image2D {m[1]};", s)
    s = re.sub(r"(?m)^(int2|int|float4|float)(\s+_\w+(\[\w+\])?;)", r"uniform \1\2", s)
    s = re.sub(r"_Out\[p\] = (.*?);", r"imageStore(_Out, p, \1);", s)
    out, i = "", 0                                        # _In[..] -> imageLoad(_In, ..)
    for m in re.finditer(r"(_In|_Static)\[", s):
        if m.start() < i: continue
        d, j = 1, m.end()
        while d: d += {"[": 1, "]": -1}.get(s[j], 0); j += 1
        out += s[i:m.start()] + f"imageLoad({m[1]}, {s[m.end():j - 1]})"; i = j
    s = out + s[i:]
    parts = re.split(r"\[numthreads\(8, 8, 1\)\]\s*", s)
    body = next(p for p in parts[1:] if p.startswith(f"void {kernel}("))
    body = re.sub(r"void \w+\(uint3 id : SV_DispatchThreadID\)\s*\{", "void main() { uvec3 id = gl_GlobalInvocationID;", body, count=1)
    t = "\n".join(f"#define {a} {b}" for a, b in dict(float2="vec2", float4="vec4", int2="ivec2").items())
    return f"#version 430\n{t}\nlayout(local_size_x=8, local_size_y=8) in;\n{parts[0]}\n{body}"


def context():
    dpy = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY); EGL.eglInitialize(dpy, None, None)
    cfg, c = EGL.EGLConfig(), EGL.EGLint()
    EGL.eglChooseConfig(dpy, (EGL.EGLint * 3)(EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT, EGL.EGL_NONE), ctypes.pointer(cfg), 1, ctypes.pointer(c))
    EGL.eglBindAPI(EGL.EGL_OPENGL_API)
    ctx = EGL.eglCreateContext(dpy, cfg, EGL.EGL_NO_CONTEXT, (EGL.EGLint * 7)(EGL.EGL_CONTEXT_MAJOR_VERSION, 4, EGL.EGL_CONTEXT_MINOR_VERSION, 3, EGL.EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL.EGL_NONE))
    EGL.eglMakeCurrent(dpy, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, ctx)


class Sim:
    def __init__(self, n, dx, depth=3.3, current=(0, 0)):
        self.n, self.dx, self.depth, self.current, self.origin = n, dx, depth, current, np.array([-n * dx / 2] * 2)
        self.p = {}
        for k in ("Force", "Butterfly", "Evolve", "Surface"):
            h = GL.glCreateShader(GL.GL_COMPUTE_SHADER); GL.glShaderSource(h, glsl(k)); GL.glCompileShader(h)
            if not GL.glGetShaderiv(h, GL.GL_COMPILE_STATUS): sys.exit(f"{k}: " + GL.glGetShaderInfoLog(h).decode())
            self.p[k] = GL.glCreateProgram(); GL.glAttachShader(self.p[k], h); GL.glLinkProgram(self.p[k])
        self.a, self.b, self.s, self.bed = self.tex(n), self.tex(n), self.tex(n), self.tex(1, -10.0)

    def tex(self, n, v=0.0):
        t = GL.glGenTextures(1); GL.glBindTexture(GL.GL_TEXTURE_2D, t)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA32F, n, n, 0, GL.GL_RGBA, GL.GL_FLOAT, np.full((n, n, 4), v, np.float32))
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        return t

    def run(self, k, src, dst, **u):
        p = self.p[k]; GL.glUseProgram(p); loc = lambda n: GL.glGetUniformLocation(p, n)
        for t, unit in ((src, 0), (dst, 1), (self.bed, 2)):
            GL.glBindImageTexture(unit, t, 0, False, 0, GL.GL_READ_WRITE, GL.GL_RGBA32F)
        GL.glUniform1i(loc("_N"), self.n); GL.glUniform1f(loc("_Dx"), self.dx)
        GL.glUniform4f(loc("_Origin"), *self.origin, *self.current); GL.glUniform4f(loc("_Water"), self.depth, 9.81, 7.3e-5, 1e-6)
        GL.glUniform4f(loc("_Grid"), -500, -500, 1e-3, 1); GL.glUniform1f(loc("_Level"), 0)
        for n, v in u.items():
            if isinstance(v, float): GL.glUniform1f(loc(n), v)
            elif isinstance(v, int): GL.glUniform1i(loc(n), v)
            elif n == "_Shift": GL.glUniform2i(loc(n), *v)
            elif len(v): GL.glUniform4fv(loc(n), len(v), np.array(v, np.float32))
        GL.glDispatchCompute(self.n // 8, self.n // 8, 1); GL.glMemoryBarrier(GL.GL_ALL_BARRIER_BITS)

    def step(self, dt, presses=(), shift=(0, 0)):
        self.origin = self.origin + np.array(shift) * self.dx
        self.run("Force", self.a, self.b, _Dt=dt, _Shift=shift, _Presses=len(presses), _Press=list(presses)); self.a, self.b = self.b, self.a
        for sign in (-1.0, 1.0):
            for axis in (0, 1):
                h = 1
                while h < self.n: self.run("Butterfly", self.a, self.b, _Half=h, _Axis=axis, _Sign=sign); self.a, self.b = self.b, self.a; h *= 2
            if sign < 0: self.run("Evolve", self.a, self.b, _Dt=dt); self.a, self.b = self.b, self.a
        self.run("Surface", self.a, self.s)

    def surface(self):
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.s)
        return np.frombuffer(GL.glGetTexImage(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, GL.GL_FLOAT), np.float32).reshape(self.n, self.n, 4)


def exact(r, t, J, R, depth):
    """eta(r, t) after a Gaussian impulse J of radius R at t = 0 (Hankel integral)."""
    k = np.linspace(1e-4, 12 / R, 40000); lift = k * np.tanh(k * depth); w = np.sqrt(lift * (9.81 + 7.3e-5 * k * k))
    f = -J / (1000 * np.pi * R * R) * R * R / 2 * np.exp(-(k * R / 2) ** 2) * np.sin(w * t) * lift / w * k * np.exp(-2e-6 * k * k * t)
    return np.trapezoid(f * j0(np.outer(r, k)), k, axis=1)


CAVITY = 0.5   # IFBuoyancy.cs: how fast a press widens with depth (the hole behind a fast body stays open)
NEST_R = 0.4     # WaterRipples.cs: what is wider than this goes to the wide patch, the rest to the fine one

FRAME = """#version 430
in vec2 q; out vec4 col;
uniform sampler2D photo, cone, fine, wide; uniform vec4 rect, at; uniform vec3 cam, fwd; uniform float fov, aspect, tt, on, level;
vec3 lin(vec3 c) { return pow(c, vec3(2.2)); }
vec3 water_tex(vec2 uv, float bias) {
    vec3 c = lin(texture(photo, uv, bias).rgb);
    vec2 p = (uv - rect.xy) / (rect.zw - rect.xy);
    if (bias < 0.5 && all(greaterThan(p, vec2(0.0))) && all(lessThan(p, vec2(1.0)))) c = lin(texture(cone, p, bias).rgb);
    return c;
}
vec3 patchAt(sampler2D s, vec2 p, float size) { vec2 u = (p - at.xy) / size + 0.5; return any(lessThan(u, vec2(0.0))) || any(greaterThan(u, vec2(1.0))) ? vec3(0.0) : texture(s, u).rgb; }
vec3 ripples(vec2 p) {
    vec2 s = (patchAt(fine, p, at.z) + patchAt(wide, p, at.w)).yz * on; float k = length(s);
    return vec3(s * min(1.0, 0.7 / max(k, 1e-4)), 0.8 * smoothstep(0.45, 0.9, k));
}
#define WA_RIPPLE ripples
"""
FRAME_MAIN = """
void main() {
    vec3 r = normalize(cross(fwd, vec3(0, 1, 0))), u = cross(r, fwd);
    vec3 d = normalize(fwd + (r * q.x * aspect + u * q.y) * tan(fov * 0.5));
    if (d.y > -0.01) { col = vec4(0.5, 0.6, 0.7, 1.0); return; }
    vec3 w = cam + d * ((level - cam.y) / d.y), e = normalize(w - cam);
    vec2 uv = vec2(atan(e.x, -e.z) / 6.2831853, 0.5 - asin(e.y) / 3.14159265); uv.x = fract(uv.x);
    mat4 none = mat4(0.0);
    vec3 c = water_colour(uv, w, cam, vec2(0.4, 0.3), 50.0, vec2(0.0), 0.0, tt, vec4(1.0, 0.0, 3.0, 0.0), vec2(3.0, 8.0), none, none,
                          normalize(vec3(-0.756, 0.592, -0.279)), vec3(1.0, 0.97, 0.94), vec3(0.25, 0.35, 0.55), vec3(0.6, 0.65, 0.7));
    c *= 1.0 + clamp(-dot(ripples(w.xz).xy, normalize(vec3(-0.756, 0.592, -0.279)).xz) * 2.5, -0.45, 0.45);   // Water.shader's faces
    col = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""


def throw(fine, wide, mass=3.3, radius=0.08, v=15.0):
    """The presses a rock makes on its way down, a frame at a time: the momentum water's drag takes
    off it (IFBuoyancy), spread wider the deeper it is."""
    z, out, h = 0.0, [], 0.01
    while z < 1.0 and len(out) < 60:
        F = 0.5 * 1000 * 0.8 * 0.0202 * v * v + mass / 2600 * 1000 * 9.81
        out.append((F * h, np.hypot(radius, CAVITY * z)))
        v += (9.81 - F / mass) * h; z += v * h
    return out


def picture(path, scene):
    import json, trimesh
    from PIL import Image
    d = SRC.parents[5] / "docs/viewer/scenes" / scene; m = json.loads((d / "manifest.json").read_text())
    Image.MAX_IMAGE_PIXELS = None
    g = list(trimesh.load(d / "water.glb").geometry.values())[0]; mat = g.visual.material
    photo = (getattr(mat, "emissiveTexture", None) or getattr(mat, "baseColorTexture", None) or mat.image).convert("RGB")
    cone = Image.open(d / m["waterCone"]["image"]).convert("RGB")
    cam = np.array(m["camera"]["position"]); level = float(g.vertices[:, 1].mean()); W, H = 960, 640
    hit = np.array([1.0, 17.0]); fwd = np.array([hit[0], (level - cam[1]) * 0.9, hit[1]]); fwd /= np.linalg.norm(fwd)
    fine, wide = Sim(512, 0.04), Sim(512, 0.16)
    for s in (fine, wide): s.origin = s.origin + hit

    def sh(src, kind):
        h = GL.glCreateShader(kind); GL.glShaderSource(h, src); GL.glCompileShader(h)
        if not GL.glGetShaderiv(h, GL.GL_COMPILE_STATUS): sys.exit(GL.glGetShaderInfoLog(h).decode())
        return h
    p = GL.glCreateProgram()
    GL.glAttachShader(p, sh("#version 430\nout vec2 q; void main(){ q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; gl_Position = vec4(q, 0.0, 1.0); }", GL.GL_VERTEX_SHADER))
    GL.glAttachShader(p, sh(FRAME + (SRC.parents[5] / "docs/viewer/water.glsl").read_text() + FRAME_MAIN, GL.GL_FRAGMENT_SHADER)); GL.glLinkProgram(p)

    def image(im):
        t = GL.glGenTextures(1); GL.glBindTexture(GL.GL_TEXTURE_2D, t); GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, *im.size, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, np.asarray(im)); GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR); return t
    tex = [image(photo), image(cone), fine.s, wide.s]
    fb = GL.glGenFramebuffers(1); GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fb); rb = GL.glGenRenderbuffers(1); GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rb)
    GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA8, W, H); GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, rb)
    GL.glBindVertexArray(GL.glGenVertexArrays(1)); GL.glViewport(0, 0, W, H)

    def draw(t, on):
        GL.glUseProgram(p); L = lambda n: GL.glGetUniformLocation(p, n)
        for i, (n, x) in enumerate(zip(("photo", "cone", "fine", "wide"), tex)):
            GL.glActiveTexture(GL.GL_TEXTURE0 + i); GL.glBindTexture(GL.GL_TEXTURE_2D, x); GL.glUniform1i(L(n), i)
            if i > 1: GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glUniform4f(L("rect"), *m["waterCone"]["rect"]); GL.glUniform4f(L("at"), *hit, 512 * 0.04, 512 * 0.16); GL.glUniform3f(L("cam"), *cam); GL.glUniform3f(L("fwd"), *fwd)
        for n, x in dict(fov=np.radians(49.3), aspect=W / H, tt=t, on=on, level=level).items(): GL.glUniform1f(L(n), float(x))
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        return np.frombuffer(GL.glReadPixels(0, 0, W, H, GL.GL_RGB, GL.GL_UNSIGNED_BYTE), np.uint8).reshape(H, W, 3)[::-1]
    shots, presses = [draw(5.0, 0.0)], throw(fine, wide)
    print(f"the rock gives the water {sum(J for J, _ in presses):.0f} N s")
    for f in range(1, 241):
        now = [x for i, x in enumerate(presses) if int(i * 0.6) == f - 1]         # 100 physics steps a second
        fine.step(1 / 60, [q for J, R in now if R < NEST_R for q in ((*hit, R, J), (*hit, NEST_R, -J))])
        wide.step(1 / 60, [(*hit, max(R, NEST_R), J) for J, R in now])
        if f in (15, 60, 120, 180, 240):
            d = np.abs(shots[0].astype(float) - draw(5.0, 1.0)).max(2); print(f"   pixels changed by over 8/255: {(d > 8).mean():.1%}")
            a, b = fine.surface(), wide.surface(); shots.append(draw(5.0 + f / 60, 1.0))
            print(f"t={f / 60:.2f}s  fine {np.abs(a[..., 0]).max() * 100:.1f} cm, wide {np.abs(b[..., 0]).max() * 100:.1f} cm, slopes {np.hypot(a[..., 1], a[..., 2]).max():.2f} / {np.hypot(b[..., 1], b[..., 2]).max():.2f}")
    Image.fromarray(np.vstack([np.hstack(shots[:3]), np.hstack(shots[3:])])).save(path); print(path)


if __name__ == "__main__":
    if "--picture" in sys.argv:
        i = sys.argv.index("--picture"); context(); picture(sys.argv[i + 1], (sys.argv[i + 2:] or ["paris"])[0]); sys.exit()
    n, dx, J, R = 512, 0.04, 2.0, 0.16      # gentle: nothing breaks, so the exact solution holds
    context(); sim = Sim(n, dx); x = sim.origin[0] + (np.arange(n) + 0.5) * dx; mid = n // 2
    worst = 0.0
    sim.step(1 / 60, [(x[mid], x[mid], R, J)])
    for f in range(2, 121):
        sim.step(1 / 60)
        if f in (15, 30, 60, 90, 120):
            s = sim.surface(); r = x[mid:mid + 150] - x[mid]; got = s[mid, mid:mid + 150, 0]; want = exact(r, f / 60, J, R, sim.depth)
            e = np.abs(got - want).max() / np.abs(want).max(); worst = max(worst, e)
            print(f"t={f / 60:.2f}s  height {np.abs(want).max() * 100:.2f} cm  steepest {np.hypot(s[..., 1], s[..., 2]).max():.3f}  ring at {r[np.abs(want).argmax()]:.1f} m  error {e:.1%}")
    sim2 = Sim(n, dx, current=(0.5, 0.0)); sim2.step(1 / 60, [(x[mid], x[mid], R, J)])
    for f in range(59): sim2.step(1 / 60, shift=(1, 0) if f == 20 else (0, 0))
    s = sim2.surface()[..., 0]; xs = sim2.origin[0] + (np.arange(n) + 0.5) * dx
    cx = (np.abs(s).sum(0) * xs).sum() / np.abs(s).sum() - x[mid]
    print(f"carried by a 0.5 m/s current for 1 s, patch moved once: {cx:.2f} m")
    ok = worst < 0.05 and abs(cx - 0.5) < 0.05
    print("OK" if ok else "FAILED"); sys.exit(not ok)
