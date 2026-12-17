#!/usr/bin/env python3
"""Translate the viewer's shared GLSL (docs/viewer/water.glsl) into the HLSL include the Unity
client compiles (Into Frame/Assets/Simulation Client/Shaders/Bundle/WaterCommon.hlsl), so the
web viewer, render-scene.py and Unity run one water.

    scripts/sync-unity-shaders.py            write the HLSL (and say whether it changed)
    scripts/sync-unity-shaders.py --check    exit 1 if the HLSL is out of date
    scripts/sync-unity-shaders.py --test     also compile the translation back to GLSL (Mesa's
                                             software GL, no GPU) and compare it pixel for pixel
                                             with the original

The translation is textual but checked: every function the GLSL calls must be one of its own,
the host's (water_tex), or a builtin with a known HLSL counterpart; every `*` with a matrix
operand becomes mul(); anything it cannot translate faithfully stops it with an error, never a
silent difference.

Matrices: a GLSL matrix is stored in HLSL transposed -- HLSL row i holds GLSL column i -- so
`M[i]`, `matN(c0, c1, ..)`, determinant() and inverse() keep their meaning, and GLSL `M * v`
becomes `mul(v, M)`, `A * B` becomes `mul(B, A)`. A host passing a mat4 uniform puts what the
GLSL calls column i in the HLSL row i (Unity: Matrix4x4.SetRow(i, ..)).
"""
import argparse, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOBS = [  # (GLSL source, HLSL target, include guard)
    (ROOT / "docs/viewer/water.glsl",
     ROOT / "Into Frame/Assets/Simulation Client/Shaders/Bundle/WaterCommon.hlsl", "INTOFRAME_WATER_COMMON"),
]
HOST_FUNCTIONS = {"water_tex", "terrain_detail_tex", "WA_RIPPLE", "WA_WAVES"}

TYPES = {"vec2": "float2", "vec3": "float3", "vec4": "float4",
         "ivec2": "int2", "ivec3": "int3", "ivec4": "int4",
         "bvec2": "bool2", "bvec3": "bool3", "bvec4": "bool4",
         "mat2": "float2x2", "mat3": "float3x3", "mat4": "float4x4"}
MAT_TYPES = {"mat2", "mat3", "mat4"}
SCALARS = {"float", "int", "bool", "uint"}
BUILTINS = {  # GLSL -> HLSL (same meaning for the argument types GLSL allows here)
    "abs": "abs", "sign": "sign", "floor": "floor", "ceil": "ceil", "fract": "frac",
    "min": "min", "max": "max", "clamp": "clamp", "mix": "lerp", "step": "step",
    "smoothstep": "smoothstep", "length": "length", "distance": "distance", "dot": "dot",
    "cross": "cross", "normalize": "normalize", "reflect": "reflect", "refract": "refract",
    "pow": "pow", "exp": "exp", "exp2": "exp2", "log": "log", "log2": "log2", "sqrt": "sqrt",
    "inversesqrt": "rsqrt", "sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin",
    "acos": "acos", "radians": "radians", "degrees": "degrees", "dFdx": "ddx", "dFdy": "ddy",
    "fwidth": "fwidth", "determinant": "determinant", "transpose": "transpose",
    "any": "any", "all": "all", "mod": "glsl_mod", "inverse": "glsl_inverse",
}
MAT_RETURNING = {"inverse", "transpose"}
# Names HLSL reserves (or Unity's libraries define as macros) that GLSL lets a variable use.
HLSL_RESERVED = set("""
asm asm_fragment blendstate buffer cbuffer centroid class column_major compile compile_fragment
compute_shader discard dword domain_shader double export extern fixed globallycoherent
groupshared half hull_shader inline interface line lineadj linear matrix min10float min12int
min16float min16int min16uint namespace nointerpolation noperspective packoffset pass pixelfragment
pixelshader point precise register row_major sample sampler shared snorm stateblock
stateblock_state string tbuffer technique technique10 technique11 texture texture1d
texture2d texture3d texturecube triangle triangleadj typedef unorm unsigned vector
vertexfragment vertexshader volatile
""".split())

PRELUDE = """\
// glsl_* helpers: GLSL builtins HLSL lacks, with GLSL's meaning (matrices stored transposed).
float  glsl_mod(float  x, float  y) { return x - y * floor(x / y); }
float2 glsl_mod(float2 x, float2 y) { return x - y * floor(x / y); }
float3 glsl_mod(float3 x, float3 y) { return x - y * floor(x / y); }
float4 glsl_mod(float4 x, float4 y) { return x - y * floor(x / y); }
float2 glsl_mod(float2 x, float  y) { return x - y * floor(x / y); }
float3 glsl_mod(float3 x, float  y) { return x - y * floor(x / y); }
float4 glsl_mod(float4 x, float  y) { return x - y * floor(x / y); }
float2x2 glsl_inverse(float2x2 m) {
    return float2x2(m[1][1], -m[0][1], -m[1][0], m[0][0]) / (m[0][0] * m[1][1] - m[0][1] * m[1][0]);
}
float2x2 glsl_mat2(float s) { return float2x2(s, 0.0, 0.0, s); }
float3x3 glsl_mat3(float s) { return float3x3(s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s); }
float4x4 glsl_mat4(float s) { return float4x4(s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, s); }
"""

TOKEN = re.compile(r"""
  (?P<ws>\s+) | (?P<comment>//[^\n]*|/\*.*?\*/) | (?P<pp>\#[^\n]*) |
  (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFuU]?) |
  (?P<id>[A-Za-z_]\w*) |
  (?P<op>\+\+|--|\+=|-=|\*=|/=|==|!=|<=|>=|&&|\|\||<<|>>|[-+*/%<>=!&|^~?:;,.(){}\[\]])
""", re.X | re.S)


class TranslateError(Exception):
    pass


def tokenize(src):
    out, i = [], 0
    while i < len(src):
        m = TOKEN.match(src, i)
        if not m:
            raise TranslateError(f"cannot tokenize at: {src[i:i + 40]!r}")
        out.append([m.lastgroup, m.group()])
        i = m.end()
    return out


def sig(toks):
    """Indices of the significant (non-whitespace, non-comment) tokens."""
    return [i for i, (k, _) in enumerate(toks) if k not in ("ws", "comment")]


def declarations(toks):
    """name -> set of GLSL types it is declared with, and user functions -> return type."""
    s = sig(toks)
    decl, funcs = {}, {}
    for a, b in zip(s, s[1:]):
        ka, ta = toks[a]; kb, tb = toks[b]
        if ka == "id" and kb == "id" and (ta in TYPES or ta in SCALARS or ta == "void"):
            nxt = s[s.index(b) + 1] if s.index(b) + 1 < len(s) else None
            if nxt is not None and toks[nxt][1] == "(":
                funcs[tb] = ta
            else:
                decl.setdefault(tb, set()).add(ta)
    return decl, funcs


def match_back(toks, s, j):
    """s-index of the bracket opening the one closing at s-index j."""
    close = toks[s[j]][1]; open_ = {")": "(", "]": "["}[close]
    depth = 0
    while j >= 0:
        t = toks[s[j]][1]
        if t == close: depth += 1
        elif t == open_:
            depth -= 1
            if depth == 0: return j
        j -= 1
    raise TranslateError("unbalanced brackets")


def match_fwd(toks, s, j):
    open_ = toks[s[j]][1]; close = {"(": ")", "[": "]"}[open_]
    depth = 0
    while j < len(s):
        t = toks[s[j]][1]
        if t == open_: depth += 1
        elif t == close:
            depth -= 1
            if depth == 0: return j
        j += 1
    raise TranslateError("unbalanced brackets")


UNARY_CONTEXT = {"(", ",", "=", "+=", "-=", "*=", "/=", "?", ":", "return", "+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=", "&&", "||", "!"}


def operand_back(toks, s, j):
    """The operand ending at s-index j (a primary with postfixes, with any unary prefix):
    returns (start s-index, kind) kind in {'plain', 'indexed', 'call', 'paren', 'literal'}."""
    kind = None
    while True:
        k, t = toks[s[j]]
        if t == ")":
            o = match_back(toks, s, j)
            if o > 0 and toks[s[o - 1]][0] == "id":
                j = o - 1; kind = kind or "call"
            else:
                j = o; kind = kind or "paren"
        elif t == "]":
            o = match_back(toks, s, j)
            j = o - 1; kind = "indexed"
            continue
        elif k == "id":
            kind = kind or "plain"
        elif k == "num":
            kind = kind or "literal"
        else:
            raise TranslateError(f"cannot find the operand before `*` near {toks[s[j]][1]!r}")
        if j > 0 and toks[s[j - 1]][1] == ".":      # member access: keep walking left
            kind = "member"; j -= 2; continue
        break
    if j > 0 and toks[s[j - 1]][1] in ("-", "+", "!") and (j - 1 == 0 or toks[s[j - 2]][1] in UNARY_CONTEXT):
        j -= 1
    return j, kind


def operand_fwd(toks, s, j):
    start = j
    if toks[s[j]][1] in ("-", "+", "!"):
        j += 1
    k, t = toks[s[j]]
    kind = None
    if t == "(":
        j = match_fwd(toks, s, j); kind = "paren"
    elif k == "id":
        if j + 1 < len(s) and toks[s[j + 1]][1] == "(":
            j = match_fwd(toks, s, j + 1); kind = "call"
        else:
            kind = "plain"
    elif k == "num":
        kind = "literal"
    else:
        raise TranslateError(f"cannot find the operand after `*` near {t!r}")
    while j + 1 < len(s) and toks[s[j + 1]][1] in (".", "["):
        if toks[s[j + 1]][1] == ".":
            j += 2; kind = "member"
        else:
            j = match_fwd(toks, s, j + 1); kind = "indexed"
    return start, j, kind


def is_matrix(toks, s, a, b, kind, mats, mat_funcs):
    """True if the operand spanning s-indices a..b is a matrix; error if it might be one in a
    way this translator does not follow (e.g. a parenthesised matrix product)."""
    first = a + 1 if toks[s[a]][1] in ("-", "+", "!") else a
    name = toks[s[first]][1]
    if kind == "plain":
        return name in mats
    if kind == "call":
        return name in MAT_TYPES or name in MAT_RETURNING or name in mat_funcs
    if kind in ("indexed", "member", "literal"):
        return False
    # parenthesised: allowed only if no matrix appears in it un-indexed
    for i in range(first, b + 1):
        t = toks[s[i]][1]
        nxt = toks[s[i + 1]][1] if i + 1 <= b else ""
        if (t in mats and nxt != "[") or t in MAT_TYPES or t in MAT_RETURNING or t in mat_funcs:
            raise TranslateError("a matrix inside a parenthesised operand of `*`: give the product its own variable")
    return False


def translate(src, name):
    toks = tokenize(src)
    decl, funcs = declarations(toks)
    mats = {n for n, ts in decl.items() if ts & MAT_TYPES}
    for n in mats:
        if decl[n] - MAT_TYPES:
            raise TranslateError(f"`{n}` is declared both as a matrix and not: rename one")
    mat_funcs = {f for f, r in funcs.items() if r in MAT_TYPES}
    s = sig(toks)

    # Checks first.
    for i, (k, t) in enumerate(toks):
        if k == "pp" and not t.startswith(("#define", "#ifdef", "#ifndef", "#endif", "#if", "#else", "#undef")):
            raise TranslateError(f"preprocessor line not carried over: {t}")
    for si, i in enumerate(s):
        k, t = toks[i]
        if k == "op" and t == "*=":
            a, kind = operand_back(toks, s, si - 1)
            if is_matrix(toks, s, a, si - 1, kind, mats, mat_funcs):
                raise TranslateError("`*=` on a matrix: write it out")
        if k == "id" and si + 1 < len(s) and toks[s[si + 1]][1] == "(":
            prev = toks[s[si - 1]] if si else ("", "")
            if prev[0] == "id" and (prev[1] in TYPES or prev[1] in SCALARS or prev[1] == "void"):
                continue   # a declaration
            if t in funcs or t in HOST_FUNCTIONS or t in TYPES or t in SCALARS or t in BUILTINS or t == "atan":
                continue
            if t in ("for", "if", "while", "return", "switch"):
                continue
            raise TranslateError(f"`{t}(` is not a builtin with an HLSL counterpart, nor defined here")
        if k == "id" and t in ("texture", "texture2D", "textureLod", "gl_FragCoord", "gl_FragColor", "discard"):
            raise TranslateError(f"`{t}` is the host's business, not the shared file's")
        if k == "op" and t == "." and si + 1 < len(s):
            sw = toks[s[si + 1]][1]
            if re.fullmatch(r"[stpq]{1,4}", sw):
                raise TranslateError(f"swizzle .{sw}: use xyzw")
        if k == "id" and t in ("highp", "mediump", "lowp", "precision"):
            raise TranslateError("precision qualifiers: drop them from the shared file")

    # Matrix products -> mul(), innermost / rightmost first so spans stay valid.
    edits = []   # (start tok index, end tok index inclusive, replacement)
    for si, i in enumerate(s):
        if toks[i] != ["op", "*"]:
            continue
        a, lk = operand_back(toks, s, si - 1)
        b0, b, rk = operand_fwd(toks, s, si + 1)
        lm = is_matrix(toks, s, a, si - 1, lk, mats, mat_funcs)
        rm = is_matrix(toks, s, b0, b, rk, mats, mat_funcs)
        if not (lm or rm):
            continue
        if a > 0 and toks[s[a - 1]][1] in ("*", "/", "%"):
            raise TranslateError("a matrix in a chain of products: parenthesise or split it")
        edits.append((s[a], s[si - 1], s[b0], s[b]))
    for la, lb, ra, rb in sorted(edits, reverse=True):
        # each operand is translated by the rest of the pass below; here only the shape changes
        left = "".join(t for _, t in toks[la:lb + 1]); right = "".join(t for _, t in toks[ra:rb + 1])
        if any(la <= e[0] <= rb for e in edits if e[0] != la):
            raise TranslateError("nested matrix products: split them")
        toks[la:rb + 1] = tokenize(f"mul({right}, {left})")

    # Constructors, builtins, names.
    s = sig(toks)
    out = list(toks)
    depth = 0
    for si, i in enumerate(s):
        k, t = toks[i]
        if t == "{": depth += 1
        elif t == "}": depth -= 1
        if k != "id":
            continue
        nxt = toks[s[si + 1]][1] if si + 1 < len(s) else ""
        if t in TYPES and nxt == "(":
            close = match_fwd(toks, s, si + 1)
            # top-level commas
            d, commas = 0, 0
            for j in range(si + 2, close):
                tt = toks[s[j]][1]
                if tt in "([": d += 1
                elif tt in ")]": d -= 1
                elif tt == "," and d == 0: commas += 1
            if commas == 0:
                if t in MAT_TYPES:
                    arg = toks[s[si + 2]]
                    if arg[0] == "id" and arg[1] in mats:
                        raise TranslateError(f"{t}(matrix): not supported")
                    out[i] = ["id", f"glsl_{t}"]
                else:
                    out[i] = ["id", f"(({TYPES[t]})"]      # ((floatN)(x)): splat a scalar, cut a vector
                    out[s[close]] = ["op", "))"]
            else:
                out[i] = ["id", TYPES[t]]
        elif t in TYPES:
            out[i] = ["id", TYPES[t]]
        elif t in BUILTINS and nxt == "(" and t not in funcs:
            out[i] = ["id", BUILTINS[t]]
        elif t == "atan" and nxt == "(":
            close = match_fwd(toks, s, si + 1)
            two = any(toks[s[j]][1] == "," for j in range(si + 2, close))
            out[i] = ["id", "atan2" if two else "atan"]
        elif t == "const" and depth == 0:
            out[i] = ["id", "static const"]
        elif t.lower() in HLSL_RESERVED:
            out[i] = ["id", t + "_"]
    body = "".join(t for _, t in out)
    return body


ENTRY = "water_colour"


def entry_params(glsl):
    """[(glsl type, name)] of the entry point's parameters."""
    m = re.search(r"\bvec3\s+" + ENTRY + r"\s*\(([^)]*)\)", glsl)
    if not m:
        raise TranslateError(f"no `vec3 {ENTRY}(...)` in the shared file")
    out = []
    for part in m.group(1).split(","):
        w = part.split()
        if len(w) != 2:
            raise TranslateError(f"parameter `{part.strip()}`: only `type name` parameters are supported")
        out.append((w[0], w[1]))
    return out


def host_struct(params):
    """A struct with one field per entry-point parameter and a wrapper taking it, so a host
    fills the inputs by name (and scripts/sync-unity-shaders.py --check can see that it does)."""
    fields = "".join(f"    {TYPES.get(t, t)} {n};\n" for t, n in params)
    args = ", ".join(f"a.{n}" for _, n in params)
    return (f"// The entry point's inputs by name: a host fills every field (Bundle/Water.shader does;\n"
            f"// --check verifies it) and calls {ENTRY}_s.\n"
            f"struct WaterColourArgs {{\n{fields}}};\n"
            f"float3 {ENTRY}_s(WaterColourArgs a) {{ return {ENTRY}({args}); }}\n")


def render(src_path, guard):
    rel = src_path.relative_to(ROOT)
    glsl = src_path.read_text()
    body = translate(glsl, rel.name) + "\n" + host_struct(entry_params(glsl))
    # Nothing GLSL-only may be left in the code (comments aside).
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.S)
    left = re.findall(r"\b(?:[ib]?vec[234]|mat[234](?:x[234])?|fract|mix|dFdx|dFdy|inversesqrt|inverse|mod|texture2D|texture)\b", code)
    if left:
        raise TranslateError("GLSL left in the translation: " + ", ".join(sorted(set(left))))
    return (f"// GENERATED by scripts/sync-unity-shaders.py from {rel} -- do not edit; edit the GLSL\n"
            f"// and rerun the script. GLSL matrices are stored transposed (HLSL row i = GLSL column i).\n"
            f"// The host defines  float3 water_tex(float2 uv, float bias)  (linear RGB) before including.\n"
            f"#ifndef {guard}\n#define {guard}\n\n{PRELUDE}\n{body.rstrip()}\n\n#endif // {guard}\n")


# ── round-trip test: the HLSL read back as GLSL (HLSL semantics emulated), compiled on the GPU
# and drawn against the original. Catches mistranslated meaning (matrix order, builtins). ──────
EMULATE = """
#define float2 vec2
#define float3 vec3
#define float4 vec4
#define float2x2 mat2
#define float3x3 mat3
#define float4x4 mat4
#define int2 ivec2
#define int3 ivec3
#define int4 ivec4
#define bool2 bvec2
#define bool3 bvec3
#define bool4 bvec4
#define lerp mix
#define frac fract
#define ddx dFdx
#define ddy dFdy
#define atan2 atan
#define rsqrt inversesqrt
#define static
#define saturate(x) clamp(x, 0.0, 1.0)
// HLSL mul with matrices stored as GLSL columns = HLSL rows.
vec2 mul(vec2 v, mat2 m) { return m * v; }
vec3 mul(vec3 v, mat3 m) { return m * v; }
vec4 mul(vec4 v, mat4 m) { return m * v; }
vec2 mul(mat2 m, vec2 v) { return v * m; }
vec3 mul(mat3 m, vec3 v) { return v * m; }
vec4 mul(mat4 m, vec4 v) { return v * m; }
mat2 mul(mat2 a, mat2 b) { return b * a; }
mat3 mul(mat3 a, mat3 b) { return b * a; }
mat4 mul(mat4 a, mat4 b) { return b * a; }
"""

TEST_HOST = """
vec3 water_tex(vec2 uv, float bias) {
    float b = 1.0 / (1.0 + bias);
    return vec3(0.3 + 0.2 * sin(uv.x * 90.0) * b, 0.4 + 0.25 * cos(uv.y * 70.0 + uv.x * 13.0) * b, 0.5 + 0.1 * sin((uv.x + uv.y) * 40.0));
}
"""

TEST_VALUES = {   # test inputs by parameter name; others get a varying value by type
    # the photograph's uv and the world both sheared against the screen (and each other), so
    # the uv-per-metre Jacobian is a general matrix and a transposed product shows
    "uv": "vec2(uv.x * 0.8 + 0.3 * uv.y, 0.6 * uv.y - 0.2 * uv.x + 0.25)",
    "wpos": "vec3((uv.x - 0.5) * 120.0 + 40.0 * uv.y, 0.0, uv.y * 160.0 + 30.0 * uv.x + 25.0 * uv.x * uv.y + 5.0)",
    "campos": "vec3(0.0, 12.0, 0.0)", "vel": "vec2(0.4 + 0.6 * uv.x, 1.1 - uv.y)",
    "shore": "30.0 * uv.x", "swell": "vec2(40.0 * uv.y, smoothstep(0.2, 0.8, uv.x))",
    "sea": "sea", "t": "tt", "wind": "vec4(0.8, 0.6, 3.5, 25.0)", "surf": "vec2(3.0, 9.0)",
    "boatA": "boatA", "boatB": "boatB", "sun_l": "normalize(vec3(0.3, 0.5, 0.8))",
    "sun_c": "vec3(1.0, 0.95, 0.9)"}
BY_TYPE = {"float": "(0.3 + 0.4 * uv.x)", "vec2": "vec2(uv.y, 1.0 - uv.x)",
           "vec3": "vec3(uv, 0.5)", "vec4": "vec4(uv, 0.5, 1.0)"}


def test_main(params):
    args = ", ".join(TEST_VALUES.get(n) or BY_TYPE[t] for t, n in params)
    return ("uniform mat4 boatA; uniform mat4 boatB; uniform float tt; uniform float sea;\n"
            "in vec2 vuv; out vec4 col;\n"
            f"void main() {{ vec2 uv = vuv; col = vec4({ENTRY}({args}), 1.0); }}\n")


class GLRig:
    """A 256 x 256 float target and a full-screen quad on a surfaceless EGL context."""

    def __init__(self):
        import os, ctypes
        # Mesa's software rasteriser (llvmpipe): a compile and a 256 px draw need no GPU (and
        # no scratch/gpu.lock). INTOFRAME_GL=gpu uses the GPU's driver instead.
        if os.environ.get("INTOFRAME_GL") != "gpu":
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
            os.environ["EGL_PLATFORM"] = "surfaceless"
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import numpy as np
        from OpenGL import EGL, GL
        self.np, self.EGL, self.GL = np, EGL, GL
        self.dpy = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
        if not EGL.eglInitialize(self.dpy, None, None):
            raise TranslateError("EGL: no display")
        cfg = EGL.EGLConfig(); n = EGL.EGLint()
        EGL.eglChooseConfig(self.dpy, (EGL.EGLint * 3)(EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT, EGL.EGL_NONE),
                            ctypes.pointer(cfg), 1, ctypes.pointer(n))
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        attrs = (EGL.EGLint * 7)(EGL.EGL_CONTEXT_MAJOR_VERSION, 3, EGL.EGL_CONTEXT_MINOR_VERSION, 3,
                                 EGL.EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL.EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL.EGL_NONE)
        self.ctx = EGL.eglCreateContext(self.dpy, cfg, EGL.EGL_NO_CONTEXT, attrs)
        if not self.ctx or not EGL.eglMakeCurrent(self.dpy, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, self.ctx):
            raise TranslateError("EGL: cannot make a surfaceless GL 3.3 context")
        print("  GL:", GL.glGetString(GL.GL_RENDERER).decode())
        fbo = GL.glGenFramebuffers(1); GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, fbo)
        rb = GL.glGenRenderbuffers(1); GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rb)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGBA32F, 256, 256)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, rb)
        vao = GL.glGenVertexArrays(1); GL.glBindVertexArray(vao)
        vbo = GL.glGenBuffers(1); GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0); GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, False, 0, None)
        GL.glViewport(0, 0, 256, 256)

    def program(self, fs):
        GL = self.GL
        vs = "#version 330\nin vec2 p; out vec2 vuv; void main(){ vuv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }"

        def sh(src, kind):
            h = GL.glCreateShader(kind); GL.glShaderSource(h, src); GL.glCompileShader(h)
            if not GL.glGetShaderiv(h, GL.GL_COMPILE_STATUS):
                raise TranslateError("GLSL compile failed:\n" + GL.glGetShaderInfoLog(h).decode()[:3000])
            return h
        p = GL.glCreateProgram()
        GL.glAttachShader(p, sh(vs, GL.GL_VERTEX_SHADER)); GL.glAttachShader(p, sh("#version 330\n" + fs, GL.GL_FRAGMENT_SHADER))
        GL.glBindAttribLocation(p, 0, "p"); GL.glLinkProgram(p)
        if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
            raise TranslateError("link failed: " + GL.glGetProgramInfoLog(p).decode())
        return p

    def draw(self, p, floats=None, mat4s=None):
        GL = self.GL
        GL.glUseProgram(p)
        for k, v in (floats or {}).items():
            GL.glUniform1f(GL.glGetUniformLocation(p, k), v)
        for k, v in (mat4s or {}).items():
            # without transpose GL reads column-major: row i of v becomes column i
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(p, k), 1, False, v.reshape(-1))
        GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
        return self.np.frombuffer(GL.glReadPixels(0, 0, 256, 256, GL.GL_RGBA, GL.GL_FLOAT), self.np.float32).reshape(256, 256, 4)

    def close(self):
        self.EGL.eglDestroyContext(self.dpy, self.ctx); self.EGL.eglTerminate(self.dpy)


def gpu_test(glsl_src, hlsl_body):
    import numpy as np
    rig = GLRig()
    # Two boats underway, one slot off: column i = boat i (GLSL), row i = boat i (HLSL).
    A = np.zeros((4, 4), np.float32); B = np.zeros((4, 4), np.float32)
    A[0] = [10, 60, 0.2, 0.98]; B[0] = [28, 8, 3, 1]
    A[2] = [-30, 100, -0.6, 0.8]; B[2] = [12, 4, 5, 1]
    TEST_MAIN = test_main(entry_params(glsl_src))
    hlsl_body = hlsl_body.split("// The entry point's inputs by name", 1)[0]
    p_glsl = rig.program(TEST_HOST + glsl_src + TEST_MAIN)
    p_hlsl = rig.program(EMULATE + TEST_HOST + emulate_casts(hlsl_body) + TEST_MAIN)
    worst = 0.0
    for t in (0.0, 3.7, 11.2):
        for sea in (0.0, 1.0):
            u = {"tt": t, "sea": sea}
            a = rig.draw(p_glsl, u, {"boatA": A, "boatB": B}); b = rig.draw(p_hlsl, u, {"boatA": A, "boatB": B})
            d = float(np.abs(a - b).max()); worst = max(worst, d)
            print(f"  t={t:5.1f} sea={sea:.0f}: max |GLSL - HLSL-as-GLSL| = {d:.2e}, mean colour {a[..., :3].mean():.3f}")
    rig.close()
    return worst


def emulate_casts(hlsl):
    return re.sub(r"\(\((float|int|bool)(\d)\)\(", r"(\1\2(", hlsl)   # ((float2)(x)) -> (float2(x))


# ── the hand-written BundleCommon.hlsl against the viewer's own GLSL ─────────────────────────
# The sway and the sky lookup live inline in docs/viewer/viewer.js; they are cut out of it here
# and drawn beside BundleCommon.hlsl's IF_Sway / IF_SkyUV, so a change to either side that is
# not made to the other fails --test.
COMMON = ROOT / "Into Frame/Assets/Simulation Client/Shaders/Bundle/BundleCommon.hlsl"
VIEWER = ROOT / "docs/viewer/viewer.js"


def viewer_snippet(js, first, last):
    a = js.find(first); b = js.find(last, a)
    if a < 0 or b < 0:
        raise TranslateError(f"viewer.js: cannot find the code from `{first}` to `{last}`: "
                             "update scripts/sync-unity-shaders.py and BundleCommon.hlsl with it")
    return js[a:b + len(last)]


def shared_test():
    js = VIEWER.read_text()
    sway = viewer_snippet(js, "float h = max(swWorld.y - swBase.y, 0.0);", "swWorld.y -= 0.5 * dot(off, off) / max(h, 0.1);")
    sky = viewer_snippet(js, "vec3 d = normalize(vDir); d.x = -d.x;", "0.5 + lat / 3.14159265);")
    common = COMMON.read_text()
    fs = (EMULATE + common + """
uniform float tt;
in vec2 vuv; out vec4 col;
vec3 viewer_sway(vec3 W, vec3 Bs, vec3 position, vec4 sway, vec4 wind, float animTime) {
    vec4 swWorld = vec4(W, 1.0); vec4 swBase = vec4(Bs, 1.0);
    { """ + sway + """ }
    return swWorld.xyz;
}
vec2 viewer_sky(vec3 vDir, float yaw, float drift, float animTime) {
    """ + sky + """
    return uv;
}
vec3 gl2u(vec3 g) { return vec3(-g.x, g.y, g.z); }
void main() {
    vec2 q = vuv;
    _IF_Time = tt; _IF_Wind = vec4(normalize(vec2(0.6, -0.8)), 3.2, 25.0); _IF_RootOffset = vec4(0.0);
    vec4 sw = vec4(0.07, 0.45, 9.0, 0.35);
    vec3 base = vec3((q.x - 0.5) * 80.0, 1.5, (q.y - 0.2) * 90.0);
    vec3 local = vec3(sin(q.x * 37.0) * 2.0, q.y * 11.0, cos(q.y * 23.0) * 2.0);
    vec3 W = base + local;
    vec3 a = viewer_sway(W, base, local, sw, _IF_Wind, tt);
    vec3 b = gl2u(IF_Sway(gl2u(W), gl2u(base), gl2u(local), sw));
    vec3 dir = normalize(vec3(q.x * 2.0 - 1.0, q.y * 1.6 - 0.8, cos(q.x * 6.0)));
    vec2 sa = viewer_sky(dir, 0.3, 0.01, tt);
    vec2 sb = IF_SkyUV(gl2u(dir), 0.3, 0.01, tt);
    vec2 ds = abs(sa - sb); ds = min(ds, 1.0 - ds);   // u wraps
    col = vec4(length(a - b), max(ds.x, ds.y), length(a - W), 1.0);
}
""")
    rig = GLRig()
    p = rig.program(fs)
    worst = [0.0, 0.0]
    for t in (0.0, 4.2, 17.9):
        r = rig.draw(p, {"tt": t})
        worst = [max(worst[0], float(r[..., 0].max())), max(worst[1], float(r[..., 1].max()))]
        print(f"  t={t:5.1f}: sway max |viewer - BundleCommon| = {r[..., 0].max():.2e} m (sway itself up to {r[..., 2].max():.2f} m), "
              f"sky uv {r[..., 1].max():.2e}")
    rig.close()
    return max(worst)


# ── function libraries: shared GLSL files of plain functions (no host function, no entry point;
# docs/viewer/lighting.glsl), translated the same way and checked by drawing an expression of
# them against its translation. ──────────────────────────────────────────────────────────────
LIBS = [  # (GLSL source, HLSL target, include guard, a test colour over uv in [0, 1]^2)
    (ROOT / "docs/viewer/lighting.glsl",
     ROOT / "Into Frame/Assets/Simulation Client/Shaders/Bundle/LightingCommon.hlsl", "INTOFRAME_LIGHTING_COMMON",
     "vec4(if_light_mod(vec3(0.2 + 0.5 * uv.x, 0.4, 0.7 * uv.y), uv.x, 1.0 - uv.y, step(0.5, fract(uv.x * 7.0)), uv.y * uv.y), 1.0)"
     " + vec4(if_haze(vec3(uv, 0.3), 3000.0 * uv.x * uv.y, vec4(0.8, 0.5, 0.4, 500.0 + 4000.0 * uv.y)), 0.0)"),
    # docs/viewer/terrain.glsl: the host defines terrain_detail_tex (Bundle/Surface.shader samples
    # the bundle's detail texture with these gradients); the test's stand-in is a smooth function.
    (ROOT / "docs/viewer/terrain.glsl",
     ROOT / "Into Frame/Assets/Simulation Client/Shaders/Bundle/TerrainCommon.hlsl", "INTOFRAME_TERRAIN_COMMON",
     "vec4(terrain_detail(vec3(0.3 + 0.4 * uv.x, 0.5, 0.4), vec3(uv.x, 1.0 - uv.x, 0.2),"
     " vec3(uv.x * 50.0 + 3.0 * uv.y, uv.y * 3.0, uv.y * 60.0 + uv.x * 9.0), vec3(0.2 * uv.x, 1.0, 0.3 * uv.y - 0.1), 0.8, 4.0, 1.0), 1.0)"
     " + vec4(terrain_detail_amount(uv * 3.0, vec2(300.0, 120.0)), 0.0, 0.0, 0.0)",
     "vec3 terrain_detail_tex(vec2 uv, vec2 dx, vec2 dy) {\n"
     "    return 0.5 + 0.3 * vec3(sin(uv.x * 13.0 + uv.y * 7.0), cos(uv.y * 11.0 - uv.x * 3.0), sin((uv.x + uv.y) * 5.0))\n"
     "               + 0.05 * vec3(dx.x + dy.y, dx.y - dy.x, dx.x);\n}\n"),
]


def render_lib(src_path, guard):
    rel = src_path.relative_to(ROOT)
    body = translate(src_path.read_text(), rel.name)
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.S)
    left = re.findall(r"\b(?:[ib]?vec[234]|mat[234](?:x[234])?|fract|mix|dFdx|dFdy|inversesqrt|inverse|mod|texture2D|texture)\b", code)
    if left:
        raise TranslateError("GLSL left in the translation: " + ", ".join(sorted(set(left))))
    if "glsl_" in code:
        raise TranslateError("a library may not need the glsl_* helpers (WaterCommon.hlsl defines them)")
    return (f"// GENERATED by scripts/sync-unity-shaders.py from {rel} -- do not edit; edit the GLSL\n"
            f"// and rerun the script.\n"
            f"#ifndef {guard}\n#define {guard}\n\n{body.strip()}\n\n#endif // {guard}\n")


def lib_test(glsl_src, hlsl_body, expr, host=""):
    import numpy as np
    rig = GLRig()
    main_ = f"in vec2 vuv; out vec4 col;\nvoid main() {{ vec2 uv = vuv; col = {expr}; }}\n"
    a = rig.draw(rig.program(host + glsl_src + "\n" + main_))
    b = rig.draw(rig.program(EMULATE + host + emulate_casts(hlsl_body) + "\n" + main_))
    rig.close()
    d = float(np.abs(a - b).max())
    print(f"  max |GLSL - HLSL-as-GLSL| = {d:.2e}, mean {a[..., :3].mean():.3f}")
    return d


def run_libs(a) -> int:
    """0 fine, 1 stale (--check), 2 failed."""
    stale = 0
    for src, dst, guard, expr, *host in LIBS:
        try:
            text = render_lib(src, guard)
        except TranslateError as e:
            print(f"{src.relative_to(ROOT)}: cannot translate: {e}", file=sys.stderr)
            return 2
        old = dst.read_text() if dst.exists() else None
        if a.check:
            if old != text:
                print(f"{dst.relative_to(ROOT)} is out of date: run scripts/sync-unity-shaders.py"); stale = 1
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if old != text:
                dst.write_text(text); print(f"wrote {dst.relative_to(ROOT)}")
            else:
                print(f"{dst.relative_to(ROOT)} up to date")
        if a.test:
            body = text.split(f"#define {guard}\n", 1)[1].rsplit("#endif", 1)[0]
            if lib_test(src.read_text(), body, expr, host[0] if host else "") > 1e-5:
                print(f"FAIL: {dst.name} draws differently from {src.name}"); return 2
            print(f"{dst.name}: round trip OK")
    return stale


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    stale = False
    for src, dst, guard in JOBS:
        try:
            text = render(src, guard)
        except TranslateError as e:
            print(f"{src.relative_to(ROOT)}: cannot translate: {e}", file=sys.stderr)
            return 2
        old = dst.read_text() if dst.exists() else None
        host = dst.parent / "Water.shader"
        if host.exists():
            missing = [n for _, n in entry_params(src.read_text()) if not re.search(r"\bw\." + n + r"\s*=", host.read_text())]
            if missing:
                print(f"{host.relative_to(ROOT)} does not set WaterColourArgs " + ", ".join(missing)
                      + ": give the new inputs a value there (and in the loader if they are vertex data)")
                stale = True
        if a.check:
            if old != text:
                print(f"{dst.relative_to(ROOT)} is out of date: run scripts/sync-unity-shaders.py"); stale = True
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if old != text:
                dst.write_text(text); print(f"wrote {dst.relative_to(ROOT)}")
            else:
                print(f"{dst.relative_to(ROOT)} up to date")
        if a.test:
            body = text.split(f"#define {guard}\n", 1)[1].rsplit("#endif", 1)[0]
            worst = gpu_test(src.read_text(), body)
            if worst > 1e-4:
                print(f"FAIL: the translation draws differently (max {worst:.2e})"); return 1
            print("round trip OK")
    lr = run_libs(a)
    if lr == 2:
        return 1
    stale = stale or lr == 1
    if a.test:
        worst = shared_test()
        if worst > 1e-4:
            print(f"FAIL: BundleCommon.hlsl and viewer.js disagree (max {worst:.2e})"); return 1
        print("BundleCommon.hlsl matches viewer.js")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
