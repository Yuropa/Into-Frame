#!/usr/bin/env python
"""
Render a run's final scene to images without Unity.

    python scripts/render-scene.py output/<run-id> [--out DIR] [--width 1200]
                                   [--views photo,left,right,back,step,high]
                                   [--terrain-texture 2048] [--no-grass] [--exposure 1.0]

Builds the scene the way the client does -- scene.json's objects with their LOD
level picked for the camera, cards and billboards cut out by alpha, the terrain
painted with the splat material baked to one texture, the water sheet, the
treeline, the panorama skybox behind everything and the scene's sun -- and renders
it with pyrender over EGL (no display needed). The "photo" view is the capture
camera with the photograph's own intrinsics, so `compare.png` puts the input
photo next to the render for a direct check of placement, scale and texture.

Everything is read through the PipelineContext from the cached run directory, in
the server's own left-handed frame (+X right, +Y up, +Z forward); the GL mirror
happens once at the end, so what this shows is what the pipeline placed, and (after
the glTF handedness fix in scene/mesh.py) what Unity shows.

Fidelity caveats: no stochastic tiling or height-biased sharpness beyond the
shader's default, no URP tone mapping, no fog, terrain texels are the baked
texture's (10 cm at 2048), sway/animation is ignored. Lighting is a directional
light plus flat ambient; use --exposure to taste.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np

# pyrender 0.1.45 still spells np.infty, which NumPy 2 removed.
if not hasattr(np, "infty"):
    np.infty = np.inf

import trimesh
from PIL import Image as PILImage, ImageDraw
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import pyrender  # noqa: E402
from pyrender.shader_program import ShaderProgramCache  # noqa: E402

# Mirror between the server frame (left-handed) and GL (right-handed): negate X.
_MIRROR = np.diag([-1.0, 1.0, 1.0, 1.0])


# ── context ─────────────────────────────────────────────────────────────────────

def load_context(run_dir: Path, config_path: Path, before_stage: str | None = None):
    """The cached run as a PipelineContext positioned after its last stage (or, `before_stage`, after the last
    stage before that one: the run as that stage found it)."""
    from pipeline.pipeline import PipelineConfiguration
    from pipeline.pipeline_context import PipelineContext

    scratch = Path(tempfile.mkdtemp(prefix="render-scene-"))
    config = PipelineConfiguration(output=str(scratch), config_path=config_path, log_mode="plain")
    entries = config.stages_yaml
    names = [e["name"] for e in entries]
    if before_stage:
        if before_stage not in names:
            raise SystemExit(f"--before-stage: no stage '{before_stage}' in {config_path}")
        names = names[:names.index(before_stage)]
        entries = [e for e in entries if e["name"] in names]
    enabled = [e["name"] for e in entries if e.get("enabled", True)]
    context = PipelineContext()
    context.load(run_dir, enabled, names, by_hand=True)
    for name in enabled:
        context.push_stage(name)
        context.pop_stage()
    # Resolve every key from the last stage.
    context.push_stage(enabled[-1])
    return context


# ── shaders: pyrender with an alpha cutout ───────────────────────────────────────

def cutout_shader_dir() -> str:
    """A copy of pyrender's shaders whose mesh fragment shader discards texels
    under alpha 0.5, so cards, billboards and grass are cut out in the opaque pass
    with correct depth (pyrender itself only ever blends)."""
    src = Path(pyrender.__file__).parent / "shaders"
    dst = Path(tempfile.mkdtemp(prefix="render-scene-shaders-"))
    shutil.copytree(src, dst, dirs_exist_ok=True)
    frag = dst / "mesh.frag"
    text = frag.read_text()
    marker = "frag_color = clamp(vec4(pow(color.xyz, vec3(1.0/2.2)), color.a * base_color.a), 0.0, 1.0);"
    if marker not in text:
        raise RuntimeError("pyrender's mesh.frag changed; the alpha cutout patch no longer applies")
    # 0.02, not the glTF MASK 0.5: the terrain's panorama overlay carries its blend
    # weight in the vertex alpha and must survive at any weight above nothing.
    text = text.replace(marker, marker + "\n    if (frag_color.a < 0.02) discard;")
    # Occlusion on ambient light only, as URP does (UniversalFragmentPBR applies
    # surfaceData.occlusion to global illumination, not to the main light);
    # pyrender multiplies it into everything, which made every mapped asset
    # look far darker here than it will in Unity.
    amb = "    color.xyz += base_color.xyz * ambient_light;"
    ao_block = "    float ao = texture(material.occlusion_texture, uv_0).r;\n    color.xyz *= ao;"
    if amb in text and ao_block in text:
        text = text.replace(ao_block, "    // occlusion applied to ambient above")
        text = text.replace(amb, "#ifdef HAS_OCCLUSION_TEX\n    color.xyz += base_color.xyz * ambient_light * texture(material.occlusion_texture, uv_0).r;\n#else\n" + amb + "\n#endif")
    # Vegetation cards (flagged by material_for with an emissive factor of
    # 0.001 blue): a leaf or a petal is lit from either side and scatters light
    # through itself, so the normal faces the viewer and the diffuse term wraps
    # (half-Lambert) instead of going black side-on to the sun. Rainier band21: a
    # meadow of upright cards under a 20 deg sun from the left rendered black.
    n_line = "    vec3 n = normalize(get_normal());"
    brdf = ("        vec3 res = compute_brdf(n, v, l, roughness, metallic,\n"
            "                                f0, c_diff, base_color.rgb, radiance);")
    if n_line in text and brdf in text:
        text = text.replace(n_line, n_line + "\n    bool veg = material.emissive_factor.b > 0.0005 && material.emissive_factor.b < 0.002;\n"
                            "    if (!gl_FrontFacing) n = -n;")
        text = text.replace(brdf, brdf + "\n        if (veg) { res = c_diff * radiance * clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0); }")
    else:
        print("warning: pyrender's mesh.frag changed; the vegetation wrap-lighting patch did not apply", flush=True)
    # Water in motion (--animate): docs/viewer/water.glsl, the same code the web viewer runs.
    # The photographed water stays put and a moving surface is laid over it (current-borne
    # ripples, wind waves, the swell and its surf at sea, the boats' wakes). Flagged by an
    # emissive blue a hair over 1 (material_for's unlit factor is 1): 1.0004 a river or
    # lake, 1.0009 the sea. Its COLOR_0 carries data, not a tint: r the distance to the
    # shore / 400 m, g and b the current in m/s (world x, z) / 4 + 0.5; its TEXCOORD_1 the
    # swell (the time a front takes to arrive from open water, s; the surf zone, 0..1).
    emis = "    emissive *= srgb_to_linear(texture(material.emissive_texture, uv_0)).rgb;"
    if emis in text and "void main()" in text:
        text = text.replace("uniform vec3 ambient_light;", "uniform vec3 ambient_light;\nuniform float anim_time;\nuniform float flow_period;\n"
                            "uniform vec2 surf;\nuniform vec4 wind;\nuniform mat4 boat_a;\nuniform mat4 boat_b;\nuniform vec3 if_sky_zen;\nuniform vec3 if_sky_hor;")
        text = text.replace("    color *= color_multiplier;", "    if (!(material.emissive_factor.b > 1.0002 && material.emissive_factor.b < 1.0012)) color *= color_multiplier;")
        glsl = (ROOT / "docs" / "viewer" / "water.glsl").read_text()
        text = text.replace("void main()", "#ifdef HAS_EMISSIVE_TEX\n"
                            "vec3 water_tex(vec2 uv, float bias) { return srgb_to_linear(texture(material.emissive_texture, uv, bias)).rgb; }\n"
                            + glsl + "\n#endif\n\nvoid main()", 1)
        text = text.replace(emis, "#ifdef COLOR_0_LOC\n"
                            "    if (material.emissive_factor.b > 1.0002 && material.emissive_factor.b < 1.0012) {\n"
                            "        vec3 sun_l = vec3(0.0, 1.0, 0.0);\n"
                            "        vec3 sun_c = vec3(1.0);\n"
                            "        if (n_directional_lights > 0) { sun_l = normalize(-directional_lights[0].direction); sun_c = directional_lights[0].color; }\n"
                            "        vec2 swell = vec2(0.0);\n"
                            "#ifdef TEXCOORD_1_LOC\n"
                            "        swell = uv_1;\n"
                            "#endif\n"
                            "        emissive *= water_colour(uv_0, frag_position, cam_pos, (color_multiplier.gb - 0.5) * 4.0,\n"
                            "                                 color_multiplier.r * 400.0, swell, material.emissive_factor.b > 1.0006 ? 1.0 : 0.0,\n"
                            "                                 anim_time, wind, surf, boat_a, boat_b, sun_l, sun_c, if_sky_zen, if_sky_hor);\n"
                            "    } else {\n" + emis + "\n    }\n#else\n" + emis + "\n#endif")
    else:
        print("warning: pyrender's mesh.frag changed; the water animation patch did not apply", flush=True)
    # Terrain detail: docs/viewer/terrain.glsl, the code the web viewer and Unity run. On the
    # primitives that set td (td.x 1 the base terrain, 2 an overlay textured from a photograph,
    # which takes the detail only where its own texels are magnified; td.y the period, m; td.z
    # the gain): the emissive slot holds the detail texture (emissive factor 0, so it adds no
    # light) and COLOR_0 rgb the layers' weights (not a tint; its alpha stays the overlay's).
    bc = "    base_color = base_color * srgb_to_linear(texture(material.base_color_texture, uv_0));"
    cm = "    if (!(material.emissive_factor.b > 1.0002 && material.emissive_factor.b < 1.0012)) color *= color_multiplier;"
    if bc in text and cm in text and "void main()" in text:
        text = text.replace("uniform vec3 ambient_light;", "uniform vec3 ambient_light;\nuniform vec3 td;", 1)
        glsl_t = (ROOT / "docs" / "viewer" / "terrain.glsl").read_text()
        text = text.replace("\nvoid main()", "\n#ifdef HAS_EMISSIVE_TEX\n"
                            "vec3 terrain_detail_tex(vec2 uv, vec2 dx, vec2 dy) { return textureGrad(material.emissive_texture, uv, dx, dy).rgb; }\n"
                            + glsl_t + "\n#endif\n\nvoid main()", 1)
        text = text.replace(bc, bc + "\n#ifdef HAS_EMISSIVE_TEX\n#ifdef COLOR_0_LOC\n"
                            "    if (td.x > 0.5) {\n"
                            "        float td_amt = td.x > 1.5 ? terrain_detail_amount(uv_0, vec2(textureSize(material.base_color_texture, 0))) : 1.0;\n"
                            "        vec3 td_n = cross(dFdx(frag_position), dFdy(frag_position));\n"
                            "        base_color.rgb = terrain_detail(base_color.rgb, color_multiplier.rgb, frag_position, td_n, td_amt, td.y, td.z);\n"
                            "    }\n#endif\n#endif", 1)
        text = text.replace(cm, "    if (td.x > 0.5) color.a *= color_multiplier.a;\n    else" + cm[3:], 1)
    else:
        print("warning: pyrender's mesh.frag changed; the terrain detail patch did not apply", flush=True)
    text = _light_patch(text)
    frag.write_text(text)
    # Plants bend in the wind (--animate): every vertex above its instance's origin is
    # pushed downwind by the bend angle times its height (quadratic up the stem, so the
    # base stays put), the angle swinging about a downwind lean at the kind's rate and
    # swelling as gusts run across the scene at the wind's speed; the vertex drops a
    # little so the stem keeps its length; leaves flutter across the wind on their own
    # phases on top. Off unless the primitive sets sway_on.
    vert = dst / "mesh.vert"
    vt = vert.read_text()
    vmark = "    gl_Position = P * V * M * inst_m * vec4(position, 1);\n    frag_position = vec3(M * inst_m * vec4(position, 1.0));"
    if vmark in vt:
        vt = vt.replace("uniform mat4 P;", "uniform mat4 P;\nuniform float anim_time;\nuniform float sway_on;\nuniform vec4 sway;\nuniform vec4 wind;")
        vt = vt.replace(vmark, """    vec4 wp = M * inst_m * vec4(position, 1.0);
    if (sway_on > 0.5) {
        vec4 base = M * inst_m * vec4(0.0, 0.0, 0.0, 1.0);
        float h = max(wp.y - base.y, 0.0);
        float tall = max(sway.z, 0.05);
#ifdef TEXCOORD_0_LOC
#ifdef TEXCOORD_1_LOC
        if (sway_on > 1.5) {
            // A merged field of blades: each vertex carries its blade's root (TEXCOORD_0,
            // x z) and its height above it and the blade's height (TEXCOORD_1).
            base = M * inst_m * vec4(texcoord_0.x, 0.0, texcoord_0.y, 1.0);
            h = texcoord_1.x;
            tall = max(texcoord_1.y, 0.03);
        }
#endif
#endif
        float f = clamp(h / tall, 0.0, 1.5);
        float s = dot(base.xz, wind.xy);
        float gust = 1.0 - sway.w + sway.w * (0.5 + 0.5 * sin(6.2831853 * (s - wind.z * anim_time) / max(wind.w, 1.0)));
        float ph = fract(sin(dot(base.xz, vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
        float osc = sin(6.2831853 * sway.y * anim_time + ph);
        float bend = sway.x * gust * (0.45 + 0.55 * osc);
        vec2 off = wind.xy * bend * f * f * tall;
        // Leaves and petals flutter across the wind, each on its own phase, faster than
        // the stem's swing and stronger in the gusts.
        float lp = fract(sin(dot(position.xz + position.yy, vec2(41.3, 289.1))) * 9871.0) * 6.2831853;
        float fl = sin(6.2831853 * sway.y * 3.1 * anim_time + lp) * (0.6 + 0.4 * sin(6.2831853 * sway.y * 0.7 * anim_time + lp * 1.7));
        off += vec2(-wind.y, wind.x) * sway.x * 0.22 * fl * gust * f * f * tall;
        wp.xz += off;
        wp.y -= 0.5 * dot(off, off) / max(h, 0.1);
    }
    gl_Position = P * V * wp;
    frag_position = wp.xyz;""")
        vt = _light_patch_vert(vt)
        vert.write_text(vt)
    else:
        print("warning: pyrender's mesh.vert changed; the sway patch did not apply", flush=True)
    return str(dst)


# ── scene light: docs/viewer/lighting.glsl ───────────────────────────────────────
# The fitted sun + ambient reproduce the photograph's sunlit look; the shade comes on top, the
# same in the viewer and Unity: a surface's colour times if_light_mod(tone, sun_vis, sky_vis,
# shadow_lit, photo) -- the baked visibility of the sun and the sky on the terrain layers
# (server/util/scene_light.TerrainLight, packed in TEXCOORD_1 here, the bundle's _LIGHT), this
# renderer's own sun shadow map fitted round the camera (shadow_lit; pyrender's darkening of
# the direct light alone is dropped: at the fitted light's 1-30% sun share it barely showed),
# the scene's shade tone (scene_light.shadow_tone) -- then the air (if_haze) on what the
# renderer makes. Per primitive (`_if` = (shade strength, hazed)): the terrain's tiled layers
# (1, 1), the panorama layer and its cone patch (1, 0; photo in _LIGHT.z), small plants and
# grass (1, 1), the other objects (0, 1: their textures carry their own shading), the water
# (0.5, 0), the backdrops and everything unlit (0, 0).
LIGHT = {"tone": (1.0, 1.0, 1.0), "haze": (0.8, 0.85, 0.9, 1.0e9), "fit": None,
         "sky": ((0.25, 0.35, 0.55), (0.6, 0.65, 0.7)),     # the sky's zenith and horizon colour (water.glsl)
         # if_grade's matrix, by rows (scene.lighting.fit["grade"], Scene Continuity): the photograph's colours on
         # what this renderer lights or hazes, before the air; identity until fitted
         "grade": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))}


def carry_ripple(low: np.ndarray, high: np.ndarray, water: np.ndarray, u0: int, u1: int, v1: int, deg: float, side: tuple = (8.0, 14.0), below: tuple = (3.0, 5.0)):
    """The photograph's fine ripple handed over to the outpainted water's without a line or an axis: a copy of it,
    shifted outward, takes over from the photograph over the last degrees inside its edge and gives way to the
    outpainting over some outside it, each over a smooth blend that keeps the ripple's strength: `side` (inside,
    outside) at the left and right edges (columns u0, u1), `below` at the lower one (row v1), where the ripple's size
    changes fast with the angle. deg: texels a degree. Returns (image, texels changed)."""
    H, W = water.shape
    ease = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))  # noqa: E731
    out, changed = high.copy(), np.zeros((H, W), bool)
    for axis, edge, sign, (over, out_to) in ((1, u0, -1, side), (1, u1, 1, side), (0, v1, 1, below)):
        shift = int(round((out_to + over) * deg))
        at = np.arange(W if axis else H, dtype=np.float64)
        d = sign * (at - edge) / deg                                   # degrees past the edge
        w = np.where(d < 0, ease((d + over) / over), 1.0 - ease((d - 1.0) / (out_to - 1.0)))
        src = np.clip(at - sign * shift, 0, len(at) - 1).astype(int)
        w2 = np.broadcast_to(w[None, :] if axis else w[:, None], (H, W)) * (water[:, src] if axis else water[src]) * water
        w2 = w2.astype(np.float32)[..., None]
        copy = out[:, src] if axis else out[src]
        out = (out * (1 - w2) + copy * w2) / np.sqrt(w2 ** 2 + (1 - w2) ** 2)
        changed |= w2[..., 0] > 0.02
    return low + out, int(changed.sum())


SHADOW_FIT = {"centre": None, "radius": 60.0, "depth": 400.0}


def _light_patch(text: str) -> str:
    glsl = (ROOT / "docs" / "viewer" / "lighting.glsl").read_text()
    shadow_line = ("            directional_lights[i].shadow_map,\n            nl\n        );\n"
                   "        res = res * (1.0 - shadow);")
    marker = "    frag_color = clamp(vec4(pow(color.xyz, vec3(1.0/2.2)), color.a * base_color.a), 0.0, 1.0);"
    outside = "    if (light_coords.z > 1.0) {\n        shadow = 0.0;\n    }"
    bias = "    float bias = max(0.001 * (1.0 - nl), 0.0001) / proj_coords.w;"
    if not all(s in text for s in (shadow_line, marker, outside, bias, "void main()")):
        print("warning: pyrender's mesh.frag changed; the scene-light patch did not apply", flush=True)
        return text
    text = text.replace("uniform vec3 ambient_light;", "uniform vec3 ambient_light;\nuniform vec3 if_tone;\nuniform vec4 if_haze_p;\n"
                        "uniform vec3 if_mode;\nuniform vec2 if_sbias;\nuniform sampler2D if_lightmap;\nuniform vec4 if_lm_rect;\n"
                        "uniform vec3 if_grade_r;\nuniform vec3 if_grade_g;\nuniform vec3 if_grade_b;\n"
                        "float if_shadow_lit = 1.0;", 1)
    text = text.replace("\nvoid main()", "\n" + glsl + "\nvoid main()", 1)
    # The fitted map covers a box round the camera: nothing past its sides is shadowed by it
    # (the terrain's own shade there is baked), faded over its outer 8%.
    text = text.replace(outside, outside + "\n    vec2 e = min(light_coords.xy, 1.0 - light_coords.xy);\n"
                        "    shadow *= clamp(min(e.x, e.y) / 0.04, 0.0, 1.0);", 1)
    text = text.replace(bias, "    float bias = max(if_sbias.x * (1.0 - nl), if_sbias.y) / proj_coords.w;", 1)
    text = text.replace(shadow_line, shadow_line.replace("        res = res * (1.0 - shadow);", "        if_shadow_lit *= 1.0 - shadow;"), 1)
    # The baked light rides in TEXCOORD_1 (pyrender never uploads WEIGHTS_0): x = sun seen +
    # 2 x round(photo x 255), y = sky seen; if_mode.z says the primitive carries it.
    text = text.replace(marker, "    if (if_mode.x > 0.0) {\n        vec3 if_l = vec3(1.0, 1.0, 0.0);\n#ifdef TEXCOORD_1_LOC\n"
                        "        if (if_mode.z > 0.5 && if_mode.z < 1.5) { float q = floor(uv_1.x / 2.0); if_l = vec3(uv_1.x - 2.0 * q, uv_1.y, q / 255.0); }\n#endif\n"
                        "        if (if_mode.z > 1.5) { vec2 lq = (frag_position.xz - if_lm_rect.xy) * if_lm_rect.zw;\n"
                        "            if (all(greaterThan(lq, vec2(0.0))) && all(lessThan(lq, vec2(1.0)))) if_l = vec3(texture(if_lightmap, lq).rg, 0.0); }\n"
                        "        color.xyz *= mix(vec3(1.0), if_light_mod(if_tone, if_l.x, if_l.y, if_shadow_lit, if_l.z), if_mode.x);\n"
                        "    }\n"
                        # The grade on every lit material, whether or not the scene light is on; not on the
                        # unlit ones (material_for: black base colour, the photograph as emission).
                        "    if (!(dot(material.base_color_factor.rgb, vec3(1.0)) < 1e-4 && material.emissive_factor.r > 0.999))\n"
                        "        color.xyz = if_grade(color.xyz, if_grade_r, if_grade_g, if_grade_b, 1.0);\n"
                        "    if (if_mode.y > 0.5) color.xyz = if_haze(color.xyz, length(cam_pos - frag_position), if_haze_p);\n"
                        + marker, 1)
    return text


def _light_patch_vert(vt: str) -> str:
    return vt


def _patch_shadow_fit() -> None:
    """The directional light's shadow map fitted to a box round the camera (SHADOW_FIT), not
    to the whole scene: pyrender spans the grid and the shell to 500 m with one 2048 map, half
    a metre a texel, which drew a tree's shadow as a blot and a boat's not at all."""
    from pyrender.renderer import Renderer
    from pyrender.light import DirectionalLight
    if getattr(Renderer, "_fit_patched", False):
        return
    original = Renderer._get_light_cam_matrices

    def _get_light_cam_matrices(self, scene, light_node, flags):
        c = SHADOW_FIT.get("centre")
        if c is None or not isinstance(light_node.light, DirectionalLight):
            return original(self, scene, light_node, flags)
        pose = scene.get_pose(light_node).copy()
        R, D = float(SHADOW_FIT["radius"]), float(SHADOW_FIT["depth"])
        pose[:3, 3] = np.asarray(c, dtype=np.float64) + pose[:3, 2] * (0.5 * D)
        cam = pyrender.OrthographicCamera(xmag=R, ymag=R, znear=0.1, zfar=D)
        return np.linalg.inv(pose), cam.get_projection_matrix()

    Renderer._get_light_cam_matrices = _get_light_cam_matrices
    Renderer._fit_patched = True


def light_uniforms(primitive) -> list:
    """The scene-light uniforms for one primitive (see LIGHT)."""
    mode = tuple(getattr(primitive, "_if", None) or (0.0, 0.0)) + (
        (1.0,) if getattr(primitive, "_light", None) is not None else (2.0,) if getattr(primitive, "_lm", False) else (0.0,))
    lm = LIGHT.get("lightmap")
    R, D = float(SHADOW_FIT["radius"]), float(SHADOW_FIT["depth"])
    texel = 2.0 * R / 2048.0
    return [("if_tone", np.asarray(LIGHT["tone"], dtype=np.float32)),
            ("if_haze_p", np.asarray(LIGHT["haze"], dtype=np.float32)),
            ("if_grade_r", np.asarray(LIGHT["grade"][0], dtype=np.float32)),
            ("if_grade_g", np.asarray(LIGHT["grade"][1], dtype=np.float32)),
            ("if_grade_b", np.asarray(LIGHT["grade"][2], dtype=np.float32)),
            ("if_mode", np.asarray(mode, dtype=np.float32)),
            # depth bias (in the map's 0..1 depth): 3 texels' worth of slope, at least half a texel
            ("if_sbias", np.asarray((3.0 * texel / D, 0.5 * texel / D), dtype=np.float32)),
            ("if_sky_zen", np.asarray(LIGHT["sky"][0], dtype=np.float32)),
            ("if_sky_hor", np.asarray(LIGHT["sky"][1], dtype=np.float32)),
            ("if_lm_rect", np.asarray(lm[1] if lm is not None else (0.0, 0.0, 0.0, 0.0), dtype=np.float32))]


def _bind_light_map(program) -> None:
    """The light map (LIGHT["lightmap"]) on texture unit 14 for a program that samples it."""
    lm = LIGHT.get("lightmap")
    if lm is None:
        return
    from OpenGL import GL
    if LIGHT.get("lm_tex") is None:
        a = np.clip(np.asarray(lm[0]) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        a = np.ascontiguousarray(np.concatenate([a, np.zeros(a.shape[:2] + (2,), np.uint8)], axis=-1))
        tid = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, a.shape[1], a.shape[0], 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, a)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        LIGHT["lm_tex"] = tid
    GL.glActiveTexture(GL.GL_TEXTURE0 + 14)
    GL.glBindTexture(GL.GL_TEXTURE_2D, LIGHT["lm_tex"])
    program.set_uniform("if_lightmap", 14)


# The animation clock and the per-primitive sway the patched shaders read; set by
# main() for --animate (anim_time stays 0 and nothing sways otherwise).
ANIM = {"time": 0.0, "wind": (0.0, 1.0, 2.0, 30.0), "flow_period": 2.0, "surf": (3.0, 10.0),
        "boat_a": np.zeros((4, 4), dtype=np.float32), "boat_b": np.zeros((4, 4), dtype=np.float32)}


def _patch_anim_uniforms() -> None:
    """Set the animation uniforms before each primitive is drawn (pyrender knows only
    its own)."""
    from pyrender.renderer import Renderer
    if getattr(Renderer, "_anim_patched", False):
        return
    original = Renderer._bind_and_draw_primitive

    def bind_and_draw(self, primitive, pose, program, flags):
        sw = getattr(primitive, "_sway", None)
        for name, value in (("anim_time", float(ANIM["time"])), ("flow_period", float(ANIM["flow_period"])),
                            ("surf", np.asarray(ANIM["surf"], dtype=np.float32)),
                            ("sway_on", float(getattr(primitive, "_sway_mode", 1.0)) if sw is not None else 0.0),
                            ("sway", np.asarray(sw if sw is not None else (0.0, 0.0, 1.0, 0.0), dtype=np.float32)),
                            ("wind", np.asarray(ANIM["wind"], dtype=np.float32)),
                            ("td", np.asarray(getattr(primitive, "_detail", None) or (0.0, 1.0, 1.0), dtype=np.float32)),
                            # Four boats' wakes, one per column (set_uniform transposes).
                            ("boat_a", np.ascontiguousarray(np.asarray(ANIM["boat_a"], dtype=np.float32).T)),
                            ("boat_b", np.ascontiguousarray(np.asarray(ANIM["boat_b"], dtype=np.float32).T))) + tuple(light_uniforms(primitive)):
            try:
                program.set_uniform(name, value)
            except ValueError:
                pass      # not in this program (depth passes, a define that drops it)
        if getattr(primitive, "_lm", False):
            try:
                _bind_light_map(program)
            except ValueError:
                pass
        return original(self, primitive, pose, program, flags)

    Renderer._bind_and_draw_primitive = bind_and_draw
    Renderer._anim_patched = True


# ── geometry helpers ─────────────────────────────────────────────────────────────

def to_gl(tm: trimesh.Trimesh) -> trimesh.Trimesh:
    out = tm.copy()
    v = np.array(out.vertices, dtype=np.float64)
    v[:, 0] *= -1.0
    out.vertices = v
    out.faces = np.array(out.faces, dtype=np.int64)[:, ::-1]
    return out


def transform(position, rotation_deg, scale) -> np.ndarray:
    """Unity-style TRS in the server frame: Euler (x, y, z) degrees, applied z, x, y."""
    px, py, pz = position
    rx, ry, rz = (math.radians(a) for a in rotation_deg)
    sx, sy, sz = scale
    cx, sx_ = math.cos(rx), math.sin(rx)
    cy, sy_ = math.cos(ry), math.sin(ry)
    cz, sz_ = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]])
    Ry = np.array([[cy, 0, sy_], [0, 1, 0], [-sy_, 0, cy]])
    Rz = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]])
    R = Ry @ Rx @ Rz
    M = np.eye(4)
    M[:3, :3] = R @ np.diag([sx, sy, sz])
    M[:3, 3] = [px, py, pz]
    return M


def yaw_to_face(from_pos, to_pos) -> float:
    """Degrees about Y so that an object's -Z face looks from `from_pos` toward
    `to_pos` (Unity's Billboard: LookRotation(-dir), quad front is -Z)."""
    d = np.asarray(to_pos, dtype=np.float64) - np.asarray(from_pos, dtype=np.float64)
    return math.degrees(math.atan2(-d[0], -d[2]))


def vec(v, default=(0.0, 0.0, 0.0)):
    if v is None:
        return default
    return (float(v.get("x", 0.0)), float(v.get("y", 0.0)), float(v.get("z", 0.0)))


def kind_key(mesh_key: str) -> str:
    """One kind of plant across its variants and LODs (as pipeline.scene_motion.scene_motion.kind_key)."""
    return re.sub(r"(_v\d+|_card|_far)+$", "", str(mesh_key or ""))


def quad() -> trimesh.Trimesh:
    """Unity's Quad: 1x1 in XY, centred, front face -Z."""
    v = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 3, 2]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    return trimesh.Trimesh(vertices=v, faces=f, visual=trimesh.visual.TextureVisuals(uv=uv), process=False)


# ── materials ────────────────────────────────────────────────────────────────────

NO_PBR_MAPS = False  # --no-pbr-maps: base colour only, for before/after comparisons


def material_for(tm: trimesh.Trimesh, image: PILImage.Image | None = None, unlit: bool = False,
                 blend: bool = False, color=None, roughness: float = 0.9, double_sided: bool = True,
                 normal_image: PILImage.Image | None = None, occlusion_image: PILImage.Image | None = None,
                 gain: float = 1.0):
    # gain: a multiplier on the albedo (Exposure Fit's object_gain: generated meshes come out
    # of TRELLIS brighter or darker than the photographed ground the lights were fitted on).
    kwargs = dict(metallicFactor=0.0, roughnessFactor=roughness, doubleSided=double_sided,
                  alphaMode="BLEND" if blend else "OPAQUE")
    img = image
    if img is None and hasattr(tm.visual, "material"):
        mat = tm.visual.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if img is not None:
        img = img.convert("RGBA")
        arr = np.asarray(img)
        src_mat = getattr(tm.visual, "material", None)
        if image is None and str(getattr(src_mat, "alphaMode", "") or "").upper() == "MASK":
            # glTF MASK: Unity cuts at alphaCutoff (0.5 by default). The shader's own
            # discard is at 0.02 for the terrain overlays, so a card's soft matte
            # edge used to draw as a translucent box.
            cut = float(getattr(src_mat, "alphaCutoff", None) or 0.5) * 255.0
            arr = arr.copy()
            arr[..., 3] = np.where(arr[..., 3] >= cut, 255, 0).astype(np.uint8)
            # A cutout is vegetation: flag it for the shader's wrapped, two-sided
            # diffuse (see cutout_shader_dir) through an emissive factor too small
            # to see. Overridden below for unlit content.
            kwargs["emissiveFactor"] = [0.0, 0.0, 0.001]
        # The exporter (scene.mesh.Mesh._clamp_samplers) writes a clamp-to-edge
        # sampler for every mesh whose UVs stay inside the texture; glTFast
        # honours it, so this does too. Under REPEAT the top edge of a card
        # blended its opaque bottom row in: a dark bar over every far tree.
        sampler = None
        uv = getattr(tm.visual, "uv", None)
        if uv is not None and len(uv) and float(np.min(uv)) >= -1e-3 and float(np.max(uv)) <= 1.0 + 1e-3:
            from pyrender.constants import GLTF
            sampler = pyrender.Sampler(wrapS=GLTF.CLAMP_TO_EDGE, wrapT=GLTF.CLAMP_TO_EDGE)
        kwargs["baseColorTexture"] = pyrender.Texture(source=arr, source_channels="RGBA", sampler=sampler)
        rgb = [float(v) for v in gain] if isinstance(gain, (list, tuple)) else [float(gain)] * 3
        if rgb != [1.0, 1.0, 1.0] and not unlit:
            kwargs["baseColorFactor"] = [*rgb, 1.0]
        if unlit:
            # The photograph's own light is in the pixels: show them as emission
            # (a second Texture object; one shared between slots loses the cutout).
            kwargs["emissiveTexture"] = pyrender.Texture(source=arr.copy(), source_channels="RGBA", sampler=sampler)
            kwargs["emissiveFactor"] = [1.0, 1.0, 1.0]
            kwargs["baseColorFactor"] = [0.0, 0.0, 0.0, 1.0]
    elif color is not None:
        kwargs["baseColorFactor"] = list(color)
    else:
        kwargs["baseColorFactor"] = [0.6, 0.6, 0.6, 1.0]
    # The glTF PBR maps Material Maps writes (what glTFast reads in Unity), unless
    # the caller supplied its own image or the surface is drawn unlit.
    src = getattr(tm.visual, "material", None) if image is None and not unlit and not NO_PBR_MAPS else None
    if src is not None:
        def _tex(img, channels):
            return pyrender.Texture(source=np.asarray(img.convert(channels)), source_channels=channels)
        # Normal maps are off by default: pyrender's normal-map path shades a mesh
        # differently even with a perfectly flat map (the Rainier tree came out 15%
        # darker with every texel at 128,128,255), so it cannot judge them; Unity's
        # glTFast follows the glTF spec. RENDER_PBR_MAPS=n,o,mr turns them on.
        _maps = os.environ.get("RENDER_PBR_MAPS", "o,mr").split(",")
        if getattr(src, "normalTexture", None) is not None and "n" in _maps:
            # to_gl mirrors X; glTFast keeps the tangent frame right through the
            # tangent's w sign, pyrender's derivative frame (b = n x t) does not,
            # which inverts the bitangent: flip green to compensate.
            na = np.asarray(src.normalTexture.convert("RGB")).copy()
            na[..., 1] = 255 - na[..., 1]
            kwargs["normalTexture"] = pyrender.Texture(source=na, source_channels="RGB")
        if getattr(src, "occlusionTexture", None) is not None and "o" in _maps:
            kwargs["occlusionTexture"] = _tex(src.occlusionTexture, "RGB")
        if getattr(src, "metallicRoughnessTexture", None) is not None and getattr(src, "normalTexture", None) is not None and "mr" in _maps:
            # Only alongside the other maps: TRELLIS's own metallic-roughness texture
            # alone marks plants as metal, which the client shows but this renderer
            # historically did not; Material Maps replaces it.
            # pyrender reads roughness from R and metallic from G; glTF (and glTFast)
            # store them in G and B. Swizzle, or every asset renders ~80% metallic.
            mr = np.asarray(src.metallicRoughnessTexture.convert("RGB"))
            kwargs["metallicRoughnessTexture"] = pyrender.Texture(
                source=np.stack([mr[..., 1], mr[..., 2], mr[..., 2]], axis=-1).astype(np.uint8), source_channels="RGB")
            kwargs["metallicFactor"] = 1.0
            kwargs["roughnessFactor"] = 1.0
    if normal_image is not None and not NO_PBR_MAPS and "n" in os.environ.get("RENDER_PBR_MAPS", "o,mr").split(","):
        kwargs["normalTexture"] = pyrender.Texture(source=np.asarray(normal_image.convert("RGB")), source_channels="RGB")
    if occlusion_image is not None and not NO_PBR_MAPS:
        kwargs["occlusionTexture"] = pyrender.Texture(source=np.asarray(occlusion_image.convert("RGB")), source_channels="RGB")
    return pyrender.MetallicRoughnessMaterial(**kwargs)


# ── steep terrain faces: quay walls, cliffs ─────────────────────────────────────
# The terrain is textured from above (the splat bake at the grid UV), so a face
# that stands up wears one row of texels stretched down it: vertical streaks.
# Faces steeper than this are drawn as their own mesh, projected from the side
# (box-mapped on the wall's horizontal run and its height) with a wall texture.
WALL_STEEP_NY = 0.5          # |normal.y| below this (steeper than 60 degrees)
WALL_FRINGE_NY = 0.85        # and the faces sharing a vertex with one, up to here: the
                             # grid's diagonals cut the wall's top and foot into teeth
WALL_TILE_M = (4.0, 8.0)     # the wall texture's width and height on the face (m)
WALL_GEN_M = 3.0             # a generated wall material's repeat on the face (m)


def tinted_wall(tile: PILImage.Image, tint) -> PILImage.Image:
    """A generated wall material moved to the photographed walls' mean colour (Lab), its own
    variation kept."""
    from skimage.color import rgb2lab, lab2rgb
    a = rgb2lab(np.asarray(tile.convert("RGB"), dtype=np.float64) / 255.0)
    t = rgb2lab(np.clip(np.asarray(tint, dtype=np.float64), 0.0, 1.0)[None, None, :])[0, 0]
    a = a - a.reshape(-1, 3).mean(axis=0) + t
    return PILImage.fromarray((np.clip(lab2rgb(a), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")
WALL_PX_PER_M = 128
# The same test as TerrainTextureGenerationStage's _is_urban_scene (its module
# imports the diffusion stack): a caption naming a city lays its walls in courses.
URBAN_WORDS = frozenset(
    "city cities town urban street streets quay quays quayside embankment promenade "
    "harbour harbor plaza piazza square bridge cathedral church palace castle eiffel "
    "downtown boulevard avenue pier docks dock marina canal skyline buildings village "
    "market station monument temple museum parliament".split()
)


def steep_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    ny = np.abs(n[:, 1])
    hard = ny < WALL_STEEP_NY
    if not hard.any():
        return hard
    on_wall = np.zeros(len(vertices), dtype=bool)
    on_wall[np.asarray(faces)[hard].ravel()] = True
    return hard | ((ny < WALL_FRINGE_NY) & on_wall[np.asarray(faces)].any(axis=1))


def _tileable_noise(rng, shape, cells, order=3) -> np.ndarray:
    """Smooth noise over `shape` that wraps on both axes, `cells` (rows, cols) lattice points."""
    grid = rng.standard_normal(cells)
    rows = (np.arange(shape[0]) + 0.5) / shape[0] * cells[0] - 0.5
    cols = (np.arange(shape[1]) + 0.5) / shape[1] * cells[1] - 0.5
    R, C = np.meshgrid(rows, cols, indexing="ij")
    return map_coordinates(grid, [R, C], order=order, mode="grid-wrap")


def wall_texture(tint, ashlar: bool, wet: bool, seed: int = 7) -> PILImage.Image:
    """A WALL_TILE_M texture that tiles across and up: dressed stone in courses
    (ashlar) or stratified rock, `tint` the albedo; bottom row = the waterline,
    with a darker wet band above it when `wet`."""
    rng = np.random.default_rng(seed)
    W, H = int(WALL_TILE_M[0] * WALL_PX_PER_M), int(WALL_TILE_M[1] * WALL_PX_PER_M)
    m = 1.0 / WALL_PX_PER_M
    fine = sum(_tileable_noise(rng, (H, W), (int(H * m * f), int(W * m * f))) / f for f in (6, 12, 24)) * 0.5
    shade = np.ones((H, W))
    if ashlar:
        course = 0.5
        nc = int(round(WALL_TILE_M[1] / course))
        ys = (np.arange(H) + 0.5) * m              # metres above the waterline, bottom row first
        ci = np.minimum((ys / course).astype(int), nc - 1)
        yin = ys - ci * course
        xs = (np.arange(W) + 0.5) * m
        joint = np.full((H, W), 1e9)
        block = np.zeros((H, W))
        for c in range(nc):
            # Blocks of 0.8 to 1.5 m, the course's joints staggered; the run wraps at the tile's width.
            cuts, x = [], rng.uniform(0.0, WALL_TILE_M[0])
            while len(cuts) == 0 or (x - cuts[0]) < WALL_TILE_M[0] - 0.8:
                cuts.append(x)
                x += rng.uniform(0.8, 1.5)
            cuts = np.mod(np.asarray(cuts), WALL_TILE_M[0])
            rows = ci == c
            d = np.abs(xs[None, :] - cuts[:, None])
            d = np.minimum(d, WALL_TILE_M[0] - d).min(axis=0)
            joint[rows] = np.minimum(d[None, :], np.minimum(yin[rows], course - yin[rows])[:, None])
            idx = np.searchsorted(np.sort(cuts), xs) % len(cuts)
            block[rows] = rng.normal(0.0, 0.06, len(cuts))[idx][None, :]
        shade = (1.0 + block) * np.where(joint < 0.012, 0.6, 1.0) * np.where(joint < 0.035, 0.9 + 0.1 * (joint / 0.035), 1.0)
        shade *= 1.0 + 0.10 * fine
    else:
        strata = _tileable_noise(rng, (H, W), (int(WALL_TILE_M[1] * 3), 3)) * 0.18
        shade = 1.0 + strata + 0.16 * fine
    rgb = np.asarray(tint, dtype=np.float64)[None, None, :] * shade[..., None]
    if wet:
        ys = (np.arange(H) + 0.5) * m
        edge = 0.75 + 0.25 * _tileable_noise(rng, (1, W), (1, int(WALL_TILE_M[0] * 2)))[0]
        t = np.clip((ys[:, None] - edge[None, :] + 0.15) / 0.3, 0.0, 1.0)
        wet_k = 1.0 - (1.0 - t) * 0.45
        rgb = rgb * wet_k[..., None] * np.where(t[..., None] < 1.0, np.array([0.92, 0.97, 0.88]), 1.0)
    img = (rgb.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)[::-1]   # image row 0 is the top
    return PILImage.fromarray(img, "RGB")


# ── terrain texture bake ─────────────────────────────────────────────────────────

def bake_terrain_texture(splat, height_map: np.ndarray, half: float, size: int,
                         height_blend_sharpness: float = 4.0,
                         pano_uv_at=None, skip_equirect: bool = False, lowpass: bool = None,
                         cone: dict | None = None) -> PILImage.Image:
    """TerrainSplat.shader evaluated on a top-down grid: blend maps at the grid UV,
    tiled layers at uv * tile_factor, the equirect layer at the panorama UV the
    mesh carries (TEXCOORD_1, what Unity samples; `pano_uv_at(X, Z) -> (u, v)`
    interpolated from the mesh) or, without it, at the texel's own analytic
    direction from the camera; height-biased weights, macro colour on the tiled
    layers. Row 0 is Z = -half (the server's canvas convention)."""
    us = (np.arange(size, dtype=np.float64) + 0.5) / size
    U, V = np.meshgrid(us, us)  # V: row 0 at z = -half
    X = (U - 0.5) * 2.0 * half
    Z = (V - 0.5) * 2.0 * half
    hm_h, hm_w = height_map.shape
    Y = map_coordinates(height_map, [(V * (hm_h - 1)).ravel(), (U * (hm_w - 1)).ravel()], order=1, mode="nearest").reshape(size, size)

    def sample(img: PILImage.Image, u, v, wrap: bool):
        arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        if wrap:
            cols = np.mod(u, 1.0) * w - 0.5
            rows = np.mod(v, 1.0) * h - 0.5
            mode = "wrap"
        else:
            cols = u * (w - 1)
            rows = v * (h - 1)
            mode = "nearest"
        out = np.stack([
            map_coordinates(arr[..., c], [rows.ravel(), cols.ravel()], order=1, mode=mode).reshape(u.shape)
            for c in range(4)
        ], axis=-1)
        return out

    layers = list(splat.layers)
    weights = []
    for i in range(len(layers)):
        bm = splat.blend_maps[i // 4] if i // 4 < len(splat.blend_maps) else None
        if bm is None:
            weights.append(np.zeros((size, size), dtype=np.float32))
            continue
        weights.append(sample(bm, U, V, wrap=False)[..., i % 4])

    albedo_eq = np.zeros((size, size, 3), dtype=np.float32)
    albedo_tiled = np.zeros((size, size, 3), dtype=np.float32)
    biased = []
    texs = []
    for i, layer in enumerate(layers):
        if layer.equirect:
            if pano_uv_at is not None:
                u, v = pano_uv_at(X, Z)
            else:
                lon = np.arctan2(X, Z)
                lat = np.arctan2(Y, np.sqrt(X ** 2 + Z ** 2).clip(1e-6))
                u = (lon + np.pi) / (2.0 * np.pi)
                v = 0.5 - lat / np.pi
            tex = sample(layer.tile, u, v, wrap=True)
            tex[..., 3] = 1.0
        else:
            tf = float(layer.tile_factor)
            # A tile repeating every few metres sampled every ~20 cm aliases (Paris's checker,
            # Rainier's pale curved streaks): its low frequencies only, the detail comes back per
            # fragment (docs/viewer/terrain.glsl, terrain_detail_texture).
            if TERRAIN_DETAIL["on"] if lowpass is None else lowpass:
                # ... laid with hex tiling, as terrain.glsl lays the detail: the low frequencies
                # of a tile (a soft blotch, a seam) would still repeat every few metres.
                src = _tile_lowpass(layer.tile, layer.tile.size[0] * tf / size)
                tex = hex_sample(lambda img_, u_, v_: sample(img_, u_, v_, wrap=True), src, U * tf, V * tf)
            else:
                tex = sample(layer.tile, U * tf, V * tf, wrap=True)
        texs.append(tex)
        biased.append(weights[i] * np.power(tex[..., 3] + 1e-4, height_blend_sharpness))
    total = sum(biased) + 1e-4
    albedo_plain = np.zeros((size, size, 3), dtype=np.float32)  # tiled, no macro (near plate)
    for i, layer in enumerate(layers):
        w = (biased[i] / total)[..., None]
        if layer.equirect:
            albedo_eq += texs[i][..., :3] * w
        elif not getattr(layer, "macro", True):
            albedo_plain += texs[i][..., :3] * w
        else:
            albedo_tiled += texs[i][..., :3] * w

    macro_mod = np.ones((size, size, 3), dtype=np.float32)
    macro = getattr(splat, "macro", None)
    strength = float(getattr(splat, "macro_strength", 0.0) or 0.0)
    if macro is not None and strength > 0.0:
        mean = np.asarray(getattr(splat, "macro_mean", None) or (0.5, 0.5, 0.5), dtype=np.float32)
        m = sample(macro, U, V, wrap=False)[..., :3]
        macro_mod = 1.0 + strength * (m / np.maximum(mean, 0.02) - 1.0)
    if skip_equirect:
        # The tiled layers only, renormalised among themselves: the panorama is
        # alpha-blended over this in a second pass with its own weight, which
        # performs the lerp the shader does.
        # No-macro layers (the near-ground plate) are drawn in their own overlay
        # pass at their own texel size, like the panorama; leave them out here.
        base = [i for i, l in enumerate(layers) if not l.equirect and getattr(l, "macro", True)]
        raw = sum(biased[i] for i in base) if base else np.zeros((size, size), dtype=np.float32)
        tiled_total = raw + 1e-4
        albedo = np.zeros((size, size, 3), dtype=np.float32)
        if TERRAIN_DETAIL["on"] and macro is not None and strength > 0.0:
            # The tiles carry the photographed colour of their region already (they are
            # coloured from it), so multiplying the macro map over them tinted twice -- the
            # pale bands and dark blotches on Paris's banks -- and outside the photographed
            # cone the macro map is only each region's fill colour, flat polygons with hard
            # edges. Inside the cone the photograph's low frequencies replace the tiles'; outside
            # it the tiles stand, varied by a world-space noise (macro variation).
            for i in base:
                albedo += texs[i][..., :3] * (biased[i] / tiled_total)[..., None]
            m = sample(macro, U, V, wrap=False)[..., :3]
            trust = np.clip(strength, 0.0, 1.0) * (cone_trust(X, Y, Z, cone) if cone else np.ones(X.shape, np.float32))
            t = np.broadcast_to(np.asarray(trust, dtype=np.float32), X.shape)[..., None]
            albedo = albedo * (1.0 - t) + m * t
            albedo = albedo * macro_variation(X, Z)[..., None]
        else:
            for i in base:
                albedo += texs[i][..., :3] * macro_mod * (biased[i] / tiled_total)[..., None]
        # Where no tiled layer has weight (the panorama's or the plate's alone) the
        # renormalised sum is black, and the overlays drawn over it are not opaque
        # everywhere (their weights fall off, their vertex alpha is interpolated):
        # Shark Fin's ground showed black seams and holes through them. Those texels
        # take the nearest supported texel's colour.
        support = raw > 0.02
        if support.any() and not support.all():
            from scipy.ndimage import distance_transform_edt, gaussian_filter
            _, (ri, ci) = distance_transform_edt(~support, return_indices=True)
            fill = gaussian_filter(albedo[ri, ci], (6.0, 6.0, 0.0))
            k = np.clip(raw / 0.02, 0.0, 1.0)[..., None]
            albedo = albedo * k + fill * (1.0 - k)
        return PILImage.fromarray((albedo.clip(0, 1) * 255).astype(np.uint8), "RGB")
    albedo = albedo_eq + albedo_plain + albedo_tiled * macro_mod
    return PILImage.fromarray((albedo.clip(0, 1) * 255).astype(np.uint8), "RGB")


def bake_terrain_pbr(splat, height_map: np.ndarray, half: float, size: int,
                     height_blend_sharpness: float = 4.0, plate_layers: bool = False):
    """The layers' packed PBR detail (see SplatLayer.pbr) blended over the same
    top-down grid as bake_terrain_texture: (normal RGB image, occlusion RGB
    image), or None when no layer has any. plate_layers=False leaves the no-macro
    layers out (they are drawn as their own overlays); the panorama layer counts
    as flat. Normals keep the tile's own encoding, which is also the bake's:
    image rows run with the tile's rows."""
    layers = list(splat.layers)
    if not any(getattr(l, "pbr", None) is not None for l in layers):
        return None
    us = (np.arange(size, dtype=np.float64) + 0.5) / size
    U, V = np.meshgrid(us, us)

    def sample(img, u, v, wrap):
        arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        if wrap:
            cols, rows, mode = np.mod(u, 1.0) * w - 0.5, np.mod(v, 1.0) * h - 0.5, "wrap"
        else:
            cols, rows, mode = u * (w - 1), v * (h - 1), "nearest"
        return np.stack([map_coordinates(arr[..., c], [rows.ravel(), cols.ravel()], order=1, mode=mode).reshape(u.shape)
                         for c in range(4)], axis=-1)

    acc = np.zeros((size, size, 4), dtype=np.float32); wsum = np.zeros((size, size), dtype=np.float32)
    for i, layer in enumerate(layers):
        if not plate_layers and not getattr(layer, "macro", True):
            continue
        bm = splat.blend_maps[i // 4] if i // 4 < len(splat.blend_maps) else None
        if bm is None:
            continue
        w = sample(bm, U, V, wrap=False)[..., i % 4]
        if layer.equirect:
            pbr = np.zeros((size, size, 4), dtype=np.float32); pbr[..., :2] = 0.5; pbr[..., 2] = 1.0
            tex_a = np.ones((size, size), dtype=np.float32)
        else:
            tf = float(layer.tile_factor)
            lp = (lambda img: _tile_lowpass(img, img.size[0] * tf / size)) if TERRAIN_DETAIL["on"] else (lambda img: img)
            smp = (lambda img_: hex_sample(lambda a_, u_, v_: sample(a_, u_, v_, wrap=True), lp(img_), U * tf, V * tf)) \
                if TERRAIN_DETAIL["on"] else (lambda img_: sample(img_, U * tf, V * tf, wrap=True))
            tex_a = smp(layer.tile)[..., 3]
            if getattr(layer, "pbr", None) is not None:
                pbr = smp(layer.pbr)
            else:
                pbr = np.zeros((size, size, 4), dtype=np.float32); pbr[..., :2] = 0.5; pbr[..., 2] = 1.0
        b = w * np.power(tex_a + 1e-4, height_blend_sharpness)
        acc += pbr * b[..., None]; wsum += b
    acc /= np.maximum(wsum, 1e-4)[..., None]
    nxy = acc[..., :2] * 2.0 - 1.0
    nz = np.sqrt(np.clip(1.0 - (nxy ** 2).sum(-1), 0.0, 1.0))
    normal = np.concatenate([nxy, nz[..., None]], axis=-1) * 0.5 + 0.5
    occ = np.repeat(acc[..., 2:3], 3, axis=-1)
    to_img = lambda a: PILImage.fromarray((a.clip(0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")
    return to_img(normal), to_img(occ)


def hex_sample(sample, img, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """img sampled at (u, v) (tile periods) with hex tiling, as terrain.glsl's td_hex: each
    hexagonal patch takes the tile at its own offset, the three patches round a point blended
    so the contrast about the tile's mean stays (no quarter turns: low frequencies only)."""
    st_x, st_y = u * 3.4641016, v * 3.4641016
    sk_x, sk_y = st_x - 0.57735027 * st_y, 1.15470054 * st_y
    bx, by = np.floor(sk_x), np.floor(sk_y)
    fx, fy = sk_x - bx, sk_y - by
    z = 1.0 - fx - fy
    s_ = (z < 0.0).astype(np.float64)
    s2 = 2.0 * s_ - 1.0
    ws = [-z * s2, s_ - fy * s2, s_ - fx * s2]
    verts = [(bx + s_, by + s_), (bx + s_, by + 1.0 - s_), (bx + 1.0 - s_, by + s_)]
    ws = [w ** 3 for w in ws]
    tot = ws[0] + ws[1] + ws[2]
    ws = [w / tot for w in ws]
    mean = np.asarray(img.convert("RGBA"), dtype=np.float32).reshape(-1, 4).mean(axis=0) / 255.0
    acc = 0.0
    for w, (vx, vy) in zip(ws, verts):
        h = np.mod(np.sin(vx * 127.1 + vy * 311.7) * 43758.5453, 1.0)
        g = np.mod(np.sin(vx * 269.5 + vy * 183.3) * 43758.5453, 1.0)
        acc = acc + w[..., None] * (sample(img, u + h, v + g) - mean)
    norm = np.sqrt(ws[0] ** 2 + ws[1] ** 2 + ws[2] ** 2)[..., None]
    return (mean + acc / norm).astype(np.float32)


def cone_trust(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, cone: dict) -> np.ndarray:
    """1 where a terrain point (grid metres, the camera at the origin, +Z the photo's
    direction) is seen in the photograph, 0 outside, feathered over `feather` degrees."""
    lon = np.degrees(np.arctan2(X, Z))
    lat = np.degrees(np.arctan2(Y, np.sqrt(X ** 2 + Z ** 2) + 1e-6))
    f = float(cone.get("feather", 3.0))
    def ss(e):
        t = np.clip((e + f) / (2.0 * f), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
    a = ss(float(cone["hfov"]) / 2.0 - np.abs(lon))
    b = ss(float(cone["vfov"]) / 2.0 - np.abs(lat + float(cone.get("pitch", 0.0))))
    return (a * b).astype(np.float32)


def macro_variation(X: np.ndarray, Z: np.ndarray, amount: float = 0.10, seed: int = 11) -> np.ndarray:
    """A gentle world-space brightness variation (two octaves of value noise, ~7 m and ~25 m),
    so a region's tiles do not lie flat over tens of metres."""
    from scipy.ndimage import map_coordinates as mc
    rng = np.random.default_rng(seed)
    out = np.ones(X.shape, dtype=np.float32)
    for cell, amp in ((7.0, amount), (25.0, amount)):
        n = rng.random((256, 256)).astype(np.float32)
        # grid-wrap (scipy's "wrap" jumps at coordinate 0 with a cubic spline: a cross through
        # the grid's centre), offset to positive coordinates
        out += amp * (mc(n, [Z / cell + 512.0, X / cell + 512.0], order=3, mode="grid-wrap") - 0.5) * 2.0
    return out


# Terrain detail (docs/viewer/terrain.glsl): the base bake keeps each tiled layer's low
# frequencies (_tile_lowpass, at the bake's texel), and the high frequencies come back per
# fragment from a detail texture -- one channel per tiled layer, its luminance over its own
# low-pass (0.5 = no change) -- laid with hex tiling and triplanar projection, weighted by the
# layers' blend weights at each vertex (COLOR_0 rgb here, the bundle's _DETAILW). The same
# texture, weights and numbers go into the web bundle (export-web-scene) and Unity.
TERRAIN_DETAIL = {"on": os.environ.get("RENDER_TERRAIN_DETAIL", "1") != "0", "gain": float(os.environ.get("RENDER_TERRAIN_DETAIL_GAIN", "1.0")), "size": 1024}
_LOWPASS_CACHE: dict = {}


def _tile_lowpass(tile: PILImage.Image, px_per_texel: float) -> PILImage.Image:
    """The tile blurred to what a bake texel covering px_per_texel of its pixels can hold
    (wrapping, so it still tiles)."""
    sigma = 0.6 * float(px_per_texel)
    if sigma < 0.75:
        return tile
    key = (id(tile), round(sigma, 2))
    hit = _LOWPASS_CACHE.get(key)
    if hit is not None and hit[0] is tile:
        return hit[1]
    from scipy.ndimage import gaussian_filter
    arr = np.asarray(tile.convert("RGBA"), dtype=np.float32)
    out = np.stack([gaussian_filter(arr[..., c], sigma, mode="wrap") for c in range(4)], axis=-1)
    img = PILImage.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGBA")
    _LOWPASS_CACHE[key] = (tile, img)
    return img


def detail_layers(splat) -> list[int]:
    """The tiled layers the base bake draws (not the panorama, not the near-ground plate),
    at most three: the detail texture's channels."""
    return [i for i, l in enumerate(splat.layers) if not l.equirect and getattr(l, "macro", True)][:3]


def terrain_detail_texture(splat, half: float, bake_size: int):
    """(RGB image, period m, layer indices): each detail layer's linear luminance over its
    low-pass at the bake's texel (the frequencies the bake leaves out), / 2, one channel each,
    resampled to one common period (the finest layer's repeat)."""
    from scipy.ndimage import gaussian_filter
    idx = detail_layers(splat)
    if not idx:
        return None
    size = int(TERRAIN_DETAIL["size"])
    tf_ref = max(float(splat.layers[i].tile_factor) for i in idx)
    period = 2.0 * half / tf_ref
    sigma = 0.6 * size * tf_ref / float(bake_size)       # the bake's texel in detail pixels
    out = np.full((size, size, 3), 0.5, dtype=np.float32)
    for c, i in enumerate(idx):
        layer = splat.layers[i]
        tile = layer.tile.convert("RGB")
        own = 2.0 * half / float(layer.tile_factor)       # this layer's repeat (m)
        if own > period * 1.01:
            # A coarser layer: the part of its tile one common period covers.
            w = max(8, int(round(tile.size[0] * period / own)))
            tile = tile.crop((0, 0, w, w))
        tile = tile.resize((size, size), PILImage.LANCZOS)
        a = np.asarray(tile, dtype=np.float32) / 255.0
        lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
        lum = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        low = gaussian_filter(lum, sigma, mode="wrap")
        out[..., c] = np.clip(lum / np.maximum(low, 1e-3), 0.0, 2.0) * 0.5
    img = PILImage.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")
    return img, period, idx


def terrain_detail_weights(splat, half: float, x: np.ndarray, z: np.ndarray, idx: list[int]) -> np.ndarray:
    """The detail layers' blend weights at world (x, z) (server frame, m), renormalised over
    the layers the base bake draws (it renormalises over them too): N x 3."""
    base = [i for i, l in enumerate(splat.layers) if not l.equirect and getattr(l, "macro", True)]
    u = ((np.asarray(x, dtype=np.float64) + half) / (2.0 * half)).clip(0.0, 1.0)
    v = ((np.asarray(z, dtype=np.float64) + half) / (2.0 * half)).clip(0.0, 1.0)
    w = {}
    for i in base:
        bm = splat.blend_maps[i // 4] if i // 4 < len(splat.blend_maps) else None
        if bm is None:
            w[i] = np.zeros(len(u)); continue
        arr = np.asarray(bm.convert("RGBA"), dtype=np.float32)[..., i % 4] / 255.0
        h, wd = arr.shape
        w[i] = map_coordinates(arr, [v * (h - 1), u * (wd - 1)], order=1, mode="nearest")
    total = sum(w.values()) if w else np.zeros(len(u))
    out = np.zeros((len(u), 3), dtype=np.float32)
    for c, i in enumerate(idx):
        out[:, c] = np.where(total > 1e-4, w.get(i, 0.0) / np.maximum(total, 1e-4), 1.0 / max(len(idx), 1))
    return out


def baked_pano_uv_sampler(vertices: np.ndarray, uv: np.ndarray):
    """Interpolates the mesh's per-vertex panorama UV (glTF V, 0 = image bottom)
    over the top-down grid. U wraps at the longitude seam, so it is interpolated as
    an angle (cos, sin); V is interpolated directly and returned as an image row
    fraction (0 = top), the convention bake_terrain_texture samples with."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    xz = vertices[:, [0, 2]]
    ang = uv[:, 0] * 2.0 * np.pi
    values = np.stack([np.cos(ang), np.sin(ang), 1.0 - uv[:, 1]], axis=-1)
    linear = LinearNDInterpolator(xz, values)
    nearest = NearestNDInterpolator(xz, values)

    def at(X, Z):
        pts = np.stack([X.ravel(), Z.ravel()], axis=-1)
        out = linear(pts)
        missing = np.isnan(out[:, 0])
        if missing.any():
            out[missing] = nearest(pts[missing])
        u = (np.arctan2(out[:, 1], out[:, 0]) / (2.0 * np.pi)) % 1.0
        v = out[:, 2]
        return u.reshape(X.shape), v.reshape(X.shape)
    return at


# ── scene assembly ───────────────────────────────────────────────────────────────

# --wireframe: the triangle edges drawn over the frame, one colour per kind of
# geometry (the grass blades are left out: 60 000 tufts are a solid sheet of lines).
WIRE_COLOURS = {
    "terrain": (255, 255, 255),
    "water": (0, 225, 255),
    "backdrop": (255, 70, 230),
    "formation": (120, 255, 90),
    "object": (255, 225, 0),
    "card": (255, 140, 0),
    "billboard": (255, 60, 60),
    "wall": (190, 190, 255),
}


def render_wire(renderer, ps, node_colours: dict) -> tuple[np.ndarray, np.ndarray]:
    """The scene's triangle edges, each node in its flat colour, and their depth.
    pyrender's segmentation pass gives the flat colours and skips the lights, but
    fills the triangles and culls back faces whatever the flags say, so for this one
    pass its polygon mode is lines and its culling is off."""
    import pyrender.renderer as pr
    from OpenGL import GL
    real_mode, real_enable = pr.glPolygonMode, pr.glEnable
    pr.glPolygonMode = lambda face, mode: real_mode(face, GL.GL_LINE)
    pr.glEnable = lambda cap: GL.glDisable(cap) if cap == GL.GL_CULL_FACE else real_enable(cap)
    try:
        return renderer.render(ps, flags=pyrender.RenderFlags.SEG, seg_node_map=node_colours)
    finally:
        pr.glPolygonMode, pr.glEnable = real_mode, real_enable
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)


def render_coverage(renderer, ps) -> np.ndarray:
    """Every node flat white, multisampled: each pixel's grey is how much of it the
    geometry covers. Culling off, as for the wireframe: the backdrop and the cards are
    double-sided and the segmentation pass culls back faces whatever the flags say."""
    import pyrender.renderer as pr
    from OpenGL import GL
    real_enable = pr.glEnable
    pr.glEnable = lambda cap: GL.glDisable(cap) if cap == GL.GL_CULL_FACE else real_enable(cap)
    try:
        white, _ = renderer.render(ps, flags=pyrender.RenderFlags.SEG,
                                   seg_node_map={n: (255, 255, 255) for n in ps.mesh_nodes})
        return np.asarray(white)
    finally:
        pr.glEnable = real_enable


def wire_overlay(frame: np.ndarray, seg: np.ndarray, wire_depth: np.ndarray, depth: np.ndarray,
                 alpha: float = 0.6, legend: bool = True) -> PILImage.Image:
    """`frame` with the wireframe pass drawn over it. An edge is drawn where it is
    the nearest surface: its depth is the solid pass's depth at that pixel (within
    1%), or there is nothing solid there (the cut-out part of a card or billboard
    quad, which is geometry all the same)."""
    on = (wire_depth > 0.0) & ((depth <= 0.0) | (wire_depth <= depth * 1.01 + 0.02))
    out = frame.astype(np.float32)
    out[on] = out[on] * (1.0 - alpha) + seg[..., :3][on].astype(np.float32) * alpha
    img = PILImage.fromarray(out.clip(0, 255).astype(np.uint8), "RGB")
    if legend:
        d = ImageDraw.Draw(img)
        x, y = 8, img.height - 16
        for name, colour in WIRE_COLOURS.items():
            w = int(d.textlength(name)) + 22
            d.rectangle((x - 3, y - 3, x + w - 6, y + 12), fill=(0, 0, 0))
            d.rectangle((x, y + 1, x + 8, y + 9), fill=colour)
            d.text((x + 12, y - 1), name, fill=(255, 255, 255))
            x += w
    return img


class SceneBuilder:
    def __init__(self, context, scene: dict, args, log):
        self.context = context
        self.scene = scene
        self.args = args
        self.log = log
        self._trimesh_cache: dict[str, trimesh.Trimesh | None] = {}
        self._image_cache: dict[str, PILImage.Image | None] = {}

    def _mesh_height(self, key) -> float:
        """The Y extent of a mesh in its own units (1 when it cannot be read)."""
        cache = self.__dict__.setdefault("_mesh_heights", {})
        if key not in cache:
            tm = self.trimesh_for(key) if key else None
            h = float(tm.extents[1]) if tm is not None and len(tm.vertices) else 1.0
            cache[key] = h if h > 1e-6 else 1.0
        return cache[key]

    def trimesh_for(self, key: str) -> trimesh.Trimesh | None:
        if key not in self._trimesh_cache:
            m = self.context.input_mesh(key)
            if m is not None and m.is_cell_atlas():
                m = self._chart_atlas(key, m)
            self._trimesh_cache[key] = m.mesh if m is not None else None
            if m is None:
                self.log(f"  missing mesh {key}")
        return self._trimesh_cache[key]

    def _chart_atlas(self, key: str, m):
        """A reconstructed mesh from before 2026-11, textured one triangle per atlas
        cell, laid out again in charts (Mesh.chart_atlas) with its unseen surface
        lifted toward its crop's darker quantiles (Mesh.lift_dark_tail) -- what Panorama
        Asset Generation now writes. The mips of a per-cell atlas average unrelated
        triangles: dark seams along Paris's hulls, black stripes on Shark Fin's rock.
        Cached under cache/chart-atlas by the asset's content."""
        import hashlib
        from scene.mesh import Mesh
        tm = m.mesh
        h = hashlib.sha1(b"chart-atlas-1")
        h.update(np.ascontiguousarray(tm.vertices, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(tm.visual.uv, dtype=np.float64).tobytes())
        h.update(tm.visual.material.baseColorTexture.tobytes())
        path = ROOT / "cache" / "chart-atlas" / f"{key}-{h.hexdigest()[:16]}.glb"
        if path.is_file():
            try:
                return Mesh.load(path)
            except Exception as exc:
                self.log(f"  {key}: cached chart atlas unreadable ({exc}), rebuilt")
        try:
            out = m.chart_atlas()
            base = re.sub(r"_(physics|v\d+|lod\d+)$", "", key)
            crop = Path(self.args.run_dir) / "Panorama Asset Generation" / "build" / base / "output.png"
            lifted = out.lift_dark_tail(PILImage.open(crop)) if crop.is_file() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            out.save(path)
            self.log(f"  {key}: per-cell atlas laid out in charts"
                     + (f", darker quarter lifted {lifted[0]:.0f} -> {lifted[1]:.0f}" if lifted else ""))
            return Mesh.load(path)
        except Exception as exc:
            self.log(f"  {key}: chart atlas failed ({type(exc).__name__}: {exc}), per-cell atlas kept")
            return m

    def _water_photo(self, key: str, tm: trimesh.Trimesh, colour, pose: np.ndarray | None = None) -> tuple | None:
        """The water sheet wearing the photographed water (server:
        pipeline.terrain.water_photo): the mesh's TEXCOORD_1 samples the object-free
        panorama. Its alpha is 1 where the photograph shows water; elsewhere its RGB is
        the nearby water's colour carried outward, which is what this draws there (the
        sheet's single colour factor against a photographed sea reads as a stain).
        The photograph carries its own light (the water's colour is mostly the sky it
        mirrors), so it is drawn as emission, like the photographed backdrops, on a
        fully rough surface: the photograph has the sun's glint where the sun put it,
        and a second one from the scene's light was the glitter column down Shark
        Fin's cove. None when the mesh has no second UV set or no texture: the caller
        draws the flat sheet as before."""
        m = self.context.input_mesh(key)
        uv = getattr(m, "extra_uv", None)
        if uv is None or len(uv) != len(tm.vertices):
            return None
        if not hasattr(self, "_water_photo_tex"):
            tex = getattr(m, "preview_image", None) if getattr(m, "preview_overlay", False) else None
            if tex is None:
                tex = self.image_for("water_photo_texture")
            self._water_photo_tex = self._harmonise_cone_edge(edge_colour(self.context, self._fill_hidden_water(self._water_inlay(tex)), "water", self.log)) if tex is not None else None
            if self._water_photo_tex is not None and pose is not None and getattr(self.args, "animate", 0):
                self._water_photo_tex = self._erase_photographed_wakes(self._water_photo_tex, tm, np.asarray(uv), pose)
        if self._water_photo_tex is None:
            return None
        out = trimesh.Trimesh(vertices=np.asarray(tm.vertices), faces=np.asarray(tm.faces), process=False)
        out.visual = trimesh.visual.TextureVisuals(uv=np.asarray(uv, dtype=np.float64))
        return out, material_for(out, image=self._water_photo_tex, unlit=True, roughness=1.0)

    def _backdrop_off_the_sea(self, tm: trimesh.Trimesh) -> trimesh.Trimesh:
        """At sea, the far-field backdrop without its faces that look at open water. The
        shell stands the far sea up as a strip at the horizon (far, not sky), at its own
        radius and height: it met neither the water sheet nor the sky's horizon and showed
        as a grey band right of Shark Fin's fin. The sea there is the water sheet, the
        water apron and the sky dome's sea under the horizon (sky_with_sea). A face goes
        when the panorama pixel it shows (its texture column, its elevation from the
        capture point) is typed water."""
        if (((self.scene.get("motion") or {}).get("water") or {}).get("kind")) != "sea":
            return tm
        try:
            from pipeline.pipeline_context import ContextKey
            from pipeline.panorama_segmentation.panorama_region_result import RegionType
        except Exception:                            # noqa: BLE001
            return tm
        tmap = self.context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN) or self.context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
        uv = getattr(tm.visual, "uv", None)
        if tmap is None or uv is None or len(uv) != len(tm.vertices):
            return tm
        t = np.rint(np.asarray(tmap.depth)).astype(np.int64)
        Ht, Wt = t.shape
        f = np.asarray(tm.faces)
        v = np.asarray(tm.vertices, dtype=np.float64)
        lat = np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2]))
        col = np.clip((np.mod(np.asarray(uv, dtype=np.float64)[:, 0], 1.0) * Wt).astype(np.int64), 0, Wt - 1)
        row = np.clip(((0.5 - lat / np.pi) * Ht).astype(np.int64), 0, Ht - 1)
        # A face with any corner on open water goes (by its centre alone, a saw-tooth of
        # half-faces was left along the sea's edge).
        sea = (t[row, col] == int(RegionType.WATER))[f].any(axis=1)
        if not sea.any() or sea.all():
            return tm
        out = trimesh.Trimesh(vertices=v, faces=f[~sea], process=False)
        out.visual = tm.visual.copy()
        if hasattr(tm, "vertex_normals"):
            out.vertex_normals = tm.vertex_normals
        self.log(f"  backdrop: {int(sea.sum())} of {len(f)} faces over open water dropped")
        return out

    def _water_inlay(self, tex: PILImage.Image) -> PILImage.Image:
        """The water texture at the photograph's resolution inside the photographed cone
        (util.captured_cone.inlay_photo): it is built from the object-free panorama, 4096 px
        round the sphere, half the photograph's resolution there, and the river's and the
        sea's photographed ripples drew soft. Only where the texture is water (alpha) and
        nothing was removed (the foreground mask: the boats stay out). The fills and the wake
        erasure that follow work at whatever size they are given."""
        if os.environ.get("RENDER_WATER_INLAY", "1") == "0":
            return tex
        try:
            from pipeline.pipeline_context import ContextKey
            from util.captured_cone import captured_cone_from_context, inlay_photo
            rgba = tex.convert("RGBA")
            W, H = rgba.size
            photo = self.context.input_image(ContextKey.INPUT)
            cone = captured_cone_from_context(self.context, W, H)
            if photo is None or cone is None or cone.scale_gain() <= 1.05:
                return tex
            keep = np.asarray(rgba)[..., 3] > 127
            removed = self.context.input_image(ContextKey.PANORAMA_FOREGROUND_MASK)
            if removed is not None:
                keep &= np.asarray(removed.image.convert("L").resize((W, H), PILImage.NEAREST)) <= 127
            # 0.5 deg at the banks and the removed boats; 6 at the cone's own edges, where the
            # photographed water (bluer, finer) meets the outpainted water: at 0.5 its block
            # drew as a straight-edged rectangle on the river (Paris r5).
            hi = inlay_photo(rgba.convert("RGB"), photo.image, cone, keep=keep, max_width=8192, feather_deg=0.5,
                             edge_feather_deg=6.0)
            hi.putalpha(rgba.getchannel("A").resize(hi.size, PILImage.BILINEAR))
            self.log(f"  water: photograph inlaid at its resolution ({W} -> {hi.width} px round the sphere)")
            return hi
        except Exception as exc:                     # noqa: BLE001 -- the texture as it was
            self.log(f"  water: no photo inlay ({exc})")
            return tex

    def _fill_hidden_water(self, tex: PILImage.Image) -> PILImage.Image:
        """The water texture where the photograph shows no water of its own -- a bank,
        a rock, a removed object (alpha under 0.5, or under the foreground masks): the
        sheet runs on there and shows wherever the 3D object is smaller than what was
        removed or the view moves. The pipeline fills it with the nearby water's carried
        colour and ripple, which beside Shark Fin's fin was a pale slab (the mean of the
        splash, the rocks and the inpainting's fill) with the fin's ghost in it. Here each
        such texel takes open water from its own panorama row, mirrored across the
        nearest edge (water_photo's mirror fill), from texels that look like the row's
        water: not surf, not rock (within the row's usual spread of the median). The
        result keeps the RGBA texture's alpha."""
        rgba = np.asarray(tex.convert("RGBA"), dtype=np.float32)
        rgb, alpha = rgba[..., :3].copy(), rgba[..., 3] / 255.0
        H, W = alpha.shape
        try:
            from pipeline.pipeline_context import ContextKey
            from pipeline.terrain.water_photo import _mask, _mirror_fill
        except Exception as exc:                     # noqa: BLE001
            self.log(f"  water: hidden water kept ({exc})")
            return tex
        import cv2
        bad = alpha < 0.5
        near = np.zeros_like(bad)
        for k in (ContextKey.PANORAMA_FOREGROUND_OCCLUDER_MASK, ContextKey.PANORAMA_FOREGROUND_MASK):
            fg = _mask(self.context.input_image(k), W, H)
            if fg is not None:
                bad |= cv2.dilate(fg.astype(np.uint8), np.ones((2 * max(2, W // 512) + 1,) * 2, np.uint8)) > 0
                near = cv2.dilate(fg.astype(np.uint8), np.ones((2 * max(8, W // 64) + 1,) * 2, np.uint8)) > 0
                break
        good = ~bad
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        like = np.zeros_like(good)
        for r in np.flatnonzero(good.sum(axis=1) >= 24):
            g = good[r]
            med = np.median(rgb[r, g], axis=0)
            dev = np.abs(rgb[r] - med).max(axis=1)
            spread = np.median(dev[g]) * 2.5 + 6.0
            like[r] = g & (dev < spread) & (np.abs(lum[r] - np.median(lum[r, g])) < spread)
        # Around a removed object, what does not look like the row's water is the
        # inpainting's fill (the pale ghost of Shark Fin's fin on the horizon beside it).
        bad |= near & ~like
        like &= ~bad
        if like.sum() < 500 or not bad.any():
            return tex
        filled, have, _near, _far = _mirror_fill(rgb, like)
        take = bad & have
        wgt = cv2.GaussianBlur(take.astype(np.float32), (0, 0), max(1.5, W / 1400.0))
        wgt = np.maximum(wgt, cv2.erode(take.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32))[..., None]
        out = rgb * (1.0 - wgt) + filled * wgt
        self.log(f"  water: {int(take.sum())} texels the photograph shows no water on filled from their rows' open water")
        return PILImage.fromarray(np.dstack([np.clip(out, 0, 255), alpha * 255.0]).astype(np.uint8), "RGBA")

    def _harmonise_cone_edge(self, tex: PILImage.Image) -> PILImage.Image:
        """The water texture with no edge where the photograph ends. Inside the
        photographed cone it is the photograph; outside, the outpainting, whose ripple
        is finer and fainter: the cone's edges showed on the water as straight seams,
        a rectangle round the photographed river (Paris, left of the tour boat). Past
        each edge the photograph's own ripple (the high frequencies, mirrored across
        the edge, where the mirror lands on water) takes the outpainting's place,
        fading out over ~2 degrees, so the ripple runs on from the photograph and changes
        gradually. The low frequencies are the pipeline's (already blended there)."""
        rgba = np.asarray(tex.convert("RGBA"), dtype=np.float32)
        rgb, alpha = rgba[..., :3], rgba[..., 3] / 255.0
        H, W = alpha.shape
        try:
            from util.captured_cone import captured_cone_from_context
            cone = captured_cone_from_context(self.context, W, H)
        except Exception as exc:                     # noqa: BLE001
            self.log(f"  water: cone edge kept ({exc})")
            cone = None
        if cone is None:
            return tex.convert("RGB")
        import cv2
        (u0, u1), (v0, v1) = cone.u_range, cone.v_range
        u0, u1 = max(int(round(u0)), 0), min(int(round(u1)), W - 1)
        v0, v1 = max(int(round(v0)), 0), min(int(round(v1)), H - 1)
        if u1 - u0 < 16 or v1 - v0 < 16:
            return tex.convert("RGB")
        sig = max(1.5, W / 1400.0)
        low = cv2.GaussianBlur(rgb, (0, 0), sig)
        high = rgb - low
        u = np.arange(W, dtype=np.float64); v = np.arange(H, dtype=np.float64)
        # Mirror of each column / row into the cone (reflect at the edge, then clamp).
        mu = np.where(u < u0, 2 * u0 - u, np.where(u > u1, 2 * u1 - u, u)).clip(u0, u1).astype(np.int64)
        mv = np.where(v < v0, 2 * v0 - v, np.where(v > v1, 2 * v1 - v, v)).clip(v0, v1).astype(np.int64)
        du = np.maximum(np.maximum(u0 - u, u - u1), 0.0)
        dv = np.maximum(np.maximum(v0 - v, v - v1), 0.0)
        d = np.hypot(dv[:, None], du[None, :])
        if (((self.scene.get("motion") or {}).get("water") or {}).get("kind")) == "river":
            # Nothing (surf, swell) covers the change on a river, and the mirror shows as an axis.
            out, n = carry_ripple(low, high, alpha > 0.5, u0, u1, v1, W / 360.0)
            self.log(f"  water: photographed ripple carried on past the cone's edge ({n} texels)")
            return PILImage.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
        fade = W / 180.0                              # ~2 degrees
        w = np.exp(-d / fade) * (d > 0)
        mirrored = high[mv[:, None], mu[None, :]]
        src_ok = alpha[mv[:, None], mu[None, :]] > 0.5
        w = (w * src_ok * (alpha > 0.5)).astype(np.float32)
        # The outpainting's ripple is held to the photograph's strength near the edge.
        out = low + high * (1.0 - w[..., None]) + mirrored * w[..., None]
        self.log(f"  water: photographed ripple carried past the cone's edge ({int((w > 0.05).sum())} texels)")
        return PILImage.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")

    def _erase_photographed_wakes(self, tex: PILImage.Image, tm: trimesh.Trimesh, uv: np.ndarray, pose: np.ndarray) -> PILImage.Image:
        """--animate: a boat underway leaves its photographed wake behind as it moves
        on (the white water behind Paris's tour boat stayed where the photograph has it
        while the boat sailed off). Where each boat underway lay when photographed --
        its hull and a wedge behind it, six lengths long -- the photographed water's
        foam (texels well above the water's own brightness there) is painted over from
        the water around it; water.glsl draws the wake with the boat."""
        under = [m for (_n, _p, _r, _s, m) in self.mover_nodes if m.get("type") == "floating_underway" and m.get("path")]
        if not under:
            return tex
        try:
            import cv2
            from scipy.interpolate import LinearNDInterpolator
        except ImportError as exc:
            self.log(f"  animate: photographed wakes kept ({exc})")
            return tex
        arr = np.asarray(tex.convert("RGB"))
        H, W = arr.shape[:2]
        # Each texel's place on the water: the sheet's ground plan interpolated over its uv,
        # at half resolution over the texels the sheet covers.
        v = (np.c_[np.asarray(tm.vertices), np.ones(len(tm.vertices))] @ pose.T)[:, [0, 2]]
        px = np.stack([uv[:, 0] * W, (1.0 - uv[:, 1]) * H], axis=-1)
        _, first = np.unique(np.round(px, 2), axis=0, return_index=True)
        try:
            to_world = LinearNDInterpolator(px[first], v[first])
        except Exception as exc:
            self.log(f"  animate: photographed wakes kept ({type(exc).__name__}: {exc})")
            return tex
        x0, y0 = np.floor(px.min(axis=0)).astype(int).clip(0)
        x1, y1 = np.ceil(px.max(axis=0)).astype(int)
        x1, y1 = min(x1, W), min(y1, H)
        gx, gy = np.meshgrid(np.arange(x0, x1, 2) + 1.0, np.arange(y0, y1, 2) + 1.0)
        world = to_world(np.stack([gx.ravel(), gy.ravel()], axis=-1))
        inside = np.zeros(len(world), dtype=bool)
        for m in under:
            path = np.asarray(m["path"], dtype=np.float64)
            h = path[1] - path[0]
            h /= max(float(np.linalg.norm(h)), 1e-9)
            L, B = float(m.get("_length", 10.0)), float(m.get("_beam", 3.0))
            q = world - path[0]
            s = -(q @ h)                                   # metres behind the boat's centre
            d = np.abs(q @ np.array([-h[1], h[0]]))
            inside |= np.isfinite(s) & (s > -0.6 * L) & (s < 6.5 * L) & (d < 0.5 * B + 2.5 + 0.36 * np.maximum(s - 0.5 * L, 0.0))
        small = inside.reshape(gx.shape).astype(np.uint8)
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[y0:y0 + 2 * small.shape[0]:2, x0:x0 + 2 * small.shape[1]:2] = small
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        if not mask.any():
            return tex
        # Foam: bright, colourless, and well above the water around it.
        lum = arr.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        # The water's own level around each texel (a median over ~160 texels, so a patch of
        # white water does not raise its own reference).
        small_l = cv2.resize(np.clip(lum, 0, 255).astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        around = cv2.resize(cv2.medianBlur(small_l, 41), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        sat = arr.max(axis=-1).astype(np.float32) - arr.min(axis=-1).astype(np.float32)
        # Spray is fine specks: judged on the texels' neighbourhood as well as their own.
        lum_b = cv2.GaussianBlur(lum, (0, 0), 2.0)
        foam = ((mask > 0) & ((lum > around + 14.0) | (lum_b > around + 7.0)) & (sat < 0.4 * lum + 10.0)).astype(np.uint8)
        # White water comes in patches; a ripple's glint is a speck.
        foam = cv2.morphologyEx(foam, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(foam, connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 15
        foam = cv2.dilate(keep[lab].astype(np.uint8), np.ones((11, 11), np.uint8))
        if foam.sum() == 0:
            return tex
        # Filled with the water beside it on the same row (the same distance from the
        # camera, so the same scale of ripple and the same tone), each patch from the one
        # shift whose texels are cleanest for the whole patch (a shift a texel made a
        # patchwork of blocks on the river), what that shift does not reach from the
        # next; what no shift reaches is inpainted. The seams are feathered.
        a32 = arr.astype(np.float32)
        fill = a32.copy()
        todo = foam > 0
        shifts = (90, -90, 180, -180, 270, -270, 360, -360, 450, -450)
        ncomp, comp, box, _ = cv2.connectedComponentsWithStats(foam, connectivity=8)
        for k in range(1, ncomp):
            x, y, w, h = box[k, :4]
            my, mx = np.nonzero(comp[y:y + h, x:x + w] == k)
            my, mx = my + y, mx + x
            order = sorted(shifts, key=lambda sh: (foam[my, (mx + sh) % W] > 0).mean())
            for shift in order:
                sx = (mx + shift) % W
                take = todo[my, mx] & (foam[my, sx] == 0)
                fill[my[take], mx[take]] = a32[my[take], sx[take]]
                todo[my[take], mx[take]] = False
                if not todo[my, mx].any():
                    break
        if todo.any():
            fill = np.where(todo[..., None], cv2.inpaint(np.ascontiguousarray(arr), todo.astype(np.uint8), 9, cv2.INPAINT_TELEA), fill)
        # Feathered wide: a copy's edge on the river was a straight seam.
        wgt = cv2.GaussianBlur(foam.astype(np.float32), (0, 0), 6.0)[..., None]
        wgt = np.maximum(wgt, cv2.erode(foam, np.ones((9, 9), np.uint8))[..., None].astype(np.float32))
        out = np.clip(arr.astype(np.float32) * (1.0 - wgt) + fill * wgt, 0, 255).astype(np.uint8)
        self.log(f"  animate: photographed wake of {len(under)} boat(s) underway painted over ({int(foam.sum())} texels)")
        return PILImage.fromarray(out, "RGB")

    def _water_flow_uv(self, tm: trimesh.Trimesh, pose: np.ndarray) -> np.ndarray | None:
        """The water's flow (Scene Motion's flow field) as a velocity in the photo layer's
        UV per second at each vertex: the flow in world metres per second through the
        local Jacobian of UV over world (x, z), area-weighted over the vertex's faces.
        At sea the swell's heading (in from open water); the surface drifts with it at
        0.15 m/s. None without a flow field."""
        wm = (self.scene.get("motion") or {}).get("water")
        ff = getattr(self, "_flow_field", None)
        if not wm or ff is None:
            return None
        v = (np.c_[np.asarray(tm.vertices), np.ones(len(tm.vertices))] @ pose.T)[:, [0, 2]]
        uv = np.asarray(tm.visual.uv, dtype=np.float64)
        f = np.asarray(tm.faces)
        E = np.stack([v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]], axis=-1)      # [F, 2(xz), 2(edges)]
        U = np.stack([uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]], axis=-1)
        det = E[:, 0, 0] * E[:, 1, 1] - E[:, 0, 1] * E[:, 1, 0]
        ok = np.abs(det) > 1e-9
        inv = np.zeros_like(E)
        inv[ok, 0, 0], inv[ok, 1, 1] = E[ok, 1, 1] / det[ok], E[ok, 0, 0] / det[ok]
        inv[ok, 0, 1], inv[ok, 1, 0] = -E[ok, 0, 1] / det[ok], -E[ok, 1, 0] / det[ok]
        J = U @ inv                                                                     # [F, 2(uv), 2(xz)]
        w = np.where(ok, 0.5 * np.abs(det), 0.0)
        Jv = np.zeros((len(v), 2, 2)); wv = np.zeros(len(v))
        for k in range(3):
            np.add.at(Jv, f[:, k], J * w[:, None, None]); np.add.at(wv, f[:, k], w)
        Jv /= np.maximum(wv, 1e-12)[:, None, None]
        flow = ff.sample(v[:, 0], v[:, 1])
        if wm.get("kind") == "sea":
            flow = self._water_current(tm, pose)      # the swell's heading at its drift
        return np.einsum("nij,nj->ni", Jv, flow)

    def _water_current(self, tm: trimesh.Trimesh, pose: np.ndarray) -> np.ndarray:
        """The current at each water vertex in m/s (server x, z): the flow field; at sea
        the swell's direction at a slow drift (water.glsl takes its direction for the
        fronts and its speed for the ripples it carries)."""
        ff = getattr(self, "_flow_field", None)
        if ff is None:
            return np.zeros((len(tm.vertices), 2))
        v = (np.c_[np.asarray(tm.vertices), np.ones(len(tm.vertices))] @ pose.T)[:, [0, 2]]
        flow = np.asarray(ff.sample(v[:, 0], v[:, 1]), dtype=np.float64)
        if ((self.scene.get("motion") or {}).get("water") or {}).get("kind") == "sea":
            fr = self._sea_fronts()
            h = np.stack([ff.sample_grid(fr["hx"], v[:, 0], v[:, 1]), ff.sample_grid(fr["hz"], v[:, 0], v[:, 1])], axis=-1)
            flow = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9) * 0.15
        return np.clip(flow, -1.99, 1.99)

    def _sea_fronts(self) -> dict:
        wm = (self.scene.get("motion") or {}).get("water") or {}
        return self._flow_field.sea_fronts(float(wm.get("waveSpeedMs") or 3.0), float(wm.get("swellPeriodS") or 10.0))

    def _water_swell(self, tm: trimesh.Trimesh, pose: np.ndarray) -> np.ndarray:
        """Per water vertex (water.glsl's swell): the time (s) a front takes to get there from
        open water, and how much the swell breaks there (1 in the coast's surf zone, 0
        offshore). Zeros away from the sea."""
        ff = getattr(self, "_flow_field", None)
        out = np.zeros((len(tm.vertices), 2))
        if ff is None or ((self.scene.get("motion") or {}).get("water") or {}).get("kind") != "sea":
            return out
        v = (np.c_[np.asarray(tm.vertices), np.ones(len(tm.vertices))] @ pose.T)[:, [0, 2]]
        fr = self._sea_fronts()
        out[:, 0] = ff.sample_grid(fr["arrival_s"], v[:, 0], v[:, 1])
        out[:, 1] = np.clip(ff.sample_grid(fr["breaks"], v[:, 0], v[:, 1]), 0.0, 1.0)
        return out

    def _shore_distance(self, tm: trimesh.Trimesh, pose: np.ndarray) -> np.ndarray:
        """Metres from each water vertex to the nearest dry cell of the flow field's grid
        (the surf breaks there); far (400) without a field."""
        ff = getattr(self, "_flow_field", None)
        if ff is None:
            return np.full(len(tm.vertices), 400.0)
        if not hasattr(self, "_shore_grid"):
            from scipy import ndimage
            self._shore_grid = ndimage.distance_transform_edt(ff.water) * ff.cell_m
        from scipy.ndimage import map_coordinates
        v = (np.c_[np.asarray(tm.vertices), np.ones(len(tm.vertices))] @ pose.T)[:, [0, 2]]
        r, c = ff._cell(v[:, 0], v[:, 1])
        return np.clip(map_coordinates(self._shore_grid, [r, c], order=1, mode="nearest"), 0.0, 400.0)

    def pose_movers(self, ps: pyrender.Scene, t: float) -> None:
        """Each moving object's pose at time t: an underway boat at speed along its course
        (arc length on the path, the course's heading plus the angle it was placed at),
        every boat heaving, rolling and pitching on its own period. The boats underway
        also set the wake uniforms (water.glsl): where each is and which way it heads."""
        boat_a = np.zeros((4, 4), dtype=np.float32)
        boat_b = np.zeros((4, 4), dtype=np.float32)
        n_wakes = 0
        for node, pos, rot, scl, m in self.mover_nodes:
            x, y, z = pos
            yaw = rot[1]
            if m.get("type") == "floating_underway" and m.get("path"):
                path = np.asarray(m["path"], dtype=np.float64)
                seg = np.hypot(*np.diff(path, axis=0).T)
                cum = np.r_[0.0, np.cumsum(seg)]
                d = min(float(m.get("speedMs", 2.0)) * t, float(cum[-1]))
                i = int(np.clip(np.searchsorted(cum, d) - 1, 0, len(seg) - 1))
                a = (d - cum[i]) / max(seg[i], 1e-9)
                x, z = path[i] + a * (path[i + 1] - path[i])
                tan = path[i + 1] - path[i]
                yaw = math.degrees(math.atan2(tan[0], tan[1])) + float(m.get("yawOffsetDeg", 0.0))
                if n_wakes < 4 and d < float(cum[-1]):
                    h = tan / max(float(np.linalg.norm(tan)), 1e-9)
                    # The renderer's frame mirrors x.
                    boat_a[n_wakes] = (-x, z, -h[0], h[1])
                    boat_b[n_wakes] = (m.get("_length", 10.0), m.get("_beam", 3.0), float(m.get("speedMs", 2.0)), 1.0)
                    n_wakes += 1
            b = m.get("bob") or {}
            w = 2.0 * math.pi / max(float(b.get("periodS", 3.0)), 0.5)
            ph = float(b.get("phase", 0.0))
            y = y + float(b.get("heaveM", 0.0)) * math.sin(w * t + ph)
            roll = float(b.get("rollDeg", 0.0)) * math.sin(w * t + ph + 1.3)
            pitch = float(b.get("pitchDeg", 0.0)) * math.sin(w * 0.8 * t + ph + 0.4)
            ps.set_pose(node, _MIRROR @ transform((x, y, z), (rot[0] + pitch, yaw, rot[2] + roll), scl) @ _MIRROR)
        ANIM["boat_a"], ANIM["boat_b"] = boat_a, boat_b

    def image_for(self, key: str) -> PILImage.Image | None:
        if key not in self._image_cache:
            im = self.context.input_image(key)
            self._image_cache[key] = im.image if im is not None else None
            if im is None:
                self.log(f"  missing texture {key}")
        return self._image_cache[key]

    def build(self, camera_pos: np.ndarray, vfov_rad: float) -> tuple[pyrender.Scene, dict]:
        from pipeline.pipeline_context import ContextKey

        ps = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=self._ambient())
        self.wire_nodes = {}  # node -> line colour, for --wireframe
        self.key_nodes = {}   # node -> (kind, key) of the placed objects, for the fit's object-id pass
        self.movers, self.mover_nodes = [], []
        self.anim_tags = {}   # node -> "water" | "veg" (the --anim-masks labels; movers from mover_nodes)
        self.terrain_steep = None  # per terrain face: drawn by the wall mesh (see steep_faces)
        stats = {"instances": 0, "lod_mesh": 0, "lod_card": 0, "lod_billboard": 0, "billboards": 0, "env": 0, "skipped": 0}
        instances: dict[tuple, list[np.ndarray]] = {}
        env_names = {"terrain", "water", "water_apron", "treeline", "backdrop"}

        for o in self.scene["objects"]:
            name = str(o.get("name") or "")
            if name in env_names or name.startswith("formation"):
                continue
            if self.args.no_grass and "grass" in name:
                continue
            if self.args.only and self.args.only not in name:
                continue
            if self.args.exclude and self.args.exclude in name:
                continue
            pos = vec(o.get("position"))
            rot = vec(o.get("rotation"))
            scl = vec(o.get("scale"), (1.0, 1.0, 1.0))
            kind = o.get("type", "mesh")
            lods = o.get("lods") or []
            if lods:
                dist = max(float(np.linalg.norm(np.asarray(pos) - camera_pos)), 0.1)
                # The height on screen is the placed mesh's own: a species mesh is
                # modelled in metres and placed at a scale near 1, and read as
                # "scale.y metres tall" every tree in Paris drew as its card where
                # the client (a LODGroup over the mesh's bounds) draws the mesh.
                fraction = scl[1] * self._mesh_height(lods[0].get("mesh")) / (dist * 2.0 * math.tan(vfov_rad / 2.0))
                chosen = lods[-1]
                for level in lods:
                    if fraction >= float(level.get("screenHeight", 0.0)):
                        chosen = level
                        break
                base = transform(pos, rot, scl)
                child = base @ transform(vec(chosen.get("position")), (0, 0, 0), vec(chosen.get("scale"), (1, 1, 1)))
                if chosen.get("mesh"):
                    instances.setdefault(("mesh", chosen["mesh"]), []).append(child)
                    stats["lod_card" if chosen["mesh"].endswith("_card") else "lod_mesh"] += 1
                elif chosen.get("texture"):
                    world = (base @ np.array([*vec(chosen.get("position")), 1.0]))[:3]
                    s = np.asarray(scl) * np.asarray(vec(chosen.get("scale"), (1, 1, 1)))
                    pose = transform(world, (0.0, yaw_to_face(world, camera_pos), 0.0), (s[0], s[1], 1.0))
                    instances.setdefault(("billboard", chosen["texture"]), []).append(pose)
                    stats["lod_billboard"] += 1
                stats["instances"] += 1
                continue
            if kind == "mesh" and o.get("mesh") and getattr(self.args, "animate", 0) and o.get("motion"):
                # Moves on its own (a boat underway, a moored one bobbing): its own node,
                # posed each frame by pose_movers().
                self.movers.append((o["mesh"], pos, rot, scl, o["motion"]))
                stats["instances"] += 1
                continue
            if kind == "mesh" and o.get("mesh"):
                instances.setdefault(("mesh_unlit" if o.get("unlit") else "mesh", o["mesh"]), []).append(transform(pos, rot, scl))
                stats["instances"] += 1
            elif o.get("texture"):
                pose = transform(pos, (0.0, yaw_to_face(pos, camera_pos), 0.0), (scl[0], scl[1], 1.0))
                instances.setdefault(("billboard", o["texture"]), []).append(pose)
                stats["billboards"] += 1
            else:
                stats["skipped"] += 1

        for (kind, key), poses in instances.items():
            if kind in ("mesh", "mesh_unlit"):
                tm = self.trimesh_for(key)
                if tm is None:
                    stats["skipped"] += len(poses)
                    continue
                # One model's own colour gain (Exposure Fit's object_gains) stands in for the scene's.
                own_gain = (getattr(self.args, "object_gains", None) or {}).get(key)
                mat = material_for(tm, unlit=kind == "mesh_unlit",
                                   gain=own_gain if own_gain else float(getattr(self.args, "object_gain", 1.0) or 1.0))
                geom = to_gl(tm)
                smooth = False
                if key.endswith("_card"):
                    # Crossed cards carry both windings; averaged normals cancel and
                    # flat ones light one side black. The server exports bent normals
                    # (up + 0.5 x outward from the card's axis); rebuild those here.
                    vv = np.asarray(geom.vertices)
                    out = vv[:, [0, 2]] - vv[:, [0, 2]].mean(axis=0)
                    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(1e-6)
                    nrm = np.stack([0.5 * out[:, 0], np.ones(len(vv)), 0.5 * out[:, 1]], axis=-1)
                    geom.vertex_normals = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
                    smooth = True
            else:
                smooth = False
                img = self.image_for(key)
                if img is None:
                    stats["skipped"] += len(poses)
                    continue
                geom = to_gl(quad())
                mat = material_for(geom, image=img, gain=float(getattr(self.args, "object_gain", 1.0) or 1.0))
            gl_poses = np.stack([_MIRROR @ p @ _MIRROR for p in poses])
            pm = pyrender.Mesh.from_trimesh(geom, material=mat, poses=gl_poses, smooth=smooth)
            if kind in ("mesh", "mesh_unlit") and casts_no_shadow(key):
                pm.no_shadow = True
            veg = ((self.scene.get("motion") or {}).get("vegetation") or {}).get(kind_key(key)) if getattr(self.args, "animate", 0) else None
            if veg:
                for prim in pm.primitives:
                    prim._sway = (math.radians(float(veg.get("amplitudeDeg", 3.0))), float(veg.get("frequencyHz", 0.5)),
                                  float(veg.get("heightM", 0.0)) or max(self._mesh_height(key) * float(np.median([p[1, 1] for p in poses])), 0.3),
                                  float((self.scene.get("motion") or {}).get("wind", {}).get("gustiness", 0.4)))
            node = ps.add(pm)
            if veg:
                self.anim_tags[node] = "veg"
            wire_kind = "billboard" if kind == "billboard" else ("card" if "_card" in key else "object")
            self.wire_nodes[node] = WIRE_COLOURS[wire_kind]
            self.key_nodes[node] = (kind, key)

        for key, pos, rot, scl, motion in self.movers:
            tm = self.trimesh_for(key)
            if tm is None:
                continue
            own_gain = (getattr(self.args, "object_gains", None) or {}).get(key)
            mat = material_for(tm, gain=own_gain if own_gain else float(getattr(self.args, "object_gain", 1.0) or 1.0))
            node = ps.add(pyrender.Mesh.from_trimesh(to_gl(tm), material=mat, smooth=False),
                          pose=_MIRROR @ transform(pos, rot, scl) @ _MIRROR)
            self.wire_nodes[node] = WIRE_COLOURS["object"]
            self.key_nodes[node] = ("mesh", key)
            ext = np.asarray(tm.extents, dtype=np.float64) * np.abs(np.asarray(scl, dtype=np.float64))
            motion = dict(motion, _length=float(max(ext[0], ext[2])), _beam=float(min(ext[0], ext[2])))
            self.mover_nodes.append((node, pos, rot, scl, motion))

        # Environment meshes.
        terrain_pose = None
        for o in self.scene["objects"]:
            name = str(o.get("name") or "")
            if not (name in env_names or name.startswith("formation")):
                continue
            if self.args.env_exclude and any(sub and sub in name for sub in self.args.env_exclude.split(",")):
                continue
            key = o.get("mesh")
            tm = self.trimesh_for(key) if key else None
            if tm is None:
                continue
            pose = transform(vec(o.get("position")), vec(o.get("rotation")), vec(o.get("scale"), (1, 1, 1)))
            if name == "terrain":
                terrain_pose = pose
                tm = tm.copy()
                baked = None if self.args.flat_terrain else self._terrain_texture(tm)
                if self.args.flat_terrain:
                    # Geometry alone: flat grey, faceted, so steps and folds in the
                    # height map show without the texture hiding them.
                    self._pano_pass = None; self._plate_passes = []; self._terrain_pbr = None
                    tm.visual = trimesh.visual.ColorVisuals(tm, face_colors=[170, 170, 170, 255])
                if baked is not None:
                    tex, uv = baked
                    steep = steep_faces(tm.vertices, tm.faces)
                    if steep.any() and getattr(self, "_wall_ashlar", False) and getattr(getattr(self, "_splat", None), "wall_tile", None) is not None:
                        steep = self._wall_foot(tm, steep, pose)      # a built quay's foot; a cove's beach stays beach
                    if steep.any() and getattr(self, "_wall_tint", None) is not None:
                        wall = self._wall_mesh(tm, steep, pose)
                        node = ps.add(pyrender.Mesh.from_trimesh(to_gl(wall[0]), material=wall[1], smooth=False),
                                      pose=_MIRROR @ pose @ _MIRROR)
                        self.wire_nodes[node] = WIRE_COLOURS["wall"]
                        self.terrain_steep = steep
                        tm = trimesh.Trimesh(vertices=tm.vertices, faces=np.asarray(tm.faces)[~steep], process=False)
                    tm.visual = trimesh.visual.TextureVisuals(uv=uv)
                    pbr_bake = getattr(self, "_terrain_pbr", None)
                    mat = material_for(tm, image=tex, double_sided=False, roughness=0.95,
                                       normal_image=pbr_bake[0] if pbr_bake else None,
                                       occlusion_image=pbr_bake[1] if pbr_bake else None)
                else:
                    mat = material_for(tm, double_sided=False)
                if self._pano_pass is not None:
                    # Second pass for the panorama layer: the same mesh, textured with
                    # the panorama through its own baked UV (TEXCOORD_1, what Unity
                    # samples per fragment), weighted per vertex by the blend map.
                    # A top-down bake cannot paint a near-vertical face; this can.
                    pano_tm, pano_mat = self._pano_pass
                    self._pano_node = (pano_tm, pano_mat, _MIRROR @ pose @ _MIRROR)
                self._plate_nodes = [(t, m, _MIRROR @ pose @ _MIRROR) for t, m in getattr(self, "_plate_passes", [])]
            elif name in ("water", "water_apron"):
                # The sheet's own colour (the server takes it from the photographed
                # water, TerrainMeshStage._colour_water_from_photo), as Unity does.
                colour = [0.10, 0.30, 0.45, 0.90]
                factor = getattr(getattr(tm.visual, "material", None), "baseColorFactor", None)
                if factor is not None:
                    f = np.asarray(factor, dtype=np.float64).ravel()
                    colour = list(f / 255.0 if f.max() > 1.0 else f)
                    colour[3] = 0.90
                photo = None if os.environ.get("RENDER_WATER_FLAT") == "1" else self._water_photo(key, tm, colour, pose if name == "water" else None)
                if photo is not None:
                    tm, mat = photo
                    flowing = self._water_flow_uv(tm, pose) if getattr(self.args, "animate", 0) and name == "water" else None
                    if flowing is None and getattr(self.args, "animate", 0) and name == "water":
                        # Still water (a lake, or no flow field): the wind's ripples alone.
                        flowing = np.zeros((len(tm.vertices), 2))
                    if flowing is not None:
                        g = to_gl(tm)
                        sea = ((self.scene.get("motion") or {}).get("water") or {}).get("kind") == "sea"
                        mat.emissiveFactor = [1.0, 1.0, 1.0009 if sea else 1.0004]
                        shore = self._shore_distance(tm, pose)
                        cur = self._water_current(tm, pose)
                        node = ps.add(pyrender.Mesh(primitives=[pyrender.Primitive(
                            positions=np.asarray(g.vertices, dtype=np.float32),
                            normals=np.asarray(g.vertex_normals, dtype=np.float32),
                            texcoord_0=np.asarray(tm.visual.uv, dtype=np.float32),
                            texcoord_1=self._water_swell(tm, pose).astype(np.float32),
                            color_0=np.stack([shore / 400.0, -cur[:, 0] / 4.0 + 0.5, cur[:, 1] / 4.0 + 0.5, np.ones_like(shore)], axis=-1).astype(np.float32),
                            indices=np.asarray(g.faces, dtype=np.uint32), material=mat)]),
                            pose=_MIRROR @ pose @ _MIRROR)
                        self.wire_nodes[node] = WIRE_COLOURS["water"]
                        self.anim_tags[node] = "water"
                        stats["env"] += 1
                        continue
                else:
                    mat = material_for(tm, blend=True, color=colour, roughness=0.1)
            elif name in ("treeline", "backdrop"):
                if name == "backdrop":
                    tm = self._backdrop_off_the_sea(tm)
                # Lit unless the scene object says it carries its photographed
                # light (SceneObject.unlit); RENDER_UNLIT_ENV=1 for older scenes.
                mat = material_for(tm, unlit=bool(o.get("unlit")) or os.environ.get("RENDER_UNLIT_ENV") == "1")
            else:
                mat = material_for(tm)
            if name == "terrain" and getattr(self, "_detail", None) is not None and isinstance(getattr(tm, "visual", None), trimesh.visual.TextureVisuals):
                # The base with the detail (terrain.glsl): faceted as from_trimesh(smooth=False)
                # draws it, its corners carrying the layers' weights in COLOR_0.
                self._with_detail(mat)
                g = to_gl(tm)
                F = np.asarray(g.faces)
                dw = self._detail["weights"](np.asarray(tm.vertices)[:, 0], np.asarray(tm.vertices)[:, 2])
                col = np.concatenate([dw, np.ones((len(dw), 1), np.float32)], axis=1)
                prim = pyrender.Primitive(positions=np.asarray(g.vertices, np.float32)[F].reshape(-1, 3),
                                          normals=np.repeat(np.asarray(g.face_normals, np.float32), 3, axis=0),
                                          texcoord_0=np.asarray(tm.visual.uv, np.float32)[F].reshape(-1, 2),
                                          color_0=col[F].reshape(-1, 4), material=mat,
                                          poses=np.array([_MIRROR @ pose @ _MIRROR]))
                prim._detail = (1.0, self._detail["period"], self._detail["gain"])
                node = ps.add(pyrender.Mesh(primitives=[prim]))
                self.wire_nodes[node] = WIRE_COLOURS["terrain"]
                stats["env"] += 1
                continue
            node = ps.add(pyrender.Mesh.from_trimesh(to_gl(tm), material=mat, poses=np.array([_MIRROR @ pose @ _MIRROR]), smooth=False))
            if name in ("water", "water_apron"):
                self.anim_tags[node] = "water"
            wire_kind = ("terrain" if name == "terrain" else "water" if name in ("water", "water_apron")
                         else "backdrop" if name in ("treeline", "backdrop") else "formation")
            self.wire_nodes[node] = WIRE_COLOURS[wire_kind]
            stats["env"] += 1

        for plate_tm, plate_mat, gl_pose in getattr(self, "_plate_nodes", []):
            g = to_gl(plate_tm)
            ps.add(pyrender.Mesh(primitives=[pyrender.Primitive(
                positions=np.asarray(g.vertices, dtype=np.float32),
                normals=np.asarray(g.vertex_normals, dtype=np.float32),
                texcoord_0=np.asarray(plate_tm.visual.uv, dtype=np.float32),
                color_0=plate_tm.metadata["pano_weight"],
                indices=np.asarray(g.faces, dtype=np.uint32),
                material=plate_mat,
            )]), pose=gl_pose)
        self._plate_nodes = []
        if getattr(self, "_pano_node", None) is not None:
            pano_tm, pano_mat, gl_pose = self._pano_node
            patch = getattr(self, "_pano_patch", None)
            if patch is not None:
                wa, pa = split_cone_alpha(pano_tm.metadata["pano_weight"][:, 3].astype(np.float64), patch[0].metadata["cone_m"])
                pano_tm.metadata["pano_weight"][:, 3] = wa
                patch[0].metadata["pano_weight"][:, 3] = pa
            for otm, omat in [(pano_tm, pano_mat)] + ([patch] if patch is not None else []):
                g = to_gl(otm)
                prim = pyrender.Primitive(
                    positions=np.asarray(g.vertices, dtype=np.float32),
                    normals=np.asarray(g.vertex_normals, dtype=np.float32),
                    texcoord_0=np.asarray(otm.visual.uv, dtype=np.float32),
                    color_0=otm.metadata["pano_weight"],
                    indices=np.asarray(g.faces, dtype=np.uint32),
                    material=omat,
                )
                if otm is not pano_tm:
                    prim._cone_patch = True       # the exporter writes it as the last overlay
                if getattr(self, "_detail", None) is not None and getattr(omat, "emissiveTexture", None) is not None:
                    prim._detail = (2.0, self._detail["period"], self._detail["gain"])
                ps.add(pyrender.Mesh(primitives=[prim]), pose=gl_pose)
            self._pano_node = None
        if terrain_pose is not None and not self.args.no_grass:
            grass = self._grass_field_mesh()
            if grass is not None:
                g = to_gl(grass)
                blade = grass.metadata["blade"]
                gveg = ((self.scene.get("motion") or {}).get("vegetation") or {}).get("grass_field") if getattr(self.args, "animate", 0) else None
                gm = pyrender.Mesh(primitives=[pyrender.Primitive(
                    positions=np.asarray(g.vertices, dtype=np.float32),
                    normals=np.asarray(g.vertex_normals, dtype=np.float32),
                    color_0=grass.metadata["colour"],
                    # For the sway: the blade's root (the renderer's frame mirrors x) and heights.
                    texcoord_0=np.stack([-blade[:, 0], blade[:, 1]], axis=-1) if gveg else None,
                    texcoord_1=blade[:, 2:4] if gveg else None,
                    indices=np.asarray(g.faces, dtype=np.uint32),
                    material=pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True),
                )])
                gm.no_shadow = True
                if gveg:
                    gp = gm.primitives[0]
                    gp._sway = (math.radians(float(gveg.get("amplitudeDeg", 12.0))), float(gveg.get("frequencyHz", 1.4)), 0.3,
                                float((self.scene.get("motion") or {}).get("wind", {}).get("gustiness", 0.4)))
                    gp._sway_mode = 2.0
                gnode = ps.add(gm, pose=_MIRROR @ terrain_pose @ _MIRROR)
                if gveg:
                    self.anim_tags[gnode] = "veg"
                stats["grass_tufts"] = int(grass.metadata["tufts"])
        self._add_sun(ps)
        self._bake_light(ps, camera_pos)
        return ps, stats

    def _grass_tufts(self) -> dict | None:
        """The scene's grass field (server/pipeline/grass_cover/grass_field.py) grown
        the way GrassField.cs grows it -- jittered lattice, kept by density and
        thinned past near_radius: the tufts' roots (x, y, z in the terrain's own frame,
        y from the height map), heights and colours (sRGB 0..1), and the generator that
        grew them (the blades are drawn from it next). None without a field."""
        field = self.scene.get("grassField") or {}
        if not field.get("density"):
            return None
        from pipeline.pipeline_context import ContextKey
        dens, col = self.image_for(field["density"]), self.image_for(field["colour"])
        hm_d = self.context.input_depth(ContextKey.HEIGHT_MAP)
        params = self.context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}
        if dens is None or col is None or hm_d is None:
            return None
        hm = hm_d.depth
        grid = float(params.get("grid_size_meters", 200.0)); cell = grid / hm.shape[0]
        d = np.asarray(dens.convert("RGB"), dtype=np.float32) / 255.0
        c = np.asarray(col.convert("RGB"), dtype=np.float32) / 255.0
        size = float(field["sizeMeters"]); half = size / 2.0
        spacing = 1.0 / math.sqrt(max(float(field["tuftsPerSquareMeter"]), 0.01))
        n = int(math.ceil(size / spacing))
        rng = np.random.default_rng(12345)
        ix, iz = np.meshgrid(np.arange(n), np.arange(n))
        x = -half + (ix + rng.random(ix.shape)) * spacing
        z = -half + (iz + rng.random(iz.shape)) * spacing
        x, z = x.ravel(), z.ravel()
        r = np.hypot(x, z)
        # Image row 0 is z = -half (grass_field.py writes rows in grid order).
        pr = np.clip(((z + half) / size * d.shape[0]).astype(int), 0, d.shape[0] - 1)
        pc = np.clip(((x + half) / size * d.shape[1]).astype(int), 0, d.shape[1] - 1)
        keep = d[pr, pc, 0] * np.where(r > 10.0, 10.0 / np.maximum(r, 1e-6), 1.0)
        sel = (r <= half) & (rng.random(len(x)) < keep)
        x, z, pr, pc = x[sel], z[sel], pr[sel], pc[sel]
        cap = int(os.environ.get("RENDER_GRASS_MAX", "25000"))
        if len(x) > cap:
            idx = rng.choice(len(x), cap, replace=False); x, z, pr, pc = x[idx], z[idx], pr[idx], pc[idx]
        hr = np.clip(((z + grid / 2) / cell).astype(int), 0, hm.shape[0] - 1)
        hc = np.clip(((x + grid / 2) / cell).astype(int), 0, hm.shape[1] - 1)
        y = hm[hr, hc]
        heights = float(field["maxHeightMeters"]) * d[pr, pc, 1] * (0.8 + 0.4 * rng.random(len(x)))
        return {"x": x, "y": y, "z": z, "h": heights, "colour": c[pr, pc], "rng": rng, "field": field}

    def _grass_field_mesh(self):
        """The grass field's tufts (_grass_tufts) as one merged mesh of blades in the
        terrain's own frame. Cached across views."""
        if hasattr(self, "_grass_cache"):
            return self._grass_cache
        self._grass_cache = None
        tufts = self._grass_tufts()
        if tufts is None:
            return None
        x, y, z, heights, rng, field = tufts["x"], tufts["y"], tufts["z"], tufts["h"], tufts["rng"], tufts["field"]
        blades = int(field.get("bladesPerTuft", 7)); width = float(field.get("bladeWidthMeters", 0.012))
        V, F, C, R = [], [], [], []      # R: each vertex's blade root (x, z), height above it, blade height
        seg = 4
        for k in range(len(x)):
            h = max(float(heights[k]), 0.04)
            base_col = tufts["colour"][k] * (0.85 + 0.3 * rng.random())
            for _ in range(blades if np.hypot(x[k], z[k]) <= 10.0 else min(3, blades)):
                a = rng.random() * 2 * math.pi
                face = np.array([math.cos(a), 0.0, math.sin(a)]); side = np.array([-face[2], 0.0, face[0]])
                root = np.array([x[k], y[k], z[k]]) + face * rng.random() * 0.08 * h
                lean = (0.1 + 0.35 * rng.random()) * h; bh = (0.6 + 0.4 * rng.random()) * h
                w = width * h / 0.4 * (0.7 + 0.6 * rng.random())
                b0 = len(V)
                for sgi in range(seg + 1):
                    t = sgi / seg
                    ctr = root + np.array([0.0, t * bh, 0.0]) + face * lean * t * t
                    hw = 0.5 * w * (1 - 0.85 * t)
                    V.append(ctr - side * hw); V.append(ctr + side * hw)
                    R.append((root[0], root[2], t * bh, bh)); R.append((root[0], root[2], t * bh, bh))
                    col_t = np.clip(base_col * (0.6 + 0.7 * t), 0, 1)  # GrassBlades.shader root 0.6, tip 1.3
                    C.append(col_t); C.append(col_t)
                for sgi in range(seg):
                    i0 = b0 + 2 * sgi
                    F.append((i0, i0 + 2, i0 + 1)); F.append((i0 + 1, i0 + 2, i0 + 3))
        if not V:
            return None
        tm = trimesh.Trimesh(vertices=np.asarray(V), faces=np.asarray(F), process=False)
        up = np.tile([0.0, 1.0, 0.0], (len(V), 1))
        tm.vertex_normals = up
        col4 = np.concatenate([np.asarray(C, dtype=np.float32) ** 2.2, np.ones((len(C), 1), np.float32)], axis=1)
        tm.metadata["colour"] = col4
        tm.metadata["blade"] = np.asarray(R, dtype=np.float32)
        tm.metadata["tufts"] = len(x)
        self.log(f"  grass: {len(x)} tufts from the grass field")
        self._grass_cache = tm
        return tm

    def _terrain_texture(self, tm: trimesh.Trimesh):
        from pipeline.pipeline_context import ContextKey
        splat = self.context.input_splat_material(ContextKey.TERRAIN_MATERIAL)
        if self.args.material is not None:
            from scene.splat_material import SplatMaterial
            splat = SplatMaterial.load(self.args.material)
            print(f"terrain material overridden from {self.args.material}: {[l.name for l in splat.layers]}")
        hm = self.context.input_depth(ContextKey.HEIGHT_MAP)
        params = self.context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}
        self._splat = splat
        self._pano_pass = None
        self._plate_passes = []
        self._terrain_pbr = None
        if splat is None or hm is None or not splat.layers:
            self.log("  terrain: no splat material / height map, using the GLB's own material")
            return None
        half = float(params.get("grid_size_meters", 200.0)) / 2.0
        t = time.time()
        terrain = self.context.input_mesh(ContextKey.TERRAIN_MESH)
        two_pass = self.args.pano_uv == "baked" and terrain is not None and terrain.extra_uv is not None
        if two_pass:
            # Pass 1 bakes only the tiled layers (panorama weight zeroed, so the
            # remainder is what the tiles paint); pass 2 draws the panorama layer
            # through TEXCOORD_1 with its blend weight as a vertex colour.
            self._detail = None
            if TERRAIN_DETAIL["on"]:
                d = terrain_detail_texture(splat, half, int(self.args.terrain_texture))
                if d is not None:
                    self._detail = {"image": d[0], "period": float(d[1]), "layers": d[2], "gain": float(TERRAIN_DETAIL["gain"]),
                                    "weights": lambda x, z, _s=splat, _h=half, _i=d[2]: terrain_detail_weights(_s, _h, x, z, _i)}
                    self.log(f"  terrain: detail texture {d[0].size[0]} px, period {d[1]:.2f} m, layers "
                             f"{[splat.layers[i].name for i in d[2]]} (docs/viewer/terrain.glsl)")
            tex = bake_terrain_texture(splat, hm.depth.astype(np.float32), half, int(self.args.terrain_texture), skip_equirect=True,
                                       cone=self._photo_cone(splat))
            self._terrain_pbr = bake_terrain_pbr(splat, hm.depth.astype(np.float32), half, int(self.args.terrain_texture))
            self._pano_pass = self._panorama_pass_mesh(splat, terrain, half)
            self._plate_passes = self._plate_pass_meshes(splat, terrain, half)
            self._wall_style(splat, terrain)
        else:
            tex = bake_terrain_texture(splat, hm.depth.astype(np.float32), half, int(self.args.terrain_texture))
        self.log(f"  terrain: baked {len(splat.layers)} layer(s) to {tex.size[0]} px in {time.time() - t:.1f} s"
                 f" (panorama layer {'drawn through the mesh' + chr(39) + 's baked UV in a second pass' if two_pass else 'from the analytic projection'})")
        v = np.asarray(tm.vertices)
        u = (v[:, 0] + half) / (2.0 * half)
        w = (v[:, 2] + half) / (2.0 * half)  # 0 at z = -half == image row 0 (top)
        uv = np.stack([u, 1.0 - w], axis=-1)  # GL: v = 1 is the image's top row
        return tex, uv

    def _wall_style(self, splat, terrain) -> None:
        """The steep faces' albedo and dressing: the median colour the photograph
        gives the steep faces it paints (the panorama layer through TEXCOORD_1, at
        a weight of 0.6 or more: Paris's photographed quay walls), else the macro
        map's mean; coursed stone when the caption names a city."""
        from pipeline.pipeline_context import ContextKey
        self._wall_tint = None
        v = np.asarray(terrain.mesh.vertices)
        f = np.asarray(terrain.mesh.faces)
        steep = steep_faces(v, f)
        if not steep.any():
            return
        tint = None
        pano_i = next((i for i, l in enumerate(splat.layers) if l.equirect), None)
        w = getattr(self, "_pano_vertex_weight", None)
        if pano_i is not None and w is not None and terrain.extra_uv is not None:
            ids = np.unique(f[steep])
            ids = ids[w[ids] >= 0.6]
            # Above the waterline's reach: the photograph's foot of a quay wall is the
            # water's reflection and the wet band, not the stone.
            wl, tpose = self._water_level(), self._env_pose("terrain")
            if wl is not None and tpose is not None:
                ids = ids[(v[ids] @ tpose[:3, :3].T + tpose[:3, 3])[:, 1] > wl + 1.0]
            if len(ids) >= 30:
                tile = np.asarray(splat.layers[pano_i].tile.convert("RGB"), dtype=np.float32) / 255.0
                uv = np.asarray(terrain.extra_uv, dtype=np.float64)[ids]
                h, wd = tile.shape[:2]
                rows = ((1.0 - np.mod(uv[:, 1], 1.0)) * (h - 1)).round().astype(int)
                cols = (np.mod(uv[:, 0], 1.0) * (wd - 1)).round().astype(int)
                tint = np.median(tile[rows, cols], axis=0)
                src = f"the photographed steep faces ({len(ids)} vertices)"
        if tint is None:
            tint = np.asarray(getattr(splat, "macro_mean", None) or (0.55, 0.53, 0.48), dtype=np.float64)
            src = "the macro map's mean"
        caption = self.context.input_object(ContextKey.INPUT_CAPTION)
        words = set(re.findall(r"[a-z]+", str(caption or "").lower()))
        if getattr(splat, "wall_tile", None) is not None:
            # A generated wall material is lit by the renderer; the photographed steep faces
            # carry their own shade (Paris's quay walls in the shadow of the bank): their
            # colour kept, their lightness lifted toward the ground tiles' (within 85%).
            base = [l for l in splat.layers if not l.equirect and getattr(l, "macro", True)]
            if base:
                g = np.mean([np.asarray(l.tile.convert("RGB").resize((64, 64)), dtype=np.float64).reshape(-1, 3).mean(axis=0) / 255.0
                             for l in base], axis=0)
                lum = lambda c: float(np.dot(c, [0.2126, 0.7152, 0.0722]))
                lift = max(1.0, 0.85 * lum(g) / max(lum(np.asarray(tint, dtype=np.float64)), 1e-3))
                tint = np.clip(np.asarray(tint, dtype=np.float64) * min(lift, 2.0), 0.0, 1.0)
        self._wall_tint = np.asarray(tint, dtype=np.float64)
        self._wall_ashlar = bool(words & URBAN_WORDS)
        self.log(f"  terrain: {int(steep.sum())} steep faces drawn as a side-projected "
                 f"{'coursed stone' if self._wall_ashlar else 'rock'} wall, albedo "
                 f"({tint[0]:.2f}, {tint[1]:.2f}, {tint[2]:.2f}) from {src}")

    def _env_pose(self, name: str) -> np.ndarray | None:
        o = next((o for o in self.scene["objects"] if str(o.get("name")) == name and o.get("mesh")), None)
        return None if o is None else transform(vec(o.get("position")), vec(o.get("rotation")), vec(o.get("scale"), (1, 1, 1)))

    def _water_level(self) -> float | None:
        o = next((o for o in self.scene["objects"] if str(o.get("name")) == "water" and o.get("mesh")), None)
        tm = self.trimesh_for(o["mesh"]) if o is not None else None
        if tm is None or not len(tm.vertices):
            return None
        pose = self._env_pose("water")
        return float(np.median((np.asarray(tm.vertices) @ pose[:3, :3].T + pose[:3, 3])[:, 1]))

    def _wall_foot(self, tm: trimesh.Trimesh, steep: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """The steep faces and the shallow foot below them down to the water: a quay wall's
        last half metre above the waterline lies at a gentler slope in the height map and was
        textured as the bank's paving, a pale sawtooth strip between the wall and the river.
        Faces lying wholly within 1 m of the water level and sharing a vertex with the wall
        (two rings out) are drawn as the wall."""
        wl = self._water_level()
        if wl is None:
            return steep
        f = np.asarray(tm.faces)
        y = (np.asarray(tm.vertices) @ pose[:3, :3].T + pose[:3, 3])[:, 1]
        low = y[f].max(axis=1) < wl + 1.0
        out = steep.copy()
        for _ in range(2):
            on = np.zeros(len(y), dtype=bool)
            on[f[out].ravel()] = True
            out |= low & on[f].any(axis=1)
        if out.sum() > steep.sum():
            self.log(f"  terrain: {int(out.sum() - steep.sum())} faces at the waterline's foot drawn with the wall")
        return out

    def _wall_mesh(self, tm: trimesh.Trimesh, steep: np.ndarray, pose: np.ndarray):
        """The steep faces on their own vertices, box-mapped: u along the wall's run
        (world X or Z, whichever the wall's smoothed facing is closer to across),
        v = height above the waterline over WALL_TILE_M[1]."""
        from scipy.spatial import cKDTree
        tri = np.asarray(tm.vertices, dtype=np.float64)[np.asarray(tm.faces)[steep]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        centres = tri.mean(axis=1)
        # Facing smoothed over 3 m of wall, so the mapping axis changes along a line
        # where the wall turns, not face by face where it runs at 45 degrees.
        nb = cKDTree(centres[:, [0, 2]]).query_ball_point(centres[:, [0, 2]], r=3.0)
        sm = np.stack([np.abs(n[idx][:, [0, 2]]).mean(axis=0) for idx in nb])
        along_x = sm[:, 1] >= sm[:, 0]
        world = tri.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
        wl = self._water_level()
        base = wl if wl is not None else float(world[:, 1].min())
        horiz = np.where(np.repeat(along_x, 3), world[:, 0], world[:, 2])
        gen = getattr(getattr(self, "_splat", None), "wall_tile", None)
        if gen is not None:
            # Terrain Texture Generation's wall material (material_tiles.wall_tile), square,
            # WALL_GEN_M a repeat, in the photographed walls' tint.
            uv = np.stack([horiz / WALL_GEN_M, (world[:, 1] - base) / WALL_GEN_M], axis=-1)
            tex = tinted_wall(gen, self._wall_tint)
        else:
            uv = np.stack([horiz / WALL_TILE_M[0], (world[:, 1] - base) / WALL_TILE_M[1]], axis=-1)
            tex = wall_texture(self._wall_tint, ashlar=self._wall_ashlar, wet=wl is not None)
        wall = trimesh.Trimesh(vertices=tri.reshape(-1, 3), faces=np.arange(len(tri) * 3).reshape(-1, 3), process=False)
        wall.visual = trimesh.visual.TextureVisuals(uv=uv)
        return wall, material_for(wall, image=tex, double_sided=False, roughness=0.9)

    def _plate_pass_meshes(self, splat, terrain, half: float):
        """One overlay per no-macro tiled layer (the near-ground plate): the
        terrain again, UV = grid UV x tile_factor (what the shader samples),
        textured at the layer's own resolution and blended at its weight. The
        alpha is weight / (1 - panorama weight) because the panorama overlay is
        drawn over this one."""
        out = []
        if os.environ.get("RENDER_PLATE", "1") == "0":
            return out
        pano_i = next((i for i, l in enumerate(splat.layers) if l.equirect), None)
        v = np.asarray(terrain.mesh.vertices)
        u = (v[:, 0] + half) / (2.0 * half)
        z = (v[:, 2] + half) / (2.0 * half)

        def weight(i):
            bm = splat.blend_maps[i // 4]
            img = np.asarray(bm.convert("RGBA"), dtype=np.float32)[..., i % 4] / 255.0
            h, w_ = img.shape
            return map_coordinates(img, [(z * (h - 1)).clip(0, h - 1), (u * (w_ - 1)).clip(0, w_ - 1)], order=1, mode="nearest")

        wp = weight(pano_i) if pano_i is not None else np.zeros(len(v))
        handed_over = False
        self._plate_pbr_override = None
        for i, layer in enumerate(splat.layers):
            if layer.equirect or getattr(layer, "macro", True):
                continue
            tile_img = layer.tile
            if not handed_over and not getattr(self.args, "plate_hard_edge", False):
                # The plate's edge (near_ground.plate_blend_weights): a wider, wobbled
                # hand-over to the photographed ground instead of the material's circle,
                # the panorama overlay's weights following; and the plate's colour
                # moved to the photographed ground's (near_ground.harmonise_plate).
                from pipeline.terrain.near_ground import harmonise_plate, plate_blend_weights
                handed_over = True
                tf = float(layer.tile_factor)
                plate_half = half / tf
                # Where the panorama layer is outpainting (outside the photographed
                # cone, or under it, before the photo's own ground starts) the plate
                # carries on further: Rainier's outpainted near ground is a pale
                # lake-coloured smear between the plate and the photographed meadow.
                photo = self._photographed(terrain, splat.layers[pano_i]) if pano_i is not None else None
                if photo is None:
                    inner, outer = 0.62, 1.3
                else:
                    inner, outer = 1.0 - 0.38 * photo, 2.2 - 0.9 * photo
                wplate, wpano = plate_blend_weights(v[:, 0], v[:, 2], weight(i), wp, plate_half, inner=inner, outer=outer)
                self.log(f"  terrain: plate {2 * plate_half:.1f} m across, handed over to the panorama between "
                         f"{np.min(inner) * plate_half:.1f} and {np.max(outer) * plate_half:.1f} m")
                if self._pano_pass is not None and pano_i is not None:
                    self._pano_pass[0].metadata["pano_weight"][:, 3] = wpano
                tile_img = self._harmonised_plate(layer, tile_img, splat.layers[pano_i] if pano_i is not None else None,
                                                  terrain, v, u, z, tf, wplate, wpano, plate_half, harmonise_plate,
                                                  splat=splat)
                w = (wplate / np.maximum(1.0 - wpano, 1e-3)).clip(0.0, 1.0)
            else:
                w = (weight(i) / np.maximum(1.0 - wp, 1e-3)).clip(0.0, 1.0)
            keep = np.asarray(terrain.mesh.faces)
            keep = keep[(w[keep] > 1e-3).any(axis=1) & ~steep_faces(v, keep)]
            if len(keep) == 0:
                continue
            tf = float(layer.tile_factor)
            uv = np.stack([u * tf, -z * tf], axis=-1)  # GL v = 1 is the image's top row
            tm = trimesh.Trimesh(vertices=v * 0.999, faces=keep, process=False)
            tm.visual = trimesh.visual.TextureVisuals(uv=uv)
            tm.metadata["pano_weight"] = np.stack([np.ones_like(w), np.ones_like(w), np.ones_like(w), w], axis=-1).astype(np.float32)
            pbr = self._plate_pbr_override if self._plate_pbr_override is not None else getattr(layer, "pbr", None)
            normal_img = occ_img = None
            if pbr is not None:
                a = np.asarray(pbr.convert("RGBA"), dtype=np.float32) / 255.0
                nxy = a[..., :2] * 2.0 - 1.0
                nz = np.sqrt(np.clip(1.0 - (nxy ** 2).sum(-1), 0.0, 1.0))
                normal_img = PILImage.fromarray(((np.concatenate([nxy, nz[..., None]], -1) * 0.5 + 0.5) * 255).astype(np.uint8), "RGB")
                occ_img = PILImage.fromarray((np.repeat(a[..., 2:3], 3, -1) * 255).astype(np.uint8), "RGB")
            mat = material_for(tm, image=tile_img.convert("RGB"), double_sided=False, roughness=0.95, blend=True,
                               normal_image=normal_img, occlusion_image=occ_img)
            out.append((tm, mat))
            self.log(f"  terrain: '{layer.name}' drawn as its own overlay ({layer.tile.size[0]} px x{tf:g}, {len(keep)} faces)")
        return out

    def _photographed(self, terrain, pano_layer):
        """Per terrain vertex, 1 where the panorama layer shows the photograph there
        (its baked UV inside the captured cone), falling to 0 over ~4 degrees
        outside it; None without a cone."""
        cached = getattr(self, "_photographed_cache", None)
        if cached is not None and cached[0] is terrain:
            return cached[1]
        from util.captured_cone import captured_cone_from_context
        ph, pw = pano_layer.tile.size[1], pano_layer.tile.size[0]
        try:
            cone = captured_cone_from_context(self.context, pw, ph)
        except Exception:                            # noqa: BLE001
            cone = None
        if cone is None or terrain.extra_uv is None:
            return None
        uv = np.asarray(terrain.extra_uv, dtype=np.float64)
        col = np.mod(uv[:, 0], 1.0) * (pw - 1)
        row = (1.0 - np.mod(uv[:, 1], 1.0)) * (ph - 1)
        (u0, u1), (v0, v1) = cone.u_range, cone.v_range
        du = np.maximum(np.maximum(u0 - col, col - u1), 0.0)
        du = np.minimum(du, pw - du)                 # the panorama wraps
        dv = np.maximum(np.maximum(v0 - row, row - v1), 0.0)
        out = np.exp(-np.hypot(du, dv) / (pw / 90.0))
        self._photographed_cache = (terrain, out)
        return out

    def _harmonised_plate(self, layer, tile_img, pano_layer, terrain, v, u, z, tf, wplate, wpano, plate_half, harmonise,
                          splat=None):
        """The plate tile with its colour moved to the photographed ground just past
        it: the plate sampled (blurred to ~0.3 m, its colour, not its pebbles) where
        it shows fully, the panorama layer at the nearest 3000 terrain vertices past
        the plate where it shows the photograph, on gentle ground above the water of
        the region types under the plate."""
        if pano_layer is None or terrain.extra_uv is None:
            return tile_img
        from scipy.ndimage import gaussian_filter
        f = np.asarray(terrain.mesh.faces)
        gentle = np.ones(len(v), dtype=bool)
        gentle[np.unique(f[steep_faces(v, f)])] = False
        wl, tpose = self._water_level(), self._env_pose("terrain")
        if wl is not None and tpose is not None:
            gentle &= (v @ tpose[:3, :3].T + tpose[:3, 3])[:, 1] > wl + 0.3
        r = np.hypot(v[:, 0], v[:, 2])
        src = gentle & (wplate >= 0.95)
        pt = np.asarray(pano_layer.tile.convert("RGB"), dtype=np.float32) / 255.0
        ph, pw = pt.shape[:2]
        uv_all = np.asarray(terrain.extra_uv, dtype=np.float64)
        prow = ((1.0 - np.mod(uv_all[:, 1], 1.0)) * (ph - 1)).round().astype(int)
        pcol = (np.mod(uv_all[:, 0], 1.0) * (pw - 1)).round().astype(int)
        # Only the photograph is evidence of the ground's colour (the outpainting
        # under the photo paints Rainier's meadow as a pale lake smear), and only
        # the ground types the plate itself covers (not water, buildings, canopy).
        from pipeline.pipeline_context import ContextKey
        photo = self._photographed(terrain, pano_layer)
        if photo is None:
            self.log("  terrain: plate colour kept (no photographed cone)")
            return tile_img
        in_cone = photo >= 0.999
        rm = self.context.input_depth(ContextKey.REGION_MAP)
        if rm is not None:
            g = np.asarray(rm.depth)
            gh, gw = g.shape[:2]
            reg = g[(z * (gh - 1)).round().clip(0, gh - 1).astype(int), (u * (gw - 1)).round().clip(0, gw - 1).astype(int)]
            reg = np.asarray(reg).reshape(-1).astype(np.int64)
            ground_types = {2, 3, 4, 7, 8, 10}       # RegionType TERRAIN GROUND VEGETATION ROAD TRAIL SNOW
            kinds, counts = np.unique(reg[src], return_counts=True)
            under = {int(k) for k, c in zip(kinds, counts) if c >= 0.1 * src.sum() and int(k) in ground_types}
            same = np.isin(reg, list(under)) if under else np.zeros(len(v), dtype=bool)
        else:
            same = np.ones(len(v), dtype=bool)
        dst = gentle & in_cone & same & (wpano >= 0.5) & (r >= plate_half)
        if dst.sum() > 3000:
            dst &= r <= np.sort(r[dst])[3000]
        if src.sum() < 50 or dst.sum() < 50:
            self.log(f"  terrain: plate colour kept ({int(src.sum())} plate / {int(dst.sum())} photographed ground samples)")
            return tile_img
        self.log(f"  terrain: plate colour from {int(dst.sum())} photographed ground samples {r[dst].min():.1f}-{r[dst].max():.1f} m out")
        t = np.asarray(tile_img.convert("RGB"), dtype=np.float32) / 255.0
        h, w_ = t.shape[:2]
        tb = gaussian_filter(t, (0.3 / (2 * plate_half) * h,) * 2 + (0,), mode="wrap")
        rows = (np.mod(z[src] * tf, 1.0) * (h - 1)).round().astype(int)
        cols = (np.mod(u[src] * tf, 1.0) * (w_ - 1)).round().astype(int)
        plate_rgb = tb[rows, cols]
        ground_rgb = pt[prow[dst], pcol[dst]]
        # Fine contrast: the photograph's band-pass (0.7-3 panorama pixels) at the
        # photographed ground, against the plate's at the same footprint in metres
        # (one panorama pixel there, from the terrain edges' length over their
        # length in panorama pixels).
        gain, sig = 1.0, 0.3 / (2 * plate_half) * h
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e = e[dst[e[:, 0]] & dst[e[:, 1]]]
        if len(e) >= 50:
            dpx = np.hypot(pcol[e[:, 0]] - pcol[e[:, 1]], prow[e[:, 0]] - prow[e[:, 1]])
            ok = dpx >= 1.0
            if ok.sum() >= 50:
                foot = float(np.median(np.linalg.norm(v[e[ok, 0]] - v[e[ok, 1]], axis=1) / dpx[ok]))
                from skimage.color import rgb2lab
                lp = rgb2lab(pt)[..., 0]
                s_px = foot / (2 * plate_half / h)
                # Two bands: 0.7-3 and 3-20 panorama pixels there (~3-14 cm and
                # 14-95 cm at Shark Fin's 4.7 cm): pebbles, and stones with their shadows.
                bands = [(0.7, 3.0), (3.0, 20.0)]

                def contrast(img):
                    lt = rgb2lab(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0)[..., 0]
                    out = []
                    for a, b in bands:
                        gband = gaussian_filter(lp, a) - gaussian_filter(lp, b)
                        pband = gaussian_filter(lt, a * s_px, mode="wrap") - gaussian_filter(lt, b * s_px, mode="wrap")
                        out.append((float(pband.std()), float(gband[prow[dst], pcol[dst]].std())))
                    return out

                c = contrast(tile_img)
                if c[1][0] > 1.6 * c[1][1] and splat is not None:
                    # Far busier than the photograph at stone scale: the repaint
                    # invented the surface. Its detail under 0.6 m becomes the region
                    # tiles' (the photographed ground's own texture), its layout stays.
                    from pipeline.terrain.near_ground import plate_detail_from_tiles
                    tile_img, self._plate_pbr_override = plate_detail_from_tiles(splat, tile_img, tf, half=tf * plate_half,
                                                                                  ground_rgb=ground_rgb)
                    self.log(f"  terrain: plate detail under 0.6 m taken from the region tiles (stone-scale contrast "
                             f"{c[1][0]:.2f} against the photograph's {c[1][1]:.2f})")
                    c = contrast(tile_img)
                gain, sig = [], []
                for (p_std, g_std), (a, b) in zip(c, bands):
                    gain.append(float(np.clip(g_std / max(p_std, 1e-3), 0.2, 1.0)))
                    sig.append(b * s_px)
                    self.log(f"  terrain: plate contrast {p_std:.2f} against the photograph's {g_std:.2f} "
                             f"between {100 * a * foot:.0f} and {100 * b * foot:.0f} cm")
        return harmonise(tile_img, plate_rgb, ground_rgb, std_range=(0.85, 1.15), log=self.log,
                         detail_gain=gain, detail_sigma_px=sig)

    def _panorama_pass_mesh(self, splat, terrain, half: float):
        """The terrain again, textured with the equirect layer through TEXCOORD_1 and
        weighted per vertex by that layer's blend-map weight (pyrender multiplies
        COLOR_0 into the texture)."""
        layer_index = next((i for i, l in enumerate(splat.layers) if l.equirect), None)
        if layer_index is None:
            return None
        bm = splat.blend_maps[layer_index // 4]
        w_img = np.asarray(bm.convert("RGBA"), dtype=np.float32)[..., layer_index % 4] / 255.0
        v = np.asarray(terrain.mesh.vertices)
        u = (v[:, 0] + half) / (2.0 * half)
        z = (v[:, 2] + half) / (2.0 * half)
        hgt, wid = w_img.shape
        w = map_coordinates(w_img, [(z * (hgt - 1)).clip(0, hgt - 1), (u * (wid - 1)).clip(0, wid - 1)], order=1, mode="nearest")
        self._pano_vertex_weight = w
        uv = np.asarray(terrain.extra_uv, dtype=np.float64)
        # Pulled 0.2% toward the camera (the origin) so it passes the depth test
        # over the base terrain it duplicates; blended with the weight as alpha.
        pano_tm = trimesh.Trimesh(vertices=v * 0.998, faces=np.asarray(terrain.mesh.faces), process=False)
        pano_tm.visual = trimesh.visual.TextureVisuals(uv=uv)
        # Kept beside the mesh, not in its visual: trimesh's TextureVisuals has no
        # vertex colours, so weights set there were silently dropped and the
        # overlay drew at full opacity everywhere (the near ground then showed
        # the raw panorama smear that Unity, honouring the weight, does not).
        dw = self._detail["weights"](v[:, 0], v[:, 2]) if getattr(self, "_detail", None) else None
        cone = self._photo_cone(splat)
        if TERRAIN_DETAIL["on"] and cone is not None and getattr(splat, "wall_tile", None) is not None:
            # A steep face the photograph never saw (a cliff behind the viewer) took the
            # outpainted panorama, smeared down it; there the wall material (Terrain Texture
            # Generation's wall tile, in the photographed walls' tint) shows instead, the
            # panorama left at a quarter for its broad colour.
            ny = np.abs(np.asarray(terrain.mesh.vertex_normals)[:, 1])
            steep = np.clip((0.75 - ny) / 0.3, 0.0, 1.0)
            unseen = 1.0 - cone_trust(v[:, 0], v[:, 1], v[:, 2], cone)
            w = w * (1.0 - 0.75 * steep * unseen)
        pano_tm.metadata["pano_weight"] = np.stack([np.ones_like(w), np.ones_like(w), np.ones_like(w), w], axis=-1).astype(np.float32)
        if dw is not None:
            pano_tm.metadata["pano_weight"][:, :3] = dw      # the detail weights (terrain.glsl), not a tint
        tile = splat.layers[layer_index].tile
        mat = material_for(pano_tm, image=tile, double_sided=False, roughness=0.95, blend=True)
        self._with_detail(mat)
        # The photographed cone at the photograph's resolution, super-resolved, as an overlay
        # of its own over this one (pano_cone_patch: the web bundle draws the same patch).
        self._pano_patch = None
        if os.environ.get("RENDER_CONE_PATCH", "1") != "0":
            try:
                patch = pano_cone_patch(self.context, np.asarray(tile.convert("RGB")), np.c_[uv[:, 0], 1.0 - uv[:, 1]], w)
            except Exception as exc:  # noqa: BLE001 -- the layer alone, as before
                self.log(f"  terrain: no cone patch ({exc})")
                patch = None
            if patch is not None:
                faces = np.asarray(terrain.mesh.faces)
                faces = faces[(patch["m"][faces] > 0.0).any(axis=1)]
                if len(faces):
                    # The alphas are split when the nodes are added (build): the plate's
                    # hand-over may still change the layer's weights.
                    ptm = trimesh.Trimesh(vertices=v * 0.997, faces=faces, process=False)
                    ptm.visual = trimesh.visual.TextureVisuals(uv=np.c_[patch["uv"][:, 0], 1.0 - patch["uv"][:, 1]])
                    m = patch["m"]
                    ptm.metadata["cone_m"] = m
                    ptm.metadata["pano_weight"] = np.stack([np.ones_like(m), np.ones_like(m), np.ones_like(m), m], axis=-1).astype(np.float32)
                    if dw is not None:
                        ptm.metadata["pano_weight"][:, :3] = dw
                    pmat = material_for(ptm, image=PILImage.fromarray(patch["image"]), double_sided=False, roughness=0.95, blend=True)
                    self._with_detail(pmat)
                    from pyrender.constants import GLTF
                    pmat.baseColorTexture.sampler = pyrender.Sampler(wrapS=GLTF.CLAMP_TO_EDGE, wrapT=GLTF.CLAMP_TO_EDGE)
                    self._pano_patch = (ptm, pmat)
                    self.log(f"  terrain: panorama layer's cone patch {patch['image'].shape[1]}x{patch['image'].shape[0]} px over {len(faces)} faces")
        return pano_tm, mat

    def _photo_cone(self, splat) -> dict | None:
        """The photographed cone for the bake (cone_trust): its angular size and pitch."""
        try:
            from util.captured_cone import captured_cone_from_context
            pano = next((l.tile for l in splat.layers if l.equirect), None)
            w, h = pano.size if pano is not None else (4096, 2048)
            c = captured_cone_from_context(self.context, w, h)
        except Exception as exc:  # noqa: BLE001
            self.log(f"  terrain: no photographed cone ({exc}); the macro map trusted everywhere")
            return None
        return None if c is None else {"hfov": c.hfov_deg, "vfov": c.vfov_deg, "pitch": c.pitch_deg, "feather": 3.0}

    def _with_detail(self, mat) -> None:
        """The detail texture in the material's emissive slot (factor 0: no light added), for
        terrain.glsl (see cutout_shader_dir)."""
        d = getattr(self, "_detail", None)
        if d is None or mat is None:
            return
        from pyrender.constants import GLTF
        mat.emissiveTexture = pyrender.Texture(source=np.asarray(d["image"]), source_channels="RGB",
                                               sampler=pyrender.Sampler(wrapS=GLTF.REPEAT, wrapT=GLTF.REPEAT))
        mat.emissiveFactor = np.zeros(3)

    def _ambient(self):
        sky = self._sky_mean()
        tint = np.asarray(getattr(self.args, "ambient_tint", None) or [1.0, 1.0, 1.0], dtype=np.float64)
        return (sky * tint * float(self.args.ambient)).tolist()

    def _sky_mean(self) -> np.ndarray:
        sky = self.context.input_panorama(self.scene.get("skybox") or "panorama_sky")
        if sky is None:
            return np.array([0.5, 0.55, 0.65])
        arr = np.asarray(sky.image.convert("RGB"), dtype=np.float32) / 255.0
        upper = arr[: arr.shape[0] // 2]
        return (upper.reshape(-1, 3).mean(axis=0) ** 2.2)

    def _add_sun(self, ps: pyrender.Scene):
        sun = (self.scene.get("lighting") or {}).get("sun") or {}
        d = np.asarray(sun.get("direction") or [0.3, 0.8, -0.5], dtype=np.float64)
        if self.args.sun_az_el:
            # Debug override: aim the key light at az,el (deg) in the scene frame.
            az, el = (math.radians(float(v)) for v in self.args.sun_az_el.split(","))
            d = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
        yaw = math.radians(float(self.scene.get("skyboxRotation") or 0.0))
        cy, sy = math.cos(yaw), math.sin(yaw)
        d = np.array([cy * d[0] + sy * d[2], d[1], -sy * d[0] + cy * d[2]])
        d /= max(np.linalg.norm(d), 1e-6)
        d_gl = np.array([-d[0], d[1], d[2]])
        # pyrender lights shine down their local -Z: make +Z point toward the sun.
        z = d_gl
        x = np.cross([0.0, 1.0, 0.0], z)
        if np.linalg.norm(x) < 1e-6:
            x = np.array([1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2] = x, y, z
        colour = sun.get("color") or "#ffffff"
        rgb = np.array([int(colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]) if colour.startswith("#") else np.ones(3)
        intensity = float(sun.get("intensity") or 1.0) * float(self.args.sun_scale)
        ps.add(pyrender.DirectionalLight(color=rgb, intensity=intensity), pose=pose)
        self.log(f"  sun: toward {np.round(d, 3)}, intensity {intensity:.2f}")

    # Off unless RENDER_SCENE_LIGHT=1: the round-6 A/B judged it level on all three scenes (+7.6 MB each).
    # ── scene light (see LIGHT, docs/viewer/lighting.glsl) ──
    def _bake_light(self, ps: pyrender.Scene, camera_pos) -> None:
        """The shade tone and the air for this scene (LIGHT), the sun shadow map fitted round
        the camera (SHADOW_FIT), and the terrain layers' baked sun and sky visibility (each
        receiving primitive's _light: sun_vis, sky_vis, photo; drawn from TEXCOORD_1), with every primitive's
        light mode (`_if`). Kept on self.light for the exporter."""
        # RENDER_SCENE_LIGHT: 1 on, 0 off; unset, on where the scene has invented built surfaces
        # (the urban dressing's decks, walls and facades): flat ambient on those reads as a game
        # level beside the photograph, and they are what casts and takes a shadow.
        want = os.environ.get("RENDER_SCENE_LIGHT", "auto")
        if want == "auto":
            want = "1" if any(str(v[1]).startswith("urban_") for v in self.key_nodes.values() if v) else "0"
        if want != "1":
            self.light = None
            return
        from util import scene_light as SL
        sun_node = next((n for n in ps.light_nodes if isinstance(n.light, pyrender.DirectionalLight)), None)
        if sun_node is None:
            self.light = None
            return
        sun_gl = ps.get_pose(sun_node)[:3, 2].astype(np.float64)
        cam_gl = np.array([-float(camera_pos[0]), float(camera_pos[1]), float(camera_pos[2])])
        tone = SL.shadow_tone(self.scene, self._ambient(), SL.plan_cloudiness(self.context))
        tone = SL.lift_tone(tone, SL.photo_shade_ratio(self.context, log=self.log))
        if getattr(self, "_haze", None) is None:
            self._haze = SL.fit_haze(self.context, self.scene, log=self.log)
        LIGHT["tone"] = tuple(float(v) for v in tone)
        LIGHT["haze"] = (*[float(v) for v in self._haze["color"]], float(self._haze["scaleM"]))
        if getattr(self, "_sky_cols", None) is None:
            try:
                sky = self.context.input_panorama(self.scene.get("skybox") or "panorama_sky")
                self._sky_cols = SL.sky_colours(sky.image)
            except Exception as e:  # noqa: BLE001
                self.log(f"  light: sky colours by default ({e})")
                self._sky_cols = LIGHT["sky"]
        LIGHT["sky"] = self._sky_cols
        SHADOW_FIT["centre"] = cam_gl
        SHADOW_FIT["radius"] = float(((self.scene.get("lighting") or {}).get("fit") or {}).get("shadow_radius_m") or 60.0)
        kinds = {v: k for k, v in WIRE_COLOURS.items()}
        movers = {id(m[0]) for m in getattr(self, "mover_nodes", [])}
        cone_m = None
        patch = getattr(self, "_pano_patch", None)
        if patch is not None:
            cone_m = np.asarray(patch[0].metadata.get("cone_m"), dtype=np.float64)
        sun_c, sky_c, terr_c, recv = [], [], [], []

        def world(node, prim):
            pose = ps.get_pose(node)
            poses = prim.poses if prim.poses is not None else np.eye(4)[None]
            return [pose @ p for p in poses]

        def caster(node, prim):
            return pyrender.Primitive(positions=np.asarray(prim.positions, dtype=np.float32),
                                      indices=None if prim.indices is None else np.asarray(prim.indices),
                                      poses=np.stack(world(node, prim)), mode=prim.mode)

        for node in ps.mesh_nodes:
            kind = kinds.get(self.wire_nodes.get(node))
            keyed = self.key_nodes.get(node)
            for prim in node.mesh.primitives:
                tex = getattr(prim.material, "baseColorTexture", None)
                if id(node) in movers:
                    prim._if = (0.0, 1.0)                      # a boat: hazed, its own shading
                    continue
                if keyed is not None:
                    k, key = keyed
                    small = bool(getattr(node.mesh, "no_shadow", False))
                    # A small plant takes the ground's baked light where it stands. A large lit
                    # model (a tree, a deck, a wall, a lamp) takes the cast shade alone -- the
                    # sun shadow map round the viewer -- at its own height: the ground under a
                    # bridge deck is in the deck's shadow, the deck is not.
                    cast_only = (not small) and k == "mesh" and not key.endswith("_card")
                    prim._if = (1.0, 1.0) if (small or cast_only) else (0.0, 1.0)
                    prim._lm = small                           # the ground's baked light where it stands
                    if k in ("mesh", "mesh_unlit") and not key.endswith("_card"):
                        (sky_c if small else sun_c).append(caster(node, prim))
                    elif k in ("mesh", "mesh_unlit"):
                        sky_c.append(caster(node, prim))
                    if k == "mesh_unlit":
                        prim._if = (0.0, 0.0)
                    if k == "billboard":
                        node.mesh.no_shadow = True             # a flat photo cutout: it would cast a slab
                    continue
                if kind in ("terrain", "wall", "formation"):
                    # The ground's own shadows are baked (soft, the whole terrain); the shadow map
                    # round the camera is the objects' alone, in every renderer.
                    node.mesh.no_shadow = True
                if kind in ("terrain", "wall"):
                    terr_c.append(caster(node, prim))
                    prim._if = (1.0, 1.0)
                    recv.append((node, prim, 0.0))
                elif kind == "formation":
                    terr_c.append(caster(node, prim))
                    prim._if = (1.0, 0.0)
                    recv.append((node, prim, "cone"))
                elif kind == "water":
                    prim._if = (0.5, 0.0)
                elif kind in ("backdrop",):
                    prim._if = (0.0, 0.0)
                elif kind is None and prim.color_0 is not None and tex is None:
                    prim._if = (1.0, 1.0)                      # the grass field
                    prim._lm = True
                elif kind is None and prim.color_0 is not None:
                    src = getattr(tex, "source", None)
                    pano = src is not None and src.shape[1] >= 1.8 * src.shape[0]
                    if getattr(prim, "_cone_patch", False):
                        prim._if = (1.0, 0.0)
                        recv.append((node, prim, 1.0))
                    elif pano:
                        prim._if = (1.0, 0.0)
                        recv.append((node, prim, cone_m if cone_m is not None and len(cone_m) == len(prim.positions) else "cone"))
                    else:
                        prim._if = (1.0, 1.0)                  # a near-ground plate layer
                        recv.append((node, prim, 0.0))
        # How far to bake: the terrain's reach from the camera, at most 900 m.
        reach = 50.0
        pts_all, nrm_all, slices = [], [], []
        for node, prim, photo in recv:
            T = world(node, prim)[0]
            P = np.asarray(prim.positions, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
            N = (np.asarray(prim.normals, dtype=np.float64) @ T[:3, :3].T) if prim.normals is not None else None
            reach = max(reach, float(np.percentile(np.hypot(P[:, 0] - cam_gl[0], P[:, 2] - cam_gl[2]), 99.5)))
            slices.append((prim, photo, len(pts_all) and sum(len(p) for p in pts_all), len(P)))
            pts_all.append(P); nrm_all.append(N if N is not None else np.tile([0.0, 1.0, 0.0], (len(P), 1)))
        if not recv:
            self.light = None
            return
        P = np.concatenate(pts_all); N = np.concatenate(nrm_all)
        # One sample per position to the centimetre (the overlays repeat the terrain's vertices).
        q = np.round(P * 50.0).astype(np.int64)
        uq, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        radius = float(min(reach + 20.0, 900.0))
        el = math.degrees(math.asin(float(np.clip(sun_gl[1] / np.linalg.norm(sun_gl), -1.0, 1.0))))
        tshade = SL.terrain_shade(el)
        key = SL.bake_key(P[first], *[c.poses.reshape(-1, 16)[:, 12:15] for c in sun_c[:64]],
                          extra=f"v3|{np.round(sun_gl, 4)}|{radius:.1f}|{len(terr_c)}|{len(sun_c)}|{len(sky_c)}|{tshade:.3f}")
        t0 = time.time()
        hit = SL.CACHE / f"{key}.vis.npz"
        if hit.exists():
            z = np.load(hit)
            sv, kv0 = z["sun"].astype(np.float64), z["sky"].astype(np.float64)
            lm, lm_rect = z["lm"], [float(v) for v in z["lm_rect"]]
        else:
            tl = SL.TerrainLight(terr_c, sun_c, sky_c, sun_gl, cam_gl, radius, key=key, log=self.log, terrain_shade=tshade)
            sv, kv0 = tl.sun_vis(P[first], N[first]), tl.sky_vis(P[first], N[first])
            lm, lm_rect = tl.light_map(1024)
            np.savez_compressed(hit, sun=sv.astype(np.float32), sky=kv0.astype(np.float32), lm=lm, lm_rect=np.asarray(lm_rect))
        LIGHT["lightmap"] = (lm, lm_rect)
        LIGHT["lm_tex"] = None
        # Attached shade: a face turned from the sun is in its own shadow (a cliff's far side).
        nd = (N[first] / np.maximum(np.linalg.norm(N[first], axis=1, keepdims=True), 1e-9)) @ (sun_gl / np.linalg.norm(sun_gl))
        sv = (sv * np.clip((nd + 0.02) / 0.14, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip((nd + 0.02) / 0.14, 0.0, 1.0)))[inv]
        kv = kv0[inv]
        cone_dir = None
        for prim, photo, start, n in slices:
            s = slice(start, start + n)
            if isinstance(photo, str):
                if cone_dir is None:
                    cone_dir = self._cone_weight_fn(cam_gl)
                ph = cone_dir(P[s])
            else:
                ph = np.broadcast_to(np.asarray(photo, dtype=np.float64), (n,))
            if prim.texcoord_1 is not None:
                continue                  # TEXCOORD_1 taken: no baked light on this one
            prim._light = np.stack([sv[s], kv[s], ph], axis=-1).astype(np.float32)
            prim.texcoord_1 = np.stack([sv[s] + 2.0 * np.round(ph * 255.0), kv[s]], axis=-1).astype(np.float32)
            prim._buf_flags = None        # pyrender caches its attribute layout; TEXCOORD_1 changes it
        self.light = {"tone": [round(float(v), 4) for v in tone], "haze": self._haze, "sunGl": sun_gl.tolist(),
                      "sky": [[round(float(v), 4) for v in c] for c in LIGHT["sky"]],
                      "radius": radius, "shadowRadiusM": float(SHADOW_FIT["radius"]), "lightMap": (lm, lm_rect),
                      "terrainShade": round(tshade, 3)}
        self.log(f"  light: tone {np.round(tone, 3)}, haze {np.round(self._haze['color'], 3)} / {self._haze['scaleM']:.0f} m, "
                 f"baked {len(first)} points to {radius:.0f} m in {time.time() - t0:.1f} s "
                 f"(sun seen {float(sv.mean()):.2f}, sky {float(kv.mean()):.2f})")

    def _cone_weight_fn(self, cam_gl):
        """World points (GL frame) -> how much of the photographed cone they lie in (1 a degree
        inside its edge, 0 outside), seen from the capture point."""
        from util.captured_cone import captured_cone_from_context
        cone = captured_cone_from_context(self.context, 3600, 1800)
        if cone is None:
            return lambda pts: np.zeros(len(pts))
        u0, u1 = cone.u_range; v0, v1 = cone.v_range
        yaw = math.radians(float(self.scene.get("skyboxRotation") or 0.0))

        def f(pts):
            d = np.asarray(pts, dtype=np.float64) - cam_gl
            x, y, z = -d[:, 0], d[:, 1], d[:, 2]               # the server frame
            lon = np.degrees(np.arctan2(x, z) - yaw)
            lat = np.degrees(np.arctan2(y, np.hypot(x, z)))
            u = (lon / 360.0 + 0.5) * 3600.0
            v = (0.5 - lat / 180.0) * 1800.0
            e = np.minimum(np.minimum(u - u0, u1 - u) / 10.0, np.minimum(v - v0, v1 - v) / 10.0)
            return np.clip(e, 0.0, 1.0)
        return f


# ── shadows: small vegetation casts none ─────────────────────────────────────────
# pyrender's directional shadow map spans the whole scene (the grid and the shell
# to 500 m), so a texel is half a metre: a flower cannot cast a shadow at that
# resolution, only a blot, and a meadow of cards under a 20 deg sun was its own
# solid shadow (Rainier band21: the sun pass showed every plant black while the
# ground around it was lit). Unity does not shadow small vegetation either. A
# mesh flagged `no_shadow` is hidden during the shadow pass and drawn normally.
def _patch_anisotropy() -> None:
    """Anisotropic filtering on every texture pyrender uploads, as the viewer and Unity
    sample them: with trilinear alone the ground, the water and the backdrops a few
    degrees under the eye blurred to their mip levels' average."""
    import pyrender.texture as pt
    if getattr(pt.Texture, "_aniso_patched", False):
        return
    original = pt.Texture._add_to_context

    def _add_to_context(self):
        original(self)
        if self.source is None or os.environ.get("RENDER_ANISO", "1") == "0":
            return
        from OpenGL import GL
        try:
            top = float(GL.glGetFloatv(0x84FF))          # GL_MAX_TEXTURE_MAX_ANISOTROPY
            GL.glBindTexture(self.tex_type, self._texid)
            GL.glTexParameterf(self.tex_type, 0x84FE, min(top, 16.0))  # GL_TEXTURE_MAX_ANISOTROPY
        except Exception:  # noqa: BLE001 -- a context without the extension: trilinear as before
            pass

    pt.Texture._add_to_context = _add_to_context
    pt.Texture._aniso_patched = True


def shade_frame(renderer, ps, cam_node, flags, sky_img, yaw_deg: float, Rv: np.ndarray, exposure: float = 1.0,
                ssaa: int = 1, sky_cone=None) -> np.ndarray:
    """One frame's colour (uint8 RGB at the renderer's size): the scene, the sky composited
    under each edge pixel's uncovered part, at ssaa x ssaa samples per pixel (the frame
    rendered that much larger, camera intrinsics scaled, then box-filtered down).
    Multisampling smooths the geometry's edges; it does not sample a texture or a cutout's
    alpha more than once, and Rainier's meadow, Paris's leaves and every tile seen at a
    grazing angle shimmered between frames."""
    cam = cam_node.camera
    w0, h0 = renderer.viewport_width, renderer.viewport_height
    k = max(int(ssaa), 1)
    saved = (cam.fx, cam.fy, cam.cx, cam.cy)
    if k > 1:
        renderer.viewport_width, renderer.viewport_height = w0 * k, h0 * k
        cam.fx, cam.fy, cam.cx, cam.cy = (v * k for v in saved)
    try:
        colour, depth = renderer.render(ps, flags=flags)
        # Multisampling resolves an edge pixel as the geometry's colour mixed with the
        # clear colour (black) by its coverage: composited on depth alone, every
        # silhouette against the sky carried a dark rim, and the water apron's far
        # edge drew a black line along the whole horizon (Shark Fin). The sky goes in
        # under the uncovered part of each pixel next to it instead, the coverage
        # read from a flat white pass (the colour pass's alpha is a cutout texture's
        # own on cards and the backdrop, and a blend weight on the overlays).
        open_sky = depth <= 0.0
        coverage = np.ones(depth.shape + (1,), dtype=np.float32)
        if sky_img is not None and open_sky.any():
            from scipy.ndimage import binary_dilation
            edge = binary_dilation(open_sky, iterations=2) & ~open_sky
            if edge.any():
                white = render_coverage(renderer, ps)
                coverage[edge] = np.asarray(white)[..., :1][edge].astype(np.float32) / 255.0
        colour = colour[..., :3].astype(np.float32)
        if exposure != 1.0:
            colour = (colour / 255.0 * exposure).clip(0, 1) * 255.0
        if sky_img is not None:
            bg = render_sky(sky_img, yaw_deg, Rv, w0 * k, h0 * k, cam.fx, cam.fy, cam.cx, cam.cy, cone=sky_cone).astype(np.float32)
            colour = np.where(open_sky[..., None], bg, colour + (1.0 - coverage) * bg)
    finally:
        if k > 1:
            renderer.viewport_width, renderer.viewport_height = w0, h0
            cam.fx, cam.fy, cam.cx, cam.cy = saved
    if k > 1:
        colour = colour.reshape(h0, k, w0, k, 3).mean(axis=(1, 3))
    return colour.clip(0, 255).astype(np.uint8)


def _patch_shadow_pass() -> None:
    from pyrender.renderer import Renderer
    if getattr(Renderer, "_no_shadow_patched", False):
        return
    original = Renderer._shadow_mapping_pass

    def _shadow_mapping_pass(self, scene, light_node, flags):
        hidden = []
        for node in scene.mesh_nodes:
            if getattr(node.mesh, "no_shadow", False) and node.mesh.is_visible:
                node.mesh.is_visible = False
                hidden.append(node.mesh)
        try:
            return original(self, scene, light_node, flags)
        finally:
            for mesh in hidden:
                mesh.is_visible = True

    Renderer._shadow_mapping_pass = _shadow_mapping_pass
    Renderer._no_shadow_patched = True


_NO_SHADOW_CLASSES = ("flower", "plant", "grass", "bush", "shrub", "reed", "moss")


def casts_no_shadow(key: str) -> bool:
    """Small vegetation by its asset key (category_mesh_flower_3_v1, ..._card)."""
    m = re.match(r"category_mesh_([a-z_]+?)_\d+", key)
    return bool(m and m.group(1) in _NO_SHADOW_CLASSES)


# ── camera and sky ───────────────────────────────────────────────────────────────

# The capture camera's pitch (degrees, positive looking down) of the scene last given to
# camera_basis: the world is level, and the photograph's own view is pitched by this.
_CAPTURE_PITCH_DEG = 0.0


def camera_basis(scene: dict) -> tuple[np.ndarray, np.ndarray]:
    global _CAPTURE_PITCH_DEG
    _CAPTURE_PITCH_DEG = float(scene.get("capturePitchDeg") or 0.0)
    ext = scene.get("extrinsics") or {}
    R = np.array(ext.get("rotation") or np.eye(3).ravel(), dtype=np.float64).reshape(3, 3)
    t = np.array(ext.get("translation") or [0, 0, 0], dtype=np.float64)
    return R, t


def view_pose(R: np.ndarray, t: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    """Camera rotation (columns right, up, forward) and position in the server frame."""
    yaw = {"photo": 0.0, "left": 45.0, "right": -45.0, "back": 180.0, "step": 0.0, "high": 0.0, "down": 0.0}.get(view, 0.0)
    pitch = {"high": -20.0, "down": 40.0}.get(view, 0.0)
    if view in ("photo", "step"):
        # the photograph's own view: a camera tilted up to take in a building, drawn level,
        # showed the building a seventh of the frame too high against its photograph
        pitch = _CAPTURE_PITCH_DEG
    if view.startswith("orbit:"):
        # A frame of the slow pan: "orbit:<yaw degrees>", the capture camera turned
        # about its own up axis; "orbit:<yaw>/<pitch>" also tilts it (the viewer's sign:
        # negative looks down, so "orbit:0/-35" is the web viewer's 0/-35 shot).
        a = view.split(":", 1)[1].split("/")
        yaw = float(a[0])
        if len(a) > 1:
            pitch = -float(a[1])
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rv = R @ Ry @ Rx
    pos = t.copy()
    if view == "step":
        pos = pos + Rv[:, 2] * 2.0
    if view == "high":
        pos = pos + np.array([0.0, 2.5, 0.0]) + Rv[:, 2] * 1.0
    return Rv, pos


def gl_camera_pose(Rv: np.ndarray, pos: np.ndarray) -> np.ndarray:
    right, up, forward = Rv[:, 0], Rv[:, 1], Rv[:, 2]
    m = np.array([-1.0, 1.0, 1.0])
    pose = np.eye(4)
    pose[:3, 0] = right * m
    pose[:3, 1] = up * m
    pose[:3, 2] = -(forward * m)
    pose[:3, 3] = pos * m
    return pose


def sky_with_sea(context, scene: dict, img: PILImage.Image) -> PILImage.Image:
    """The skybox with the sea under its horizon, for a scene at sea. The water sheet
    ends a few hundred metres out, a fraction of a degree under the horizon, and past
    it the sky dome's own rows under the horizon showed: the skybox inpainting's smeared
    sky colours, a pale band between the far sea and the sky (Shark Fin, right of the
    fin). Each row under the horizon takes the photographed water's median colour on
    that row of the panorama (the water texture, sea texels only), the same at every
    longitude (the dome drifts with the clouds; an even band does not show it). The
    horizon's own row is feathered over a few pixels. Unchanged off the sea."""
    if (((scene.get("motion") or {}).get("water") or {}).get("kind")) != "sea":
        return img
    wt = context.input_image("water_photo_texture")
    wt = getattr(wt, "image", wt)
    if wt is None:
        return img
    sky = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = sky.shape[:2]
    w = np.asarray(wt.convert("RGBA").resize((W, H), PILImage.BILINEAR), dtype=np.float32)
    sea = w[..., 3] > 200
    rows = np.full((H, 3), np.nan, dtype=np.float32)
    for r in range(H // 2, H):
        if sea[r].sum() >= 24:
            rows[r] = np.median(w[r, sea[r], :3], axis=0)
    ok = np.flatnonzero(~np.isnan(rows[:, 0]))
    if ok.size < 4:
        return img
    from scipy.ndimage import gaussian_filter1d
    for c in range(3):
        rows[:, c] = gaussian_filter1d(np.interp(np.arange(H), ok, rows[ok, c]), max(1.0, H / 512.0), mode="nearest")
    v = (np.arange(H) + 0.5) / H
    wgt = np.clip((v - 0.5) * H / 3.0 + 0.5, 0.0, 1.0)[:, None, None]      # ~3 rows of feather at the horizon
    out = sky * (1.0 - wgt) + rows[:, None, :] * wgt
    return PILImage.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def _super_resolved(img, log=print):
    """util.super_resolve's Swin2SR x2 (cached), or the image as it is when the model is not
    there or RENDER_SR=0."""
    if os.environ.get("RENDER_SR", "1") == "0":
        return img
    try:
        from util.super_resolve import super_resolve_x2
        return super_resolve_x2(img, log=log)
    except Exception as e:  # noqa: BLE001
        log(f"  super-resolve: skipped ({e})")
        return img


def pano_cone_patch(context, image, uv: np.ndarray, weight: np.ndarray, margin_deg: float = 3.0,
                    sphere_px: int = 4096, sr: bool = True) -> dict | None:
    """The panorama layer's photographed cone as an overlay of its own, as the web bundle and
    this renderer both draw it. The layer's texture carries the photograph at its own
    resolution there (Terrain Texture Generation inlays it, 7536-7805 px round the sphere);
    the bundle's sphere is 4096 px. The patch is cut from that texture (so the two agree
    wherever both are drawn) and super-resolved x2 (Swin2SR, util.super_resolve). Returns
    {"image" (uint8 RGB), "uv" (per vertex, v from the top), "alpha" (per vertex),
    "pano_alpha" (the panorama layer's new per-vertex alpha)}: the patch carries w x m and
    the layer w (1 - m) / (1 - w m), m being 1 a degree inside the patch's edge and 0 at it,
    so drawn in that order the two weigh w together. None when the cone is not sharper than
    the sphere. image: the layer's texture (H, W, 3+), uv: (n, 2) in [0, 1], v from the top."""
    if image is None or margin_deg <= 0.0:
        return None
    from util.captured_cone import captured_cone_from_context, cone_patch_rect
    H, W = image.shape[:2]
    if W <= sphere_px * 1.05:
        return None
    cone = captured_cone_from_context(context, W, H)
    if cone is None:
        return None
    c0, r0, c1, r1 = cone_patch_rect(cone, margin_deg)
    px, py = np.asarray(uv[:, 0], dtype=np.float64) * W, np.asarray(uv[:, 1], dtype=np.float64) * H
    inset = np.minimum(np.minimum(px - c0, c1 - px) / (W / 360.0), np.minimum(py - r0, r1 - py) / (H / 180.0))
    m = np.clip(inset / 1.0, 0.0, 1.0)
    w = np.clip(np.asarray(weight, dtype=np.float64), 0.0, 1.0)
    alpha = w * m
    pano_alpha = np.where(1.0 - alpha > 1e-3, w * (1.0 - m) / np.maximum(1.0 - alpha, 1e-3), 0.0)
    a = np.asarray(image[r0:r1, c0:c1])
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    patch = PILImage.fromarray(np.ascontiguousarray(a[..., :3]))
    if sr:
        patch = _super_resolved(patch)
    return {"image": np.asarray(patch), "uv": np.stack([(px - c0) / (c1 - c0), (py - r0) / (r1 - r0)], axis=-1).astype(np.float32),
            "alpha": alpha.astype(np.float32), "pano_alpha": pano_alpha.astype(np.float32), "m": m.astype(np.float32)}


def split_cone_alpha(w: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(panorama layer alpha, patch alpha) for the layer's weight w and the patch's coverage m."""
    a = w * m
    return np.where(1.0 - a > 1e-3, w * (1.0 - m) / np.maximum(1.0 - a, 1e-3), 0.0).astype(np.float32), a.astype(np.float32)


def edge_colour(context, img: PILImage.Image, what: str, log, layer=None) -> PILImage.Image:
    """An equirect texture (the sky, the water) with the outpainting's colour brought to the photograph's at the
    photographed cone's edge and left as generated further out (util.captured_cone.harmonise_to_photo): the cone
    showed as a rectangle of deeper sky and greener water. Alpha is kept. RENDER_EDGE_COLOUR=0 leaves it."""
    if os.environ.get("RENDER_EDGE_COLOUR", "1") == "0" or img is None:
        return img
    try:
        from util.captured_cone import captured_cone_from_context, harmonise_to_photo
        cone = captured_cone_from_context(context, *img.size)
        if cone is None:
            return img
        if layer is None and img.mode == "RGBA":
            layer = np.asarray(img.getchannel("A")) > 127          # the water where the texture has it
        out, info = harmonise_to_photo(img.convert("RGB"), cone, layer=layer)
        gains = [l["edge_gain"] for l in info["layers"] if l]
        log(f"  {what}: colour at the photograph's edge carried outward (edge gains {gains})")
        # And the thin straight lines left in the sky where the photograph's edge and the painted tiles meet
        # (drawn as an arc overhead): redrawn from the rows either side, which takes the small step there too.
        if what == "sky" and os.environ.get("RENDER_SKY_LINES", "1") != "0":
            from util.captured_cone import repair_sky_lines
            out, nrows = repair_sky_lines(out, layer)
            log(f"  {what}: {nrows} row(s) of thin lines repaired")
        if img.mode == "RGBA":
            out = out.convert("RGBA")
            out.putalpha(img.getchannel("A"))
        return out
    except Exception as e:  # noqa: BLE001
        log(f"  {what}: edge colour kept ({type(e).__name__}: {e})")
        return img


def sky_image(context, scene: dict, img: PILImage.Image, whole: bool = True, sr: bool = True):
    """The skybox as every renderer draws it: (sky, patch, rect). sky: sky_with_sea. patch:
    the photographed sky at the photograph's resolution, the photograph inlaid where both it
    and the sky mask call it sky (util.captured_cone.sky_cone_patch), super-resolved x2, to
    be drawn over the sky inside rect (uv, v from the top; render_sky's `cone`), or None.
    The skybox is 4096 px round the sphere, about half the photograph's resolution there:
    the photographed clouds drew soft. whole=True: the sky alone, the patch pasted in at
    the sky's own resolution (for anything that wants one image)."""
    img = edge_colour(context, sky_with_sea(context, scene, img), "sky", lambda m: print(m, flush=True), layer=context.input_sky_mask())
    made = None
    if os.environ.get("RENDER_SKY_INLAY", "1") != "0":
        try:
            from util.captured_cone import sky_cone_patch
            made = sky_cone_patch(context, img.convert("RGB"), context.input_sky_mask())
        except Exception as e:  # noqa: BLE001 -- the sky as before
            print(f"sky: no photo inlay ({e})", flush=True)
    if not made:
        return img if whole else (img, None, None)
    patch, rect = made
    if sr:
        patch = _super_resolved(patch)
    if whole:
        W, H = img.size
        box = (int(round(rect[0] * W)), int(round(rect[1] * H)), int(round(rect[2] * W)), int(round(rect[3] * H)))
        out = img.copy()
        out.paste(patch.resize((box[2] - box[0], box[3] - box[1]), PILImage.LANCZOS), box[:2])
        return out
    return img, patch, rect


def render_sky(sky_img: PILImage.Image, yaw_deg: float, Rv: np.ndarray, width: int, height: int,
               fx: float, fy: float, cx: float, cy: float, cone=None) -> np.ndarray:
    """cone: (patch PIL image, (u0, v0, u1, v1)) from sky_image, drawn over the sky inside its
    rect and faded in over its outer degree, as the viewer and Unity draw sky.cone."""
    arr = np.asarray(sky_img.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    j, i = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.stack([(j - cx) / fx, -(i - cy) / fy, np.ones_like(j)], axis=-1)
    d = d @ Rv.T
    lon = np.arctan2(d[..., 0], d[..., 2]) - math.radians(yaw_deg)
    lat = np.arctan2(d[..., 1], np.hypot(d[..., 0], d[..., 2]))
    cols = np.mod((lon + np.pi) / (2 * np.pi), 1.0) * W - 0.5
    rows = ((0.5 - lat / np.pi) * H - 0.5).clip(0, H - 1)
    out = np.stack([map_coordinates(arr[..., c], [rows.ravel(), cols.ravel()], order=1, mode="wrap").reshape(height, width) for c in range(3)], axis=-1)
    if cone is not None and cone[0] is not None:
        patch, (u0, v0, u1, v1) = cone
        pa = np.asarray(patch.convert("RGB"), dtype=np.float32)
        ph, pw = pa.shape[:2]
        u = np.mod((lon + np.pi) / (2 * np.pi), 1.0)
        v = 0.5 - lat / np.pi
        qu, qv = (u - u0) / (u1 - u0), (v - v0) / (v1 - v0)
        e = np.clip(np.minimum(np.minimum(qu, 1 - qu) * (u1 - u0) * 360.0, np.minimum(qv, 1 - qv) * (v1 - v0) * 180.0), 0.0, 1.0)
        if (e > 0).any():
            pc = (qu * pw - 0.5).clip(0, pw - 1)
            pr = (qv * ph - 0.5).clip(0, ph - 1)
            sel = e > 0
            for c in range(3):
                out[..., c][sel] += e[sel] * (map_coordinates(pa[..., c], [pr[sel], pc[sel]], order=1, mode="nearest") - out[..., c][sel])
    return out.clip(0, 255).astype(np.uint8)


def expected_water_velocity(builder, depth: np.ndarray, water: np.ndarray, Rv: np.ndarray, pos: np.ndarray,
                            fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """--anim-masks: the screen velocity (px/s, [H, W, 2]) the water's flow field gives each
    water pixel: the pixel's world point (from the depth) moved one second along the field,
    projected back. Zero off the water or without a field."""
    H, W = depth.shape
    out = np.zeros((H, W, 2), dtype=np.float32)
    ff = getattr(builder, "_flow_field", None)
    if ff is None or not water.any():
        return out
    i, j = np.nonzero(water)
    z = depth[i, j].astype(np.float64)
    cam = np.stack([(j + 0.5 - cx) / fx * z, -(i + 0.5 - cy) / fy * z, z], axis=-1)   # right, up, forward
    world = pos[None, :] + cam @ Rv.T                                                   # server frame
    vel = ff.sample(world[:, 0], world[:, 2])
    moved = world.copy()
    moved[:, 0] += vel[:, 0]
    moved[:, 2] += vel[:, 1]
    c2 = (moved - pos[None, :]) @ Rv
    ok = c2[:, 2] > 0.1
    u2 = np.where(ok, c2[:, 0] / np.maximum(c2[:, 2], 0.1) * fx + cx, j + 0.5)
    v2 = np.where(ok, -c2[:, 1] / np.maximum(c2[:, 2], 0.1) * fy + cy, i + 0.5)
    out[i, j, 0] = u2 - (j + 0.5)
    out[i, j, 1] = v2 - (i + 0.5)
    return out


# ── main ─────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="output directory (default: scratch/render/<run-id>)")
    ap.add_argument("--scene", type=Path, default=None,
                    help="render this scene.json instead of the newest one in run_dir (the exposure fit's lit copy)")
    ap.add_argument("--config", type=Path, default=ROOT / "server" / "config.yaml")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--views", default="photo,left,right,step", help="comma list of photo,left,right,back,step,high,down")
    ap.add_argument("--terrain-texture", type=int, default=2048, help="baked terrain texture size (px)")
    ap.add_argument("--no-grass", action="store_true")
    ap.add_argument("--ssaa", type=int, default=2,
                    help="colour frames rendered at N x N samples per pixel and box-filtered down (1 = off)")
    ap.add_argument("--plate-hard-edge", action="store_true",
                    help="debug: the near-ground plate at the material's own disc and colour (no hand-over, no harmonising)")
    ap.add_argument("--orbit", type=int, default=0, help="render N frames of a full turn about the capture camera and encode orbit.mp4")
    ap.add_argument("--fps", type=int, default=24, help="frame rate of orbit.mp4 / animate.mp4")
    ap.add_argument("--fov", type=float, default=0.0,
                    help="square frames this many degrees across both ways, in place of the photograph's lens (a sweep round the viewer)")
    ap.add_argument("--walk-fov", type=float, default=45.0,
                    help="--orbit: vertical field of view (degrees) for a turn about the camera when the photograph's own is "
                         "under 30 (a telephoto photograph would turn as a telescope); 0 keeps the photograph's")
    ap.add_argument("--animate", type=float, default=0.0,
                    help="render this many seconds of the scene's motion (scene.json 'motion': plants in the wind, "
                         "boats on the water, the water's flow, the sky's drift) from the capture camera -> animate.mp4")
    ap.add_argument("--sound", type=Path, default=None, metavar="BUNDLE",
                    help="--animate: give animate.mp4 the scene's sounds, heard from the capture camera: a web scene bundle "
                         "of this run with a sounds section (export-web-scene.py; server/pipeline/soundscape/mix.py)")
    ap.add_argument("--anim-masks", action="store_true",
                    help="--animate: also write anim_masks.npz (per-frame labels: 0 sky, 1 water, 2 vegetation, "
                         "3 other, 10+k mover k; and the water's expected screen velocity) for scratch/r4/anim/metrics.py")
    ap.add_argument("--resume", action="store_true", help="--orbit: keep the frames already in --out and render the rest")
    ap.add_argument("--flat-terrain", action="store_true", help="debug: terrain as flat grey facets, no texture")
    ap.add_argument("--no-pbr-maps", action="store_true", help="ignore normal/occlusion/metallic-roughness textures on assets")
    ap.add_argument("--material", type=Path, default=None, help="use this saved splat_material directory instead of the run's")
    ap.add_argument("--only", default="", help="render only placed objects whose name contains this (environment meshes always render)")
    ap.add_argument("--exclude", default="", help="skip placed objects whose name contains this")
    ap.add_argument("--env-exclude", default=None, help="skip environment meshes (terrain/water/treeline/backdrop/formation_N) whose name contains this")
    ap.add_argument("--sun-scale", type=float, default=2.0, help="directional light intensity per unit of the scene's sun intensity")
    ap.add_argument("--ambient", type=float, default=0.45, help="ambient as a fraction of the sky's mean colour")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--light-passes", action="store_true",
                    help="for the photo view also write photo_pass_{sun,amb,unlit}.npy: the frame lit by the sun alone, "
                         "the ambient alone and by nothing (what Exposure Fit fits the light scales on)")
    ap.add_argument("--no-fit", action="store_true", help="ignore the run's Exposure Fit (render at the unfitted light scales)")
    ap.add_argument("--no-shadows", action="store_true")
    ap.add_argument("--wireframe", action="store_true",
                    help="also write each frame with the triangle edges over it (<view>_wire.png; --orbit: wire_NNNN.png and orbit_wire.mp4)")
    ap.add_argument("--sun-az-el", default=None, help="debug: aim the sun at 'az,el' degrees instead of the scene's direction")
    ap.add_argument("--ids", action="store_true", help="also write <view>_object_ids.npy/.json: which placed model each pixel shows")
    ap.add_argument("--before-stage", default=None,
                    help="draw the run as this stage found it: only the stages before it (a stage measuring its own change)")
    ap.add_argument("--mesh-dir", type=Path, default=None,
                    help="models the run does not have yet, as <key>.glb (Mesh.save): a stage previewing what it is about to add")
    ap.add_argument("--save-depth", action="store_true", help="also write <view>_depth.npy (metres, 0 where only sky)")
    ap.add_argument("--pano-uv", choices=["baked", "analytic"], default="baked",
                    help="terrain panorama layer through the mesh's baked TEXCOORD_1 (what Unity samples) or the analytic projection")
    args = ap.parse_args()
    global NO_PBR_MAPS
    NO_PBR_MAPS = bool(args.no_pbr_maps)

    run_dir = args.run_dir.resolve()
    # Not inside the run directory: the context loader treats its subdirectories
    # as stage caches.
    out = (args.out or (ROOT / "scratch" / "render" / run_dir.name)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731

    t0 = time.time()
    context = load_context(run_dir, args.config, args.before_stage)
    if args.mesh_dir is not None:
        # a model the run lacks, from --mesh-dir (the run's own come first)
        from scene.mesh import Mesh as _Mesh
        _own, _extra = context.input_mesh, {}

        def _input_mesh(name, _own=_own, _extra=_extra, _dir=args.mesh_dir.resolve()):
            m = _own(name)
            if m is None and isinstance(name, str) and (_dir / f"{name}.glb").is_file():
                if name not in _extra:
                    _extra[name] = _Mesh.load(_dir / f"{name}.glb")
                m = _extra[name]
            return m
        context.input_mesh = _input_mesh
    from pipeline.pipeline_context import ContextKey
    # The scene.json of the last stage in pipeline order that wrote one (util/scene_pick.py), not
    # the newest file: replaying an earlier stage must not hide later stages' edits.
    from util.scene_pick import last_scene_path
    scene_path = args.scene or last_scene_path(run_dir, args.config)
    scene = json.loads(scene_path.read_text())
    log(f"scene: {len(scene['objects'])} objects from {scene_path.parent.name} (loaded in {time.time() - t0:.1f} s)")
    # The fitted light scales (pipeline/lighting/exposure_fit.py). A scene.json
    # written after the fit carries them in lighting.fit with the sun's intensity
    # already scaled; Scene Generation's (read above) does not, so the fit file
    # scales both here.
    fit = (scene.get("lighting") or {}).get("fit")
    fit_path = run_dir / "Exposure Fit" / "exposure_fit.json"
    args.ambient_tint, args.object_gain = None, 1.0
    args.object_gains = {}
    if not args.no_fit:
        src = fit if fit else (json.loads(fit_path.read_text()) if fit_path.exists() else {})
        tint = src.get("ambient_tint")
        if isinstance(tint, (list, tuple)) and len(tint) == 3:
            args.ambient_tint = [float(v) for v in tint]
        args.object_gain = float(src.get("object_gain") or 1.0)
        grade = src.get("grade")
        if isinstance(grade, dict) and np.asarray(grade.get("matrix") or [], dtype=np.float64).shape == (3, 3):
            LIGHT["grade"] = tuple(tuple(float(v) for v in row) for row in grade["matrix"])
            log(f"colour grade (Scene Continuity): rows {[[round(v, 3) for v in r] for r in LIGHT['grade']]}")
        gains = src.get("object_gains")
        args.object_gains = {str(k): [float(x) for x in v] for k, v in gains.items()} if isinstance(gains, dict) else {}
        if args.object_gains:
            log(f"exposure fit: {len(args.object_gains)} model(s) with a colour gain of their own")
        if args.ambient_tint or args.object_gain != 1.0:
            log(f"exposure fit: ambient tint {args.ambient_tint}, object albedo x{args.object_gain:.2f}")
        if fit:
            args.ambient *= float(fit.get("ambient_scale") or 1.0)
            log(f"exposure fit (scene): ambient x{float(fit.get('ambient_scale') or 1.0):.2f}, sun already x{float(fit.get('sun_scale') or 1.0):.2f}")
        elif fit_path.exists():
            fit = json.loads(fit_path.read_text())
            args.sun_scale *= float(fit.get("sun_scale") or 1.0)
            args.ambient *= float(fit.get("ambient_scale") or 1.0)
            log(f"exposure fit (file): sun x{float(fit.get('sun_scale') or 1.0):.2f}, ambient x{float(fit.get('ambient_scale') or 1.0):.2f}")

    intr = context.input_intrinsics(ContextKey.INTRINSICS)
    photo = context.input_image(ContextKey.INPUT)
    if intr is not None:
        aspect = intr.height / intr.width
        fx = intr.fx * args.width / intr.width
        fy = intr.fy * args.width / intr.width
    else:
        aspect = 2.0 / 3.0
        fx = fy = args.width / (2.0 * math.tan(math.radians(30.0)))
    width = int(args.width)
    height = int(round(width * aspect))
    cx, cy = width / 2.0, height / 2.0
    if args.fov > 0:
        height = width
        cx, cy = width / 2.0, height / 2.0
        fx = fy = width / (2.0 * math.tan(math.radians(args.fov) / 2.0))
    vfov = 2.0 * math.atan(height / (2.0 * fy))
    if args.orbit and args.walk_fov > 0 and args.fov <= 0 and math.degrees(vfov) < 30.0:
        # Looking round from where a long lens stood: the photograph's own field of view is a
        # telescope. The turn is drawn at a walking field of view (the web viewer does the same).
        k_fov = math.tan(vfov / 2.0) / math.tan(math.radians(args.walk_fov) / 2.0)
        log(f"orbit: the photograph is {math.degrees(vfov):.1f} deg tall; the turn is drawn at {args.walk_fov:.0f} deg")
        fx, fy = fx * k_fov, fy * k_fov
        vfov = math.radians(args.walk_fov)

    R, t = camera_basis(scene)
    sky = context.input_panorama(scene.get("skybox") or "panorama_sky")
    sky_cone = None
    if sky is not None:
        sky.image, cone_img, cone_rect = sky_image(context, scene, sky.image, whole=False)
        sky_cone = (cone_img, cone_rect) if cone_img is not None else None
    yaw = float(scene.get("skyboxRotation") or 0.0)

    _patch_shadow_pass()
    _patch_shadow_fit()
    _patch_anisotropy()
    renderer = pyrender.OffscreenRenderer(width, height)
    renderer._renderer._program_cache = ShaderProgramCache(shader_dir=cutout_shader_dir())
    flags = pyrender.RenderFlags.NONE if args.no_shadows else pyrender.RenderFlags.SHADOWS_DIRECTIONAL

    builder = SceneBuilder(context, scene, args, log)
    results = {}
    _patch_anim_uniforms()      # also the terrain detail's per-primitive td
    if args.animate > 0:
        motion = scene.get("motion") or {}
        wind = motion.get("wind") or {}
        wd = math.radians(float(wind.get("directionDeg", 0.0)))
        # GL mirrors X: the wind's server-frame (sin, cos) becomes (-sin, cos).
        ANIM["wind"] = (-math.sin(wd), math.cos(wd), max(float(wind.get("speedMs", 2.0)), 0.5), 25.0)
        wm = motion.get("water") or {}
        ANIM["surf"] = (float(wm.get("waveSpeedMs") or 3.0), float(wm.get("swellPeriodS") or 10.0))
        flow_path = None
        for cand in ([scene_path.parent / "water_flow.npz"] if scene_path is not None else []) + [run_dir / "Scene Motion" / "water_flow.npz"]:
            if cand.is_file():
                flow_path = cand
                break
        if flow_path is not None:
            sys.path.insert(0, str(ROOT / "server"))
            from pipeline.scene_motion.flow_field import FlowField
            builder._flow_field = FlowField.load(flow_path)
            log(f"animate: water flow from {flow_path}")
        sky_m = motion.get("sky") or {}
        right = R[:, 0][[0, 2]]
        sd = math.radians(float(sky_m.get("directionDeg", 0.0)))
        sky_rate = float(sky_m.get("angularSpeedDegS", 0.0)) * float(np.sign(np.dot([math.sin(sd), math.cos(sd)], right / max(np.linalg.norm(right), 1e-9))))
        frames = int(round(args.animate * args.fps))
        Rv, pos = view_pose(R, t, "photo")
        zfar = float(scene.get("farClipPlane") or 300.0) * 1.5
        ps, stats = builder.build(pos, vfov)
        anim_cam = ps.add(pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=zfar), pose=gl_camera_pose(Rv, pos))
        log(f"animate: {frames} frames, {len(builder.mover_nodes)} moving object(s), sky {sky_rate:+.3f} deg/s; {stats}")
        mask_frames = []
        if args.anim_masks:
            seg_map = {n: (3, 0, 0) for n in ps.mesh_nodes}
            for n, tag in builder.anim_tags.items():
                seg_map[n] = (1, 0, 0) if tag == "water" else (2, 0, 0)
            for k, (n, *_rest) in enumerate(builder.mover_nodes):
                seg_map[n] = (10 + k, 0, 0)
        for i in range(frames):
            tt = i / float(args.fps)
            ANIM["time"] = tt
            builder.pose_movers(ps, tt)
            colour = shade_frame(renderer, ps, anim_cam, flags, sky.image if sky is not None else None,
                                 yaw + sky_rate * tt, Rv, args.exposure, args.ssaa, sky_cone)
            if args.anim_masks:
                depth = renderer.render(ps, flags=pyrender.RenderFlags.DEPTH_ONLY)
                seg, _ = renderer.render(ps, flags=pyrender.RenderFlags.SEG, seg_node_map=seg_map)
                lab = np.asarray(seg)[..., 0].astype(np.uint8)
                lab[depth <= 0.0] = 0
                mask_frames.append(lab)
                if i == 0:
                    water_vel = expected_water_velocity(builder, depth, lab == 1, Rv, pos, fx, fy, cx, cy)
            PILImage.fromarray(colour, "RGB").save(out / f"anim_{i:04d}.png")
            if i < 2 or i % 48 == 0:
                log(f"anim_{i:04d}: t={tt:.2f} s")
        sys.path.insert(0, str(ROOT / "scripts"))
        from frames_to_mp4 import encode as encode_mp4
        mp4 = encode_mp4(sorted(out.glob("anim_*.png")), out / "animate.mp4", args.fps)
        if args.sound is not None:
            sys.path.insert(0, str(ROOT / "server"))
            from pipeline.soundscape import mix as sound_mix
            track = sound_mix.mix(args.sound, frames / float(args.fps), log=log)
            if track is None:
                log(f"animate: {args.sound} has no sounds; the video is silent")
            else:
                sound_mix.write_wav(out / "animate.wav", track)
                silent = out / "animate_silent.mp4"
                Path(mp4).replace(silent)
                mp4 = sound_mix.mux(silent, track, out / "animate.mp4")
                silent.unlink()
                log(f"animate: sound from {args.sound} -> {mp4}")
        if args.anim_masks:
            np.savez_compressed(out / "anim_masks.npz", labels=np.stack(mask_frames), water_vel=water_vel, fps=args.fps,
                                movers=np.array(len(builder.mover_nodes)))
        log(f"animate: {frames} frames at {args.fps} fps -> {mp4}")
        renderer.delete()
        log(f"done in {time.time() - t0:.1f} s")
        return 0
    views = [v.strip() for v in args.views.split(",") if v.strip()]
    if args.orbit > 0:
        views = [f"orbit:{(360.0 * i / args.orbit):.4f}" for i in range(args.orbit)]
    orbit_ps = orbit_cam = orbit_stats = None
    for vi, view in enumerate(views):
        fname = f"orbit_{vi:04d}" if view.startswith("orbit:") else view
        Rv, pos = view_pose(R, t, view)
        t1 = time.time()
        zfar = float(scene.get("farClipPlane") or 300.0) * 1.5
        if view.startswith("orbit:") and args.resume and (out / f"{fname}.png").is_file():
            continue
        if args.light_passes and view == "photo":
            # The frame is linear in the lights: U (nothing lit: the emissive
            # photo content), S (sun only), A (ambient only) let a fit solve
            # clip(U + s (S - U) + a (A - U)) against the photograph.
            base_sun, base_amb = args.sun_scale, args.ambient
            for tag, sun_scale, ambient in (("sun", base_sun, 0.0), ("amb", 0.0, base_amb), ("unlit", 0.0, 0.0)):
                args.sun_scale, args.ambient = sun_scale, ambient
                ps_pass, _ = builder.build(pos, vfov)
                ps_pass.add(pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=zfar), pose=gl_camera_pose(Rv, pos))
                c_pass, _ = renderer.render(ps_pass, flags=flags)
                np.save(out / f"photo_pass_{tag}.npy", (c_pass[..., :3].astype(np.float32) / 255.0).astype(np.float16))
            args.sun_scale, args.ambient = base_sun, base_amb
            log(f"photo: light passes written (sun, ambient, unlit)")
            # Which placed model each pixel shows, for the fit of each model's own
            # colour: the flat-colour pass, one colour per model, everything else
            # black (drawn, so that it hides what stands behind it).
            try:
                keys = sorted({kk for kk in builder.key_nodes.values()})
                index = {kk: i + 1 for i, kk in enumerate(keys)}
                colours = {node: (0, 0, 0) for node in ps_pass.mesh_nodes}
                for node, kk in builder.key_nodes.items():
                    if node in colours:
                        i = index[kk]
                        colours[node] = (i & 255, (i >> 8) & 255, 255)
                seg, _ = renderer.render(ps_pass, flags=pyrender.RenderFlags.SEG, seg_node_map=colours)
                seg = np.asarray(seg)[..., :3].astype(np.int64)
                ids = np.where(seg[..., 2] == 255, seg[..., 0] + (seg[..., 1] << 8), 0)
                ids[ids > len(keys)] = 0
                np.save(out / "photo_object_ids.npy", ids.astype(np.uint16))
                (out / "photo_object_ids.json").write_text(json.dumps([list(kk) for kk in keys]))
                log(f"photo: object-id pass written ({len(keys)} models, {int((ids > 0).sum())} px)")
            except Exception as exc:  # the fit goes on without it
                log(f"photo: no object-id pass ({type(exc).__name__}: {exc})")
        if view.startswith("orbit:") and orbit_ps is not None:
            # The turn keeps the camera where it is: one scene, built and uploaded once, and
            # only the camera's pose changes (a rebuild per frame cost 8-12 s of the frame).
            ps, stats = orbit_ps, orbit_stats
            ps.set_pose(orbit_cam, gl_camera_pose(Rv, pos))
        else:
            ps, stats = builder.build(pos, vfov)
            cam = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=zfar)
            cam_node = ps.add(cam, pose=gl_camera_pose(Rv, pos))
            if view.startswith("orbit:"):
                orbit_ps, orbit_cam, orbit_stats = ps, cam_node, stats
        colour = shade_frame(renderer, ps, orbit_cam if view.startswith("orbit:") else cam_node, flags,
                             sky.image if sky is not None else None, yaw, Rv, args.exposure, args.ssaa, sky_cone)
        if args.wireframe or args.save_depth:
            depth = renderer.render(ps, flags=pyrender.RenderFlags.DEPTH_ONLY)
        img = PILImage.fromarray(colour, "RGB")
        img.save(out / f"{fname}.png")
        if args.ids:
            # Which placed model each pixel shows, in every view (pipeline/scene_review points at them).
            try:
                keys = sorted({kk for kk in builder.key_nodes.values()})
                index = {kk: i + 1 for i, kk in enumerate(keys)}
                colours = {node: (0, 0, 0) for node in ps.mesh_nodes}
                for node, kk in builder.key_nodes.items():
                    if node in colours:
                        colours[node] = (index[kk] & 255, (index[kk] >> 8) & 255, 255)
                seg, _ = renderer.render(ps, flags=pyrender.RenderFlags.SEG, seg_node_map=colours)
                seg = np.asarray(seg)[..., :3].astype(np.int64)
                ids = np.where(seg[..., 2] == 255, seg[..., 0] + (seg[..., 1] << 8), 0)
                ids[ids > len(keys)] = 0
                np.save(out / f"{fname}_object_ids.npy", ids.astype(np.uint16))
                (out / f"{fname}_object_ids.json").write_text(json.dumps([list(kk) for kk in keys]))
                (out / f"{fname}_camera.json").write_text(json.dumps({"rotation": Rv.tolist(), "position": [float(v) for v in pos], "fx": float(fx), "fy": float(fy),
                                                                      "cx": float(cx), "cy": float(cy), "width": int(colour.shape[1]), "height": int(colour.shape[0])}))
            except Exception as exc:  # noqa: BLE001
                log(f"{fname}: no object-id pass ({type(exc).__name__}: {exc})")
        if args.wireframe:
            seg, wire_depth = render_wire(renderer, ps, builder.wire_nodes)
            wname = f"wire_{vi:04d}" if view.startswith("orbit:") else f"{fname}_wire"
            wire_overlay(colour, seg, wire_depth, depth).save(out / f"{wname}.png")
        if args.save_depth:
            np.save(out / f"{fname}_depth.npy", depth.astype(np.float16))
            # And each pixel's ground distance from the camera (metres across, not
            # along the view), for measurements made in rings around the player.
            k = depth.shape[1] / colour.shape[1]
            py_, px_ = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
            ray = np.stack([(px_ / k - cx) / fx, -(py_ / k - cy) / fy, np.ones_like(depth)], -1) * depth[..., None]
            off = ray @ Rv.T
            np.save(out / f"{fname}_ground_r.npy", np.where(depth > 0, np.hypot(off[..., 0], off[..., 2]), 0).astype(np.float16))
        if not view.startswith("orbit:"):
            results[view] = img
        if not view.startswith("orbit:") or vi < 3 or vi % 20 == 0:
            log(f"{fname}: {stats} in {time.time() - t1:.1f} s -> {out / f'{fname}.png'}")
    if args.orbit > 0:
        sys.path.insert(0, str(ROOT / "scripts"))
        from frames_to_mp4 import encode as encode_mp4
        frames = sorted(out.glob("orbit_*.png"))
        mp4 = encode_mp4(frames, out / "orbit.mp4", args.fps)
        log(f"orbit: {len(frames)} frames at {args.fps} fps -> {mp4}")
        if args.wireframe:
            frames = sorted(out.glob("wire_*.png"))
            mp4 = encode_mp4(frames, out / "orbit_wire.mp4", args.fps)
            log(f"orbit, wireframe: {len(frames)} frames at {args.fps} fps -> {mp4}")

    if "photo" in results and photo is not None:
        ph = photo.image.convert("RGB").resize((width, height), PILImage.LANCZOS)
        sheet = PILImage.new("RGB", (width * 2 + 10, height + 24), (255, 255, 255))
        sheet.paste(ph, (0, 24))
        sheet.paste(results["photo"], (width + 10, 24))
        d = ImageDraw.Draw(sheet)
        d.text((4, 4), "input photograph", fill=(0, 0, 0))
        d.text((width + 14, 4), "render from the capture camera", fill=(0, 0, 0))
        sheet.save(out / "compare.png")
        log(f"compare: {out / 'compare.png'}")
    renderer.delete()
    log(f"done in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
