# Web scene bundle, format 1

What `scripts/export-web-scene.py` writes for one run and the website's three.js viewer
(`docs/viewer/`) loads. One directory per scene: `docs/viewer/scenes/<slug>/`.

## Frame

Everything is in the **GL / three.js frame**: the pipeline's server frame (left-handed,
+X right, +Y up, +Z forward) with **X negated** (render-scene.py's `_MIRROR`). +Y is up.
The capture camera's forward is given explicitly (`camera.forward`); it is close to +Z.
Units are metres and seconds.

## manifest.json

```json
{
  "format": 1,
  "name": "Paris", "slug": "paris", "run": "<run id>", "round": "r3",
  "built": "<ISO 8601 time>",
  "camera": {"position": [x, y, z], "forward": [x, y, z], "up": [x, y, z],
             "fovYDeg": 51.2, "aspect": 1.5, "eyeHeightM": 1.6, "walkRadiusM": 3.0},
  "sky": {"image": "sky.jpg", "yawDeg": 0.0, "driftDegS": 0.0,
          "cone": {"image": "sky_cone.jpg", "rect": [u0, v0, u1, v1]}},    // cone: or null
  "env": "env.glb",
  "water": "water.glb",                       // or null
  "waterCone": {"image": "water_cone.jpg", "rect": [u0, v0, u1, v1]},   // or null
  "models": {"<key>": "models/<key>.glb"},
  "instances": "instances.json",
  "grass": {"file": "grass.bin", "count": 60000, "bladesNear": 14, "bladesFar": 3,   // or null
            "bladeWidthM": 0.007, "segments": 4, "sway": "grass_field"},
  "terrain": {"detail": {"image": "terrain_detail.jpg", "periodM": 4.0, "gain": 1.0}},   // or null
  "motion": {
    "wind": {"dir": [x, z], "speedMs": 2.4, "gustiness": 0.4},           // unit vector, GL frame
    "water": {"kind": "river", "flowPeriodS": 2.0, "waveSpeedMs": 3.0, "swellPeriodS": 10.0},  // or null
    "vegetation": {"<kind key>": {"amplitudeRad": 0.05, "frequencyHz": 0.5, "heightM": 9.0}}
  },
  "light": {"sunDir": [x, y, z], "sunColor": [r, g, b], "sunIntensity": 2.3,
            "ambient": [r, g, b], "exposure": 1.0,
            "shadowTone": [r, g, b], "haze": {"color": [r, g, b], "scaleM": 4000.0, "evidence": "fit"},
            "shadowRadiusM": 60.0, "skyZenith": [r, g, b], "skyHorizon": [r, g, b]},
  "bytes": 12345678
}
```

`light` (an addition to the first draft of this format): `sunDir` is the unit vector **toward**
the sun in the GL frame; `sunColor` is 0..1, the scene's hex colour, which render-scene hands to
pyrender as **linear** light as it stands (do not decode it from sRGB); `sunIntensity` is
render-scene's directional light intensity (pyrender units, the scene's sun intensity times the
fitted sun scale); `ambient` is the linear-RGB ambient render-scene uses (sky mean x fitted ambient
scale x tint). A viewer matching render-scene, with radiance = sunColor x sunIntensity:
- diffuse = albedo x (radiance x max(n.l, 0) / pi + ambient x ao), then sRGB encode (pyrender's PBR,
  roughness 0.9, metallic 0); ao is the material's `occlusionTexture` (R, sampled as stored), 1
  without one: it darkens the ambient only, as render-scene and URP do.
- **foliage** (material extras `foliage: true`): radiance x 0.96 x clamp(n.l x 0.5 + 0.5, 0, 1)
  (half-Lambert, not divided by pi, no specular), n turned to face the viewer, + albedo x ambient x
  ao; and the base colour texture filtered and mipmapped as stored (sRGB-encoded) and decoded
  after filtering, as pyrender samples it. Its cut texels carry the matte's own colour (not bled
  outward), which the far mips average in.

**Scene light** (`lighting.glsl`, shared by render-scene, the viewer and Unity's generated
LightingCommon.hlsl; server/util/scene_light.py makes the numbers). On top of the light above, a
lit surface's colour is multiplied by `mix(1, if_light_mod(shadowTone, sun, sky, shadow, photo),
shade)` and then, where `hazed`, the air is laid over it by `if_haze(colour, distance, haze)`:
- `shadowTone` (linear RGB): the colour a surface keeps in full shade, the sky's share of its light
  per channel (a clear-sky model at the sun's elevation, the sun's and the ambient's colours).
- `sun`, `sky`: the terrain layers' `_LIGHT` x and y (below), 1 elsewhere: the sun and the sky seen
  past the terrain and the static objects, baked. `photo` (`_LIGHT` z): 1 where the colour is the
  photograph's own (the photographed cone), which keeps its real shade.
- `shadow`: the renderer's own sun shadow map (1 lit, 0 shaded), an orthographic map fitted round
  the capture point, `shadowRadiusM` to a side, about 400 m deep along the sun; its casters are the
  objects only (instances with `castShadow`, not `_card` LODs, and the movers), never the terrain,
  whose shade is baked. PCF; outside the map, 1. The ground's normal direct-light darkening in
  shadow is not used (the fitted light is mostly ambient): the shade is this factor alone.
- `haze`: `color` the air's colour (linear RGB, the photographed sky just over the horizon),
  `scaleM` the distance over which a surface's own colour falls to 1/e (fitted to the photograph's
  darkest surfaces by distance, leaning on the plan's haze where the photograph does not reach).
  Drawn on what the renderer makes (the objects, the tiled ground), not on the photographed or
  outpainted layers, which carry their own air.
- `skyZenith`, `skyHorizon` (linear RGB): the skybox's mean colour 50-80 deg up and 0.5-6 deg up,
  the gradient water.glsl's Fresnel reflection reads.
- `lightMap` (`{"image": "light_map.png", "rect": [x0, z0, 1/width, 1/depth]}`): the same baked sun
  (R) and sky (G) seen at the ground on a top-down grid (GL frame; uv = (x - x0, z - z0) x rect.zw,
  row 0 at z0), which the small plants and the grass (they carry no _LIGHT) read where they stand;
  outside it, 1.
Per piece, `shade` (0..1) and `hazed` (bool) are in env.glb's and water.glb's node extras and in
instances.json's entries; absent, the piece takes neither (except the terrain: shade 1, hazed).

## sky.jpg

The skybox panorama, equirectangular, 2:1, at most 4096 wide. A view direction `d` in the GL
frame maps to a pixel as render-scene's `render_sky` does in the server frame:

```
lon = -atan2(d.x, d.z) - radians(sky.yawDeg + sky.driftDegS * t)   // server-frame longitude
lat = atan2(d.y, hypot(d.x, d.z))
u   = fract((lon + pi) / (2 pi))        // 0 at the image's left edge
v   = 0.5 - lat / pi                    // 0 at the image's top row
```

The sky is drawn behind everything (infinitely far).

`sky.cone` (optional): the photographed part of the sky at the photograph's own resolution (the
4096 px sphere carries it at about half that), a JPEG patch covering the sky image's uv rect
`[u0, v0, u1, v1]` (v from the top row, as above): the photographed cone and 3° round it, the
photograph inlaid where both it and the sky mask say sky, super-resolved x2 (Swin2SR). Inside the
rect, sample the patch at `((u - u0) / (u1 - u0), (v - v0) / (v1 - v0))` and blend it over the sky
by `e = min(min(qu, 1 - qu) x (u1 - u0) x 360, min(qv, 1 - qv) x (v1 - v0) x 180)` clamped to 0..1
(1 a degree inside its edge). The patch is cut from the same image the sky is resized from, so the
two agree wherever both are drawn. Clamp-to-edge, no mipmaps, as the sky.

## env.glb

One glTF 2.0 binary with one node per environment piece. `node.extras`:

| key | meaning |
|---|---|
| `role` | `terrain`, `terrainOverlay`, `backdrop`, `treeline`, `formation`, `waterApron`, `wall` |
| `unlit` | true: draw the base colour texture as is (photographed light), no lighting |
| `overlayOrder` | terrainOverlay only: 1, 2, ... draw after the terrain in this order |
| `conePatch` | terrainOverlay only: true on the panorama layer's photographed-cone patch (below) |
| `detail` | terrain and terrainOverlay: 1 or 2, draw the terrain detail (below); absent, none |
| `shade` | 0..1: how much of the scene light's shade it takes (manifest `light`, above) |
| `hazed` | true: the air (`light.haze`) is drawn over it |

The terrain, its overlays, walls and formations carry `_LIGHT` (VEC3 float): per vertex the sun
seen (0..1), the sky seen (0..1, ambient occlusion: the terrain's horizon and the objects'
footprints) and how much of its colour is the photograph (0..1), for the scene light above.

`wall`: the terrain's steep faces (quay walls, cliffs), which the terrain mesh leaves out and render-scene
draws as their own mesh, textured from the side with a tiling stone or rock texture (REPEAT wrap).
The terrain overlays still cover those faces' vertices; their weights there are what render-scene draws.

Materials carry `KHR_materials_unlit` when unlit. **Terrain overlays** (the near-ground plate
layers and the panorama layer) share the terrain's POSITION / NORMAL accessors, carry their own
TEXCOORD_0 and a COLOR_0 whose **alpha is the overlay's blend weight**; their material is
`alphaMode: BLEND`, lit like the terrain unless `unlit` (the panorama layer is the photograph lit again, as render-scene
draws it and Exposure Fit calibrates). Draw them after the terrain, transparent, with vertex colours, depth test on,
depth write off and a polygon offset (factor -1, units -4 x overlayOrder) so they win over the
terrain they duplicate. Plate overlays sample their texture with REPEAT wrapping (their UVs run
past 1).

The panorama layer is a 4096 px equirect; its photographed cone is at the photograph's own resolution
in the pipeline (7500-7800 px round the sphere), so the bundle carries the cone and 3° round it as
one more overlay (`conePatch: true`, the last overlayOrder, CLAMP_TO_EDGE sampler) cut from that
texture and super-resolved x2 (Swin2SR; render-scene.pano_cone_patch, which render-scene draws too). The two alphas are split so that, drawn in order, they weigh the layer's own weight w
together: the patch carries w x m and the panorama overlay w (1 - m) / (1 - w m), m being 1 a degree
inside the patch and 0 at its edge. Nothing changes for a renderer that draws overlays as above.

Texture sizes: models at most 2048, the panorama overlay and the sky 4096, horizon strips (the
backdrop, the treeline: a few hundred rows) up to 8192 wide, cone patches at the photograph's
resolution. Colour textures are JPEG at quality 90 with full-resolution chroma (4:4:4). Sample
everything with mipmaps (but cutout cards and the sky) and the device's maximum anisotropy.

**Terrain detail** (`manifest.terrain.detail`, `docs/viewer/terrain.glsl`, the code render-scene
and Unity's generated TerrainCommon.hlsl run): the terrain's base texture is baked top-down at
~20 cm a texel from tiles that repeat every few metres, keeping only the tiles' low frequencies (a
tile sampled that sparsely aliases into a checker). Their high frequencies come back per fragment
from `terrain_detail.jpg` -- one channel per tiled layer (up to three), that layer's linear
luminance over its own low-pass, / 2 (0.5 = no change); **data, not colour**: sample it linear (no
sRGB decode), REPEAT, mipmapped, with explicit gradients -- through `terrain_detail(albedo,
weights, worldPos, normal, amount, periodM, gain)`, which lays it with hex tiling (each hexagonal
patch at its own offset and quarter turn, contrast kept) and triplanar projection, `periodM` metres
a repeat. `weights` is the vertex attribute **`_DETAILW`** (VEC4 of normalized unsigned bytes, xyz
the layers' blend weights, w unused; shared by the terrain and the overlays that carry it), `albedo` the linear base colour after the
texture, before lighting. `detail: 1` (the terrain): amount 1. `detail: 2` (the panorama layer and
its cone patch): amount `terrain_detail_amount(uv, textureSize(map))`, 1 where the overlay's own
texels are magnified on screen and 0 where they are a pixel or less, so the photograph keeps its
own detail where it has it. The host defines `vec3 terrain_detail_tex(vec2 uv, vec2 dx, vec2 dy)`
returning the texture's rgb.

The terrain's material is opaque. Unlit pieces (backdrop shells, the water apron) carry no
NORMAL. A material with `extras.foliage: true` is a leaf or petal card: render-scene lights it
from both sides with a wrapped diffuse (`max(n.l * 0.5 + 0.5, 0)`, the normal flipped toward the
viewer on back faces); a viewer may do the same or light it two-sided.

Cutout materials (`alphaMode: MASK`) carry `alphaCutoff: 0.02`, the threshold render-scene's shader
discards at; honour the value given (three.js `alphaTest`), not glTF's usual 0.5: a backdrop shell's soft
lower edge lies between the two and covers the far ground behind it. Their textures (PNG) have the colour
carried out under the discarded texels, so filtering and mipmaps do not draw a dark rim.

## water.glb

The water sheet (one node, `extras: {"role": "water", "kind": "river" | "sea"}`), unlit, its
texture the photographed water. Attributes beyond POSITION / NORMAL / TEXCOORD_0:

- `_CURRENT` (VEC2 float): the current in m/s (x, z of the bundle's frame); at sea the swell's
  heading at a slow drift (0.15 m/s): the way its fronts travel, in from open water.
- `_SHORE` (SCALAR float): metres from the vertex to the nearest dry ground.
- `_SWELL` (VEC2 float): at sea, the time (s) a front takes to reach the vertex from open water
  (fronts run at the shallow-water speed over a depth growing with the distance to the coast,
  so they slow and turn toward the shore and wrap round headlands), and the surf zone, 0..1
  (1 within about 0.8 wavelengths of the coast, 0 offshore: the swell breaks only there).
  Zero for a river or lake.

A viewer animating it runs `docs/viewer/water.glsl`, the same code render-scene's shader runs:
it defines `water_colour(uv, worldPos, cameraPos, current, shore, swell, isSea, t, wind, surf, boatA,
boatB, sunDir, sunColour)` given a host function `vec3 water_tex(vec2 uv, float mipBias)` that
samples the water's texture in linear RGB. `wind` = (dir.x, dir.z, speedMs, 25); `surf` =
(`motion.water.waveSpeedMs`, `swellPeriodS`); `boatA` / `boatB` are mat4s whose column i is
the i-th boat underway (up to four): (x, z, heading x, heading z) and (`lengthM`, `beamM`,
`speedMs`, 1), zero for none. The photograph stays put; the shader lays a moving surface over
it (current-borne ripples, wind waves, the swell and surf at sea, the boats' wakes and bow
waves). The texture has the photographed wakes of the boats underway already painted out.

`_CURRENT` and `_SHORE` are absent when the scene has no flow field (bundles before round 4 carried
`_FLOW`, the flow in uv per second, instead of `_CURRENT`; a viewer treats a missing `_CURRENT`
as still water; a missing `_SWELL` as zeros).

`waterCone` (optional): the water texture's photographed cone at the photograph's resolution (render-scene
inlays the photograph into the water texture where it shows water and nothing was removed; the bundle's
water.glb carries the 4096 px sphere), a JPEG patch over the water texture's uv rect `[u0, v0, u1, v1]`
(glTF uv, v from the top). The host's `water_tex(uv, bias)` reads it for the fine detail only (bias
under 0.5), blended in by the same edge weight as `sky.cone`, and the map for everything else:
water.glsl's broad shapes (bias 3 and over) stay the 4096 map's, so the two agree on them.

## models/<key>.glb

Each placed model once, in its own local frame (already mirrored), one mesh. Cards and plants
cut out by alpha use `alphaMode: MASK` (cutoff 0.02, see env.glb), double-sided; their normals are bent
(already in the file). Materials may carry `KHR_materials_unlit`. `baseColorFactor` carries the
exposure fit's per-model colour gain (a gain measured on a plant's leaves is on its leaf materials only). A model
the Object Modelling or the Scene Continuity stage made has several primitives,
one a material, some with normal and metallic-roughness maps and an alpha cutoff of their own, and how much of the sky
each vertex sees past the rest of the model as COLOR_0 (linear, multiplied into the colour); its one
node carries no transform, as everywhere here.

## instances.json

```json
{
  "static": {
    "<key>": {"matrices": [[16 floats, column-major, GL frame], ...],
              "sway": "<kind key>" | null, "castShadow": true, "billboard": false,
              "shade": 0.0, "hazed": true, "lightMapped": false}      // the scene light (manifest light): `shade` is how much of the shade the piece takes. `lightMapped` true (small plants): it reads the ground's baked light where it stands (`light.lightMap`); false with shade > 0 (large lit models: trees, decks, walls, lamps): it takes the viewer's sun shadow map alone, at its own height. Absent, lightMapped is shade > 0.   // billboard: a camera-facing quad (render-scene turns it to the capture camera; the matrices already face it)
  },
  "movers": [
    {"key": "<key>",
     "base": {"position": [x, y, z], "rotationDeg": [x, y, z], "scale": [x, y, z]},
     "motion": {...}}
  ]
}
```

`sway` names the entry of `manifest.motion.vegetation` this model bends by; a viewer reproducing
render-scene bends each vertex in world space (h = world y above the instance's origin):

```
f = clamp(h / heightM, 0, 1.5); s = dot(origin.xz, wind.dir)
gust = 1 - g + g (0.5 + 0.5 sin(2 pi (s - wind.speedMs t) / 25))         // g = wind.gustiness
osc = sin(2 pi frequencyHz t + hashPhase(origin.xz))
bend = amplitudeRad gust (0.45 + 0.55 osc)
off = wind.dir * bend * f^2 * heightM
flutter (leaves, across the wind, per vertex): lp = hashPhase(vertex position)
  off += perp(wind.dir) * amplitudeRad 0.22 gust f^2 heightM
         * sin(2 pi 3.1 frequencyHz t + lp) (0.6 + 0.4 sin(2 pi 0.7 frequencyHz t + 1.7 lp))
p.xz += off;  p.y -= 0.5 |off|^2 / max(h, 0.1)
```

**Movers** are posed each frame from `base` and `motion`. The pose's matrix is
`T(position) * Ry(rotationDeg.y) * Rx(rotationDeg.x) * Rz(rotationDeg.z) * S(scale)` (three.js
Euler order `'YXZ'`), all in the GL frame (the server's yaw and roll are negated). `motion`:

- `{"type": "floating_moored", "bob": B}`: position and rotation stay at `base`, plus the bob.
- `{"type": "floating_underway", "speedMs", "path": [[x, z], ...] (GL frame), "yawOffsetDeg", "bob": B,
  "lengthM", "beamM"}`: the boat is at arc length `min(speedMs t, path length)` along `path`
  (the viewer sails it again after a 20 s pause; render-scene's clips are shorter); its yaw is
  `degrees(atan2(tangent.x, tangent.z)) + yawOffsetDeg` (both in the GL frame), its y `base.y`.
- The bob `B = {"heaveM", "rollDeg", "pitchDeg", "periodS", "phase"}` with `w = 2 pi / periodS`:
  `y += heaveM sin(w t + phase)`, `rotation.z += rollDeg sin(w t + phase + 1.3)`,
  `rotation.x += pitchDeg sin(0.8 w t + phase + 0.4)`.

## grass.bin

The grass field (only when `manifest.grass` is set), tuft by tuft as render-scene grows it
(`_grass_tufts`: jittered lattice kept by the field's density, thinned as 10 / r past 10 m,
capped at `RENDER_GRASS_MAX`), sorted nearest the capture point first. Little-endian:
`count` x 4 float32 (root x, y, z in the GL frame, tuft height m), then `count` x 4 uint8
(colour sRGB r, g, b; 255 if the tuft is within 10 m of the terrain's centre, 0 if not).

A tuft within 10 m has `bladesNear` blades, one further out `bladesFar`, each a strip of
`segments` quads grown as render-scene grows it, for a tuft of height h: blade angle a (random),
facing f = (cos a, 0, sin a), side (-f.z, 0, f.x); root = tuft root + f * U(0, 0.08) h;
lean = U(0.1, 0.45) h; height bh = U(0.6, 1.0) h; width w = bladeWidthM h / 0.4 * U(0.7, 1.3);
at t = k / segments the centre is root + (0, t bh, 0) + f lean t^2, half-width 0.5 w (1 - 0.85 t),
colour = tuft colour * U(0.85, 1.15) * (0.6 + 0.7 t), normal up, lit (roughness 0.9). The blades
bend by `manifest.motion.vegetation[sway]` as the plants do (instances.json), each about its own
root with h = the vertex's height above it and heightM = the blade's height. The viewer draws them
from one template per blade count, turned and scaled per tuft, the nearest tufts first up to a
triangle budget.

## physics (optional)

`manifest.physics = {"file": "physics.json", "version": 2}` when the bundle carries what a
physics engine needs; a viewer that ignores it plays the scene as before (the analytic sway
and water above). `server/physics/bundle.py` writes it from the bundle's own files, the run's
`physical_properties.json` and the fitted skeletons; `server/physics/` is the reference that
steps it (numpy), Unity's `Resources/IntoFramePhysics/*.compute` the same steps on the GPU, and
`scripts/physics-preview.py <slug>` films it from above. Everything is in the GL frame. Grids
are little-endian float32, one layer after another, each row-major `[iz][ix]`, row 0 at `z0`;
cell (iz, ix) has its centre at `(x0 + (ix + 0.5) dx, z0 + (iz + 0.5) dx)`.

```json
{
  "version": 1, "frame": "GL",
  "wind": {"n": 128, "size_m": 200.0, "origin": [x0, z0], "dx": 1.5625, "dt": 0.0333,
           "dir": [x, z], "speed_ms": 2.4, "gustiness": 0.25, "gust_scale_m": 40.0, "turn_rad": 0.25,
           "phases": [[along, cross, turn, weight] x 3], "tau_s": 4.0, "edge_tau_s": 0.4, "edge_cells": 6,
           "jacobi": 40, "z_ref_m": 10.0, "z0_m": 0.05, "profile_max": 1.6,
           "file": "physics_wind.bin", "layout": ["solid", "drag", "ground"]},
  "water": {"n": 256, "size_m": 397.1, "origin": [x0, z0], "dx": 1.55, "dt": 0.01667, "substeps": 1,
            "level_m": -11.52, "depth_cap_m": 5.0, "damp_per_s": 0.05, "sponge_tau_s": 1.5,
            "wind_drag": 0.0013, "wind_gain": 30.0, "kind": "river" | "sea" | "lake",
            "swell_amp_m": 0.0, "swell_period_s": 10.0, "swell_dir": [x, z], "swell_tau_s": 0.25, "swell_wind_ms": 2.36,
            "file": "physics_water.bin", "layout": ["bed", "currentX", "currentZ", "sponge"],
            "bodies": [{"mover": 1, "key": "<key>", "lengthM": 21.7, "beamM": 10.1, "massKg": 63130,
                        "heightM": 5.9, "dampingRatio": 0.35, "headingOffsetDeg": 0.0, "underway": true}]},     // or null
  "sway": {"slices": [{"key": "<kind or model key>", "freqHz": 0.5, "dampingRatio": 0.15,
                       "ampRad": 0.03, "windMs": 2.4, "heightM": 13.4, "source": "prior" | "video",
                       "crownBase": 0.25, "crownRadiusM": 4.6, "crownLenM": 4.6, "crownFreqHz": 0.68,       // the boughs (0 / absent: none)
                       "crownDampingRatio": 0.15, "crownAmpRad": 0.03, "crownWindMs": 5.0, "turbulence": 0.25,
                       "flutterHz": 2.9, "flutterAmpM": 0.025, "class": "tree", "levelsEvidence": {...}}],
           "kinds": {"<kind key>": 0}, "models": {"<static key>": 0}, "gain": 1.0,
           "levels": ["trunk", "crown", "flutter"]},
  "skeletons": {"<slice key>": {skeleton}},
  "bodies": {"<key>": {"body": "static" | "rooted" | "floating" | "dynamic" | "kinematic" | "none",
                       "class": "tree", "material": "green wood", "massKg": 13400.0,
                       "friction": [static, dynamic], "restitution": 0.1,
                       "collider": "mesh" | "box" | "capsule" | "convex" | "none",
                       "boundsMin": [x, y, z], "boundsMax": [x, y, z], "evidence": "default"}},
  "objects": {"<key>": {physics block}},                                                 // version 2
  "ground": {"n": 512, "size_m": 64.0, "origin": [x0, z0], "dx": 0.125,                  // optional
             "file": "physics_ground.bin", "layout": ["material"],
             "materials": [{"name": "sand", "bearingKpa": 5, "bearingPerMKpa": 1500, "maxDepthM": 0.25, "rim": 0.6,
                            "reposeDeg": 33, "recoveryS": 0, "restitution": 0.05, "friction": [0.6, 0.5], "darken": 0.12}],
             "byRegionType": {"ground": "sand", "terrain": "rock"}, "values": {"sand": {"bearing_kpa": V, ...}}}
}
```

**Ground** (`ground`, optional; `server/physics/ground.py`). What the ground round the capture
point is made of and how it gives under a load. `physics_ground.bin` is one byte per cell (not
float32), `[iz][ix]` as the other grids, an index into `materials`. A material is numbers only,
and one model serves them all: the ground yields where the contact pressure passes `p_flow(z) =
bearingKpa + bearingPerMKpa z` (kPa, z the depth in m); a body resting on it (a sphere of radius
R: patch `a^2 = 2 R z`) sinks until `F = p_flow(z) 2 pi R z`; an impact sinks it until `(1 -
restitution^2) m v^2 / 2 = 2 pi R (bearing z^2 / 2 + perM z^3 / 3)`; never past `maxDepthM`. A
share `rim` of the pushed volume heaps round the dent, the grains slump to `reposeDeg`,
`recoveryS` (0: never) is how fast a wet ground flows back, `darken` how much darker the pressed
surface looks; `restitution` and `friction` are a body's contact with it. Hard ground (rock,
paving) has `maxDepthM` 0. Physics Blocks chooses each Region Map type's material from the
segmentation's label names and the plan (`byRegionType`), granular ground within the water's
reach turns wet, and `values` keeps every number's `{"v", "src", "conf", "unit", "note"}`.
Unity: `Physics/IFGround.cs` (and `GroundDent.hlsl` for the look); the web viewer ignores it.

**Wind** (`server/physics/wind.py`). One horizontal velocity per cell at `z_ref_m` above the
ground. A step, in order: *Force* (relax toward the target: `dir x speed_ms x max(1 + gustiness
G, 0.1)` turned by `turn_rad gustiness T`, where G and T are three sine octaves of a pattern
carried downwind at `speed_ms`, `phases` their phases and weights; per-step blend `1 -
exp(-dt / tau)`, `edge_tau_s` in the outer `edge_cells` falling to `tau_s` inside), *Advect*
(semi-Lagrangian, bilinear), *Obstacle* (`u /= 1 + dt drag |u|`, then `u *= 1 - solid`),
*Project* (central-difference divergence less the target's own divergence in free cells: a gust
front is air arriving from aloft, a source in this slice, and projecting it to zero flattens every
gust; then `jacobi` Jacobi sweeps with p = 0 beyond the grid and
a solid neighbour (`solid > 0.5`) standing in as the cell itself, subtract the gradient, `u *= 1
- solid`). `solid` is buildings, rock and ground that stands 3 m and more over its surroundings
(0..1), `drag` the crowns of plants over 2 m (1/m), `ground` the ground's height (the water's
level over water). The wind h metres above the ground is the cell's velocity times `min(ln((h +
z0) / z0) / ln((z_ref + z0) / z0), profile_max)`.

**Sway.** Each slice is one damped oscillator per wind cell, `theta'' + 2 zeta w theta' + w^2
theta = w^2 ampRad (|U| / windMs)^2 U / |U|` (theta: a lean in radians along x and z, clamped
to 0.9; two substeps a wind step), the first bending mode of the slice's skeleton. An instance of
a model in `sway.models` bends by its cell's theta of that slice in place of the analytic `bend`
of "instances.json": `off = theta x gain x f^2 x heightM`, the flutter term scaled by `|U| /
speed_ms`. The grass takes `sway.kinds[manifest.grass.sway]`.

**Levels** (`server/physics/plant.py`; `PhysicsCommon.hlsl` `IF_SwayField`). A tree's trunk
leans a centimetre in 5 m/s while its boughs swing ten and its leaves never stop, so a slice with
`crownAmpRad > 0` moves as three levels:

- *trunk*: the oscillator above.
- *crown*: a second oscillator per cell at `crownFreqHz` (the trunk's times `sqrt(heightM /
  crownLenM)`: frequency goes as D / L^2 and diameter as L^(3/2), Rodriguez et al. 2008), damping
  `crownDampingRatio`, driven by `crownAmpRad (|U| / crownWindMs)^2 U / |U|` with U turned and
  scaled by frozen turbulence carried at the base wind: `U (1 + ti n1) + perp(U) 0.6 ti n2`, ti =
  `turbulence`, n1 and n2 two sines each at 0.6 and 1.7 (0.68 and 1.9) times `crownFreqHz` in
  `t - s / speed_ms` (s the distance along the wind), their phases bent across it (`plant.py
  turbulence`). In the GPU's array texture the crown of slice i is layer `slices + i`.
- *flutter*: per vertex, stateless: `flutterAmpM (|U| / 5)^1.5` (capped at |U|^1.5 = 35) at
  `flutterHz`, across the wind, 0.4 along it and 0.5 up.

A vertex h above the instance's origin and r from its vertical axis, f = h / heightM, rr = min(r
/ crownRadiusM, 1), g = smoothstep(crownBase, crownBase + 0.3 (1 - crownBase), f):
`off = trunk theta x f^2 x heightM + crown theta x g (0.3 + 0.7 rr) x crownLenM + flutter x g
(0.25 + 0.75 rr)`, the crown's theta sampled `1.5 rr` cells out along the bough and `f -
crownBase` cells downwind, so a crown does not move as one piece; y falls by `0.35 |crown off|
rr`. `crownBase` and `crownRadiusM` are read from the model's own mesh (radius about the stem's
axis per height slab); `crownAmpRad` is 3% of the bough's length at 5 m/s and `flutterAmpM` 2.5
cm, a class prior that a clip of the plant may scale between a half and double
(`levelsEvidence`). A slice without a crown (flowers, grass, saplings under 1.5 m) bends by its
trunk mode alone and flutters by `flutterAmpM` x f^2.
A slice with a crown drives both its oscillators with the wind `clamp(crownRadiusM / dx + 1, 1,
4)` cells upwind of the cell (bilinear): the air arriving at the crown, not the air the grid's
porous drag has already slowed inside it, the amplitudes being given for the open wind.

**Skeleton** (`server/physics/skeleton.py`): `{"asset", "nodes": [{"p": [x, y, z] (model frame,
m), "m": kg, "fixed": bool}], "springs": [{"a", "b", "k": N/m, "c": N s/m}], "bend": [{"a", "b",
"c": third node, "k": N m/rad, "d": N m s/rad}], "drag": {"cdA": [m2 per node]}, "skin", "fit":
{"wind_ms", "freq_hz", "amp_rad", "damping_ratio", "source", "residual"}}`. Springs hold their
rest length (XPBD, compliance 1 / k); a bend holds segment b->c at its rest direction relative to
a->b (with a and b fixed it is the clamp at the root); drag per node is `0.5 x 1.225 x cdA x
|u_rel| x u_rel`; gravity is left out (the bend stiffness is the effective one the sway shows).
`fit` is the look it was tuned to: the tip's steady lean `amp_rad` in a `wind_ms` wind at the
reference height, its frequency and damping ratio; `source` says whether a video or the scene's
existing sway set them.

**Water** (`server/physics/water.py`): shallow water by virtual pipes on a bed `bed` (GL y; dry
cells stand 1.5 m over `level_m`), depth `h = max(level_m - bed, 0)` at rest. A substep: *Flux*
(each of a cell's four outflows gains `dt g A (H - H_neighbour) / dx`, `A = dx x` the pair's mean
depth capped at `depth_cap_m`, `H = bed + h + load`; the wind adds `wind_gain wind_drag
(1.225 / 1000) |U| U dx dt` along itself; outflows are kept >= 0, decay by `exp(-damp_per_s dt)`
and are scaled so a cell gives no more than it holds), *Depth* (`h += dt (in - out) / dx^2`),
*Edge* (cells relax to the rest depth by `sponge x (1 - exp(-dt / sponge_tau_s))`; at sea to
rest + `swell_amp_m sin(2 pi t / swell_period_s - k s)` with `swell_tau_s`, s along `swell_dir`,
k from the local shallow-water speed; then the perturbation drifts with (`currentX`, `currentZ`)).
A floating body lays `load = massKg / (1000 x its footprint)` on the cells under it and is lifted
by `1000 g x` each cell's submerged depth of hull (heave, pitch and roll, each damped by
`dampingRatio` of critical), so it settles at its draft, rides the waves and leaves a wake.
`bodies[].mover` indexes `instances.json`'s movers; one that is `underway` keeps its course and
takes only its heave, pitch and roll from the water. A hull's heading (forward = (sin, cos) of it
in x, z) is its course's tangent when underway, else its yaw less `headingOffsetDeg`.
`swell_wind_ms` is the wind `swell_amp_m` belongs to: in another wind the swell is scaled by
`waves.py` `swell_gain` (0.35 of it in a calm, 5 % more for each m/s over).

**Rigid bodies** (`bodies`, by model key): the Scene Graph stage's estimate (`evidence:
"default"`: a prior per class, not a reading of the object). `static` and `rooted` are fixed
colliders (a rooted one sways); `floating` rides the water grid; `dynamic` is a free rigid body.

**Object blocks** (`objects`, by model key; version 2; `server/physics/blocks.py`). One block
per model: everything an engine with rigid bodies and joints needs, and where each number came
from. `bodies` above stays for version 1 readers; where both speak, the block is the newer.

```json
{"key": "<key>", "class": "bench", "what_it_is": "a park bench", "kind": "static" | "rigid" | "skeleton" | "floating",
 "why": "...", "size_m": [x, y, z], "frame": "model (GL: the bundle's GLB)",
 "material": V, "collider": V ("none" | "sphere" | "capsule" | "box" | "convex" | "mesh"),
 "mass_kg": V, "centre_of_mass": V ([x, y, z] in the model's frame, metres),
 "friction": {"static": V, "dynamic": V}, "restitution": V,
 "drag": {"linear": V, "angular": V},                       // per second: the engine's own damping terms (linear is 0, see wind)
 "wind": {"area_m2": V, "cd": V, "terminal_ms": V, "slides_at_ms": V, "tips_at_ms": V},
 "buoyancy": {"displaced_m3": V, "draft_m": V, "waterline_area_m2": V, "heave_hz": V, "damping_ratio": V},   // floating
 "skeleton": {"archetype": "cantilever" | "hanging" | "sheet" | "rope" | "moored", "gravity": bool,
              "bones": [{"name", "parent": name | null, "head": [x, y, z], "tail": [x, y, z], "mass_kg"}],
              "joints": [{"bone", "type": "spring" | "free" | "tether", "k": N m/rad, "d": N m s/rad, "limit_deg",
                          "rest_length_m", "slack_m"}],        // tether: k in N/m, d in N s/m
              "pins": [{"bone", "at": "head" | "tail", "to": "world"}],
              "freq_hz": V, "damping_ratio": V, "max_deflection_deg": V, "drag": {"cdA_m2": [per bone]},
              "sim": {mass-spring form, as "Skeleton" above plus "gravity" and "air_damping_per_s"}},
 "failure": {"wind_ms": V, "spread": V, "snap_share": V, "snap_at": V, "piece_mass_kg": V,
             "lean_deg": V, "species": V (text), "manner": V (text)},                       // rooted plants only
 "questions": [{"probe", "ask", "why"}], "probes": ["<probe id>"]}
```

`V` is `{"v": value, "src": source, "conf": 0..1, "unit", "note"}`. `src` is `geometry` (measured
from the mesh), `prior` (the class table: not a reading of this object), `llm` (an agent's number
for this object, having seen the photograph), `scaling` (a physical law applied to other values
here: mass = density x volume, a frequency from size), `physics` (a law with nothing to choose: a
pendulum's period, Archimedes) or `probe:<id>` (read from a generated clip; the note starts with
the kind of reading in brackets: `[ratio]`, `[angle]`, `[count]`, `[threshold]` or `[clock]`).

**How a plant fails** (`failure`, only on plants rooted in the ground; a bundle without it plays
with the engine's defaults, which are also the priors here). Plants of one model do not all fail
together: each draws its own strength, `wind_ms * exp(spread * n)`, n from a unit normal.

- `wind_ms`: the gust, in m/s at the plant's own height (not at 10 m), that half of them do not
  survive. Never from a clip: a generated clip shows no wind speed. `llm` is the agent's estimate
  for the species and size it sees.
- `spread`: the sigma of the natural log of that speed from one plant to the next.
- `snap_share`: of those that fail, the share that snap, so the top comes away; the rest go over
  at the root and stay attached.
- `snap_at`: where it snaps, as a share of its height from the ground (0.1 to 0.75).
- `piece_mass_kg`: the snapped top's mass at scale 1 (an instance's goes with its scale: cubed for wood,
  squared for a soft stem).
- `lean_deg` (optional): the furthest it leaned in a clip before it snapped.
- `species`, `manner` (optional, text): what it was taken for and how such a plant fails.

`snap_share`, `snap_at` and `lean_deg` may carry `probe:gale_failure:<id>`: several clips of the
plant in a rising gale, each measured and reviewed on its own, then read together. `snap_share`
needs at least three accepted clips in which it failed. The variants of a model share the result.

- *kind*. `static`: a fixed collider. `rigid`: a free rigid body, asleep until touched, with the
  block's mass, centre of mass, friction (static, dynamic) and restitution. `skeleton`: held
  somewhere and bending, hanging or streaming. `floating`: lifted by the water.
- *wind*. Air resistance is one force, `0.5 x 1.225 x cd x area_m2 x |u_rel| x u_rel` on the
  velocity relative to the wind, so `drag.linear` is 0: the same term gives a falling body its
  `terminal_ms`, slides it when a gust passes `slides_at_ms` (drag = static friction x weight)
  and tips it at `tips_at_ms` (drag x half its height = weight x half its base).
- *skeleton*. `bones` and `joints` are for an engine with joints: one body per bone from `head`
  to `tail`, each jointed to its parent at its head (to the world when pinned) with an angular
  spring `k` and damper `d` about its rest pose and a swing limit; `gravity` says whether the
  bones weigh anything (false for a cantilever: its spring is the effective stiffness its sway
  frequency shows, weight included). `sim` is the same thing as masses and springs, the form
  `server/physics/skeleton.py` steps: the reference the stiffness was tuned against (a
  cantilever's joints are scaled until `sim` rings at `freq_hz`). Archetypes: *cantilever*
  (clamped at its base: plants, masts, posts), *hanging* (pinned at its top, a pendulum whose
  `freq_hz` is `sqrt(g / L) / 2 pi`), *sheet* (cloth as strips of bones away from the held edge,
  `held`: `side` a flag, `top` a curtain, `top+front` an awning), *rope* (links between pins,
  `sag_m` from its slack), *moored* (a floating body's tether: one `tether` joint from the body
  to an anchor at the bone's tail, slack inside `rest_length_m`).
- *questions* are what the agent asked a clip to show; *probes* the ids of the probe results
  that set a value here (`server/physics/probes/`; the run's `Physics Blocks/probes.json` has
  each one's prompt, clip, measurement and the agent's review).

## sounds (optional)

`manifest.sounds = {"file": "sounds.json", "version": 1}` and `sounds/*.ogg` (Ogg Vorbis, 48 kHz;
one channel, the ambience two) when the run has a Soundscape (`server/pipeline/soundscape/`).
A bundle without it is silent. Unity's `IFSound` plays all of it; the web viewer (`sound.js`) the
ambience and the emitters, once the user turns sound on (it has no physics, so no hits); and
`render-scene.py --animate --sound <bundle>` mixes them into the video, heard from the capture
camera (`server/pipeline/soundscape/mix.py`). All three use the same loudness below.

```json
{"version": 1, "frame": "GL", "full_scale_db": 80, "loop_rms_dbfs": -23, "ground": "stone", "planned_by": "agent" | "rules",
 "materials": {"<model key>": "stone" | "metal" | "wood" | "glass" | "earth" | "gravel" | "plant" | "none"},
 "sounds": [{"id", "role": "ambience" | "emitter" | "impact" | "splash" | "break", "level_db": 48, "prompt", "why",
             "files": [{"file": "sounds/<id>_0.ogg", "source": "ltx2.3" | "synthesis", "seed"}],
             "driven_by": "constant" | "wind" | "water" | "speed", "evidence": "visible" | "inferred", "name",   // ambience, emitter
             "mode": "loop" | "occasional", "every_s", "audible_m", "place": "each" | "nearest", "points": [[x, y, z]], "movers": [0],   // emitter
             "striker", "struck", "reference_j",                                                             // impact
             "upto_j", "reference_j",                                                                        // splash
             "stuff": "wood" | "stem", "event": "snap" | "fall"}]}                                            // break
```

- *Levels.* `level_db` is a sound pressure level: where the listener stands for `ambience`, at 1 m
  from the source for everything else. Loops sit at `loop_rms_dbfs` in their files and hits peak near
  full scale; `full_scale_db` is the level a player should put at full volume.
- *ambience* has no direction. `evidence: "inferred"` marks what nothing in the photograph shows.
- *emitter*. It sits on `movers` (indices in instances.json; the sound goes with them) and at
  `points`. `each`: one source a point. `nearest`: the points are samples of one wide thing (a
  river, a line of trees), heard from its nearest part. Falls off as 1 / distance, gone at
  `audible_m` (for a `wind` sound, three times the photographed day's: a gale carries further).
  `occasional` plays one of its files every `every_s` on average. An emitter on the water's edge
  (the plan's source `shore`: surf, waves breaking on rock, small waves on a bank) is `each` at up
  to ten places along it, where water.glb's `_SHORE` is under 1.5 m, spread out within reach.
  Every boat has a sound of its hull in the water; one that sails a course its engine (`speed`).
- *driven_by*. `level_db` is for the scene as photographed. `wind`: follows the wind where the
  sound is, against the scene's own (a doubling is about +12 dB). `water`: the waves. `speed`:
  silent while its mover is still.
- *impact*. The pair of classes that met, in either order; a key not in `materials` is `none`, the
  terrain is `ground`. `level_db` is for a blow of `reference_j` joules; ten times the energy is +10 dB.
- *splash*. The first entry whose `upto_j` is over the energy of the entry, else the last.
- *source* says which were made by a model and which are synthesised from physics (`synth.py`).
  No one has to have listened: files are cut and refused by measurement (`cut.py`).

## What the viewer reads, and asks for

The viewer (`docs/viewer/viewer.js`) follows this format as written. Additions it would use:

- `camera.groundY`: the terrain's height under the capture point. The viewer keeps the eye at the
  capture camera's height above the ground while walking and in VR (`local-floor`: the rig puts
  the headset's eye there); today it ray-casts the terrain for it, which fails where the capture
  point stands over water or a bridge with nothing under it. `eyeHeightM` in Paris's manifest is
  0.0017, not an eye height: the viewer does not rely on it.
- `static.<key>.billboard: true` is not drawn facing the camera yet; say if any bundle uses it.
- `camera.far`: the farthest geometry's distance (the viewer uses 6000 m otherwise).
- A walkable mask or radius per scene if 3 m is wrong for one (a bridge's railing, a cliff edge).

Test hooks (for headless screenshots; harmless otherwise): `?shot=1` holds the page's load event
on `/__hold` until the first frame of the loaded scene is drawn and copies the canvas into an
image; `&t=<seconds>` sets the animation time; `&walk=KeyW,KeyA` walks 3 s with those keys;
`&ui=0` hides the interface. `scratch/r3/viewer/serve.py` is the test server that answers
`/__hold` and `/__release`.
