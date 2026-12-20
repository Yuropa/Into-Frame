// Scene light, shared by scripts/render-scene.py, docs/viewer/viewer.js and (translated by
// scripts/sync-unity-shaders.py into LightingCommon.hlsl) Unity. Plain functions, no uniforms:
// each host passes the scene's values (the bundle's manifest.light) as arguments.
//
// The fitted light (sun + ambient, Exposure Fit) reproduces the photograph's sunlit look; what
// it lacks is shade. The shade comes from three per-fragment values in [0, 1]:
//   sun_vis     the sun seen past the terrain and the static objects (baked per terrain vertex
//               from a depth map rendered from the sun: server/util/scene_light.py; 1 where not
//               baked),
//   sky_vis     the sky seen past them (ambient occlusion: the terrain's horizon and every
//               object's footprint, from a height map rendered from above; 1 where not baked),
//   shadow_lit  the host's own shadow map around the viewer (1 in sunlight, 0 in shadow; the
//               moving boats and the plants' near shadows; 1 without one),
// and `tone`, the colour a surface keeps in full shade: the share of its light that comes from
// the sky rather than the sun, per channel (scene_light.shadow_tone; a low red sun leaves
// shade blue-grey). A surface whose colour is the photograph itself (photo = 1: the
// photographed cone) already carries the real light and shade and is left alone.
vec3 if_light_mod(vec3 tone, float sun_vis, float sky_vis, float shadow_lit, float photo) {
    vec3 m = tone * clamp(sky_vis, 0.0, 1.0) + (vec3(1.0) - tone) * clamp(sun_vis * shadow_lit, 0.0, 1.0);
    return mix(m, vec3(1.0), clamp(photo, 0.0, 1.0));
}

// Aerial perspective: the air between the eye and a surface dist metres away, fitted to the
// photograph (scene_light.fit_haze). haze.rgb is the air's colour (linear RGB), haze.w the
// distance (m) over which a surface's own colour falls to 1/e. Drawn on what the renderer makes
// (the 3D objects, the tiled ground); the photographed and outpainted layers carry their own air.
vec3 if_haze(vec3 col, float dist, vec4 haze) {
    float t = exp(-max(dist, 0.0) / max(haze.w, 1.0));
    return mix(haze.rgb, col, t);
}

// The photograph's colours on what the renderer makes: a 3x3 matrix in linear RGB, fitted at
// the end of the build (Scene Continuity, grade.fit_grade) from the photo view's lit, built
// pixels against the photograph's, and passed as its three rows (the bundle's light.grade;
// identity when absent). amount: 1 on a surface the renderer lights or hazes, 1 - photo on the
// panorama layer, 0 on the photographic layers (backdrops, cards, the sky) that are the
// photograph already.
vec3 if_grade(vec3 col, vec3 row_r, vec3 row_g, vec3 row_b, float amount) {
    vec3 g = max(vec3(dot(row_r, col), dot(row_g, col), dot(row_b, col)), vec3(0.0));
    return mix(col, g, clamp(amount, 0.0, 1.0));
}
