// Terrain detail, shared by scripts/render-scene.py, docs/viewer/viewer.js and (translated by
// scripts/sync-unity-shaders.py) the Unity client's Bundle shaders.
// The host defines   vec3 terrain_detail_tex(vec2 uv, vec2 dx, vec2 dy)   (the bundle's
// terrain detail texture, REPEAT, sampled with these gradients, no sRGB decode) and calls
// terrain_detail(). Everything is in the renderer's world frame (metres; y up).
// Host interface: the entry point terrain_detail(...) below; its per-vertex input weights
// (vec3, the bundle's _DETAILW); terrain_detail_amount(...) for an overlay drawn from a texture
// of its own (the panorama layer), and the bundle's terrain.detail block (FORMAT.md) for
// period and gain.
//
// The terrain's base texture is baked top-down at about 20 cm a texel from tiled material
// layers that repeat every few metres; baked at that size the tiles alias (Paris's checker of
// light and dark squares, Rainier's pale curved streaks), so the bake takes each tile's low
// frequencies only (render-scene.bake_terrain_texture), and the high frequencies come back here,
// per fragment: each layer's luminance high-pass (one channel of the detail texture each, 0.5 =
// no change), laid with hex tiling -- every hexagonal patch of the plane takes the texture at
// its own offset and quarter turn and the three patches round a point blend so the contrast
// stays constant -- so nothing repeats, and projected on the three axis planes by the surface
// normal (triplanar), so a steep slope is not stretched. The mip chain fades it with distance.

vec2 td_hash(vec2 p) {
    vec3 q = fract(vec3(p.x, p.y, p.x) * vec3(0.1031, 0.1030, 0.0973));
    q += dot(q, vec3(q.y, q.z, q.x) + 33.33);
    return fract(vec2(q.x + q.y, q.x + q.z) * vec2(q.z, q.y));
}

// One hex patch's texture coordinates: an offset and a quarter turn (a paving's joints stay
// on the grid) picked by the patch's vertex on the triangle grid.
vec2 td_turn(vec2 v, float q) {
    if (q < 1.0) return v;
    if (q < 2.0) return vec2(-v.y, v.x);
    if (q < 3.0) return -v;
    return vec2(v.y, -v.x);
}

vec3 td_patch(vec2 uv, vec2 dx, vec2 dy, vec2 vert) {
    vec2 h = td_hash(vert);
    float q = floor(h.x * 4.0);
    return terrain_detail_tex(td_turn(uv, q) + h, td_turn(dx, q), td_turn(dy, q)) - 0.5;
}

// The detail at uv (tile periods) with hex tiling: (texel - 0.5), contrast kept.
vec3 td_hex(vec2 uv, vec2 dx, vec2 dy) {
    vec2 st = uv * 3.4641016;
    vec2 sk = vec2(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
    vec2 base = floor(sk);
    vec2 f = fract(sk);
    float z = 1.0 - f.x - f.y;
    float s = step(0.0, -z);
    float s2 = 2.0 * s - 1.0;
    float w1 = -z * s2;
    float w2 = s - f.y * s2;
    float w3 = s - f.x * s2;
    // Sharpened, so most of a patch shows one copy; renormalised.
    w1 = w1 * w1 * w1; w2 = w2 * w2 * w2; w3 = w3 * w3 * w3;
    float ws = w1 + w2 + w3;
    w1 /= ws; w2 /= ws; w3 /= ws;
    vec3 acc = w1 * td_patch(uv, dx, dy, base + vec2(s, s))
             + w2 * td_patch(uv, dx, dy, base + vec2(s, 1.0 - s))
             + w3 * td_patch(uv, dx, dy, base + vec2(1.0 - s, s));
    return acc / sqrt(w1 * w1 + w2 * w2 + w3 * w3);
}

// How much a texture of tex_size texels lacks at uv here: 1 where a texel covers several
// pixels (magnified: the detail fills in), 0 where it is a pixel or less.
float terrain_detail_amount(vec2 uv, vec2 tex_size) {
    vec2 a = dFdx(uv) * tex_size;
    vec2 b = dFdy(uv) * tex_size;
    float px = sqrt(max(dot(a, a), dot(b, b)));
    return 1.0 - smoothstep(0.35, 1.0, px);
}

// albedo (linear) with the layers' detail: weights per detail channel (the layers' blend
// weights at this point), wpos the world position (m), nrm the surface normal, amount 0..1,
// period the detail texture's repeat (m), gain the contrast (1 = the tiles' own).
vec3 terrain_detail(vec3 albedo, vec3 weights, vec3 wpos, vec3 nrm, float amount, float period, float gain) {
    vec3 p = wpos / period;
    vec3 px = dFdx(p);
    vec3 py = dFdy(p);
    vec3 an = abs(normalize(nrm));
    vec3 b = an * an;
    b = b * b;
    b /= (b.x + b.y + b.z);
    vec3 acc = vec3(0.0);
    float wsq = 0.0;
    if (b.y > 0.02) { acc += b.y * td_hex(vec2(p.x, p.z), vec2(px.x, px.z), vec2(py.x, py.z)); wsq += b.y * b.y; }
    if (b.x > 0.02) { acc += b.x * td_hex(vec2(p.z, p.y), vec2(px.z, px.y), vec2(py.z, py.y)); wsq += b.x * b.x; }
    if (b.z > 0.02) { acc += b.z * td_hex(vec2(p.x, p.y), vec2(px.x, px.y), vec2(py.x, py.y)); wsq += b.z * b.z; }
    vec3 d = acc / sqrt(max(wsq, 1e-6));
    float m = 2.0 * dot(weights, d);
    return albedo * max(1.0 + gain * amount * m, 0.0);
}
