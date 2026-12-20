// What every bundle shader shares: the globals BundleSceneLoader sets each frame and the
// formulas of docs/viewer/FORMAT.md (sky lookup, lighting, wind sway), written once here and
// kept to the letter of that file -- the same formulas scripts/render-scene.py and the web
// viewer (docs/viewer/viewer.js) run.
//
// Frames: Unity's world is the pipeline's server frame (left-handed, +X right, +Y up, +Z
// forward). A bundle is in the GL frame, the server frame with X negated. The loader mirrors
// geometry into Unity's frame; the animation formulas run in the GL frame (IF_ToGL) so their
// hashes, wakes and wind land on exactly the same places as in the viewer.
#ifndef INTOFRAME_BUNDLE_COMMON
#define INTOFRAME_BUNDLE_COMMON

#define IF_PI 3.14159265
#define IF_TAU 6.2831853

float    _IF_Time;          // the animation clock, s
float4   _IF_Wind;          // GL: wind dir.x, dir.z (unit), speed m/s, gust wavelength m (25)
float4   _IF_RootOffset;    // the bundle root's position in Unity's world (it is only translated)
float4   _IF_SunDir;        // toward the sun, Unity world frame (unit)
float4   _IF_SunRadiance;   // linear sun colour x intensity (FORMAT light.sunColor, sunIntensity)
float4   _IF_Ambient;       // linear ambient (FORMAT light.ambient)
float    _IF_Exposure;      // FORMAT light.exposure: a plain multiply, no curve
float4   _IF_SunDirGL;      // toward the sun, GL frame (for water.glsl)
float4   _IF_SunColourRaw;  // light.sunColor as given (water.glsl's sun_c, as the viewer passes it)
float4   _IF_Surf;          // motion.water: waveSpeedMs, swellPeriodS
float4x4 _IF_BoatA;         // row i = boat i underway: x, z, heading x, heading z (GL)
float4x4 _IF_BoatB;         // row i = length, beam, speed, on
float4   _IF_Tone;          // FORMAT light.shadowTone: the shade's colour factor (lighting.glsl), w unused
float4   _IF_Haze;          // FORMAT light.haze: the air's colour (linear rgb), w its 1/e distance (m)
float4   _IF_GradeR;        // FORMAT light.grade row 0 (lighting.glsl if_grade; identity when absent), w unused
float4   _IF_GradeG;        // row 1
float4   _IF_GradeB;        // row 2
float4   _IF_SkyZen;        // FORMAT light.skyZenith: the sky overhead (linear; water.glsl's reflection)
float4   _IF_SkyHor;        // FORMAT light.skyHorizon: the sky at the horizon
float4   _IF_LmRect;        // FORMAT light.lightMap.rect: x0, z0, 1/width, 1/depth (GL frame)

float3 IF_ToGL(float3 worldPos)
{
    float3 p = worldPos - _IF_RootOffset.xyz;
    return float3(-p.x, p.y, p.z);
}

float3 IF_FromGL(float3 g)
{
    return float3(-g.x, g.y, g.z) + _IF_RootOffset.xyz;
}

// FORMAT "sky.jpg": a view direction in the server (= Unity) frame to the equirect's uv
// (Unity's v runs up: 0.5 + lat / pi).
float2 IF_SkyUV(float3 dirWS, float yawRad, float driftRadS, float t)
{
    float3 d = normalize(dirWS);
    float lon = atan2(d.x, d.z) - yawRad - driftRadS * t;
    float lat = asin(clamp(d.y, -1.0, 1.0));
    return float2(frac((lon + IF_PI) / IF_TAU), 0.5 + lat / IF_PI);
}

// FORMAT "sky.cone": the photographed sky at the photograph's resolution, a patch over the sky
// image's uv rect (u0, v0, u1, v1; v from the image's top row). Returns the patch's uv
// (Unity's v runs up) and its weight: 1 a degree inside its edge, 0 at it and outside.
// The same arithmetic as docs/viewer/viewer.js buildSky.
float3 IF_SkyCone(float2 uv, float4 rect)
{
    float2 q = float2((uv.x - rect.x) / (rect.z - rect.x), (1.0 - uv.y - rect.y) / (rect.w - rect.y));
    float e = min(min(q.x, 1.0 - q.x) * (rect.z - rect.x) * 360.0, min(q.y, 1.0 - q.y) * (rect.w - rect.y) * 180.0);
    return float3(q.x, 1.0 - q.y, saturate(e));
}

// FORMAT "light": albedo x (sun x max(n.l, 0) / pi + ambient), as render-scene (pyrender PBR at
// roughness 0.9, metallic 0, its small specular left out) and the viewer light it. A foliage
// card is lit from either side with a wrapped diffuse, its normal turned toward the viewer.
float3 IF_Light(float3 albedo, float3 nWS, bool foliage, float ao)
{
    // ao (the material's occlusion map, 1 without one) darkens the ambient only, as
    // render-scene and URP do. Foliage is render-scene's vegetation shader: the sun's diffuse
    // wrapped (half-Lambert) and not divided by pi, c_diff = albedo x 0.96, no specular.
    float ndl = dot(normalize(nWS), _IF_SunDir.xyz);
    float3 sun = foliage ? _IF_SunRadiance.rgb * 0.96 * saturate(ndl * 0.5 + 0.5)
                         : _IF_SunRadiance.rgb * max(ndl, 0.0) / IF_PI;
    return albedo * (sun + _IF_Ambient.rgb * ao);
}

// pyrender's srgb_to_linear, applied after filtering to a texture sampled as stored.
float3 IF_SrgbToLinear(float3 c)
{
    return lerp(c / 12.92, pow((c + 0.055) / 1.055, float3(2.4, 2.4, 2.4)), step(float3(0.04045, 0.04045, 0.04045), c));
}

// FORMAT "instances.json" sway: a vertex at worldPos of an instance whose origin is at
// originWS bends downwind; localPos is the vertex in the model's own (Unity) frame.
// sway = (amplitudeRad, frequencyHz, heightM, gustiness).
float3 IF_Sway(float3 worldPos, float3 originWS, float3 localPos, float4 sway)
{
    float3 w = IF_ToGL(worldPos);
    float3 b = IF_ToGL(originWS);
    float3 lp3 = float3(-localPos.x, localPos.y, localPos.z);       // the model's GL frame
    float t = _IF_Time;
    float h = max(w.y - b.y, 0.0);
    float tall = max(sway.z, 0.05);
    float f = clamp(h / tall, 0.0, 1.5);
    float s = dot(b.xz, _IF_Wind.xy);
    float gust = 1.0 - sway.w + sway.w * (0.5 + 0.5 * sin(IF_TAU * (s - _IF_Wind.z * t) / max(_IF_Wind.w, 1.0)));
    float ph = frac(sin(dot(b.xz, float2(12.9898, 78.233))) * 43758.5453) * IF_TAU;
    float osc = sin(IF_TAU * sway.y * t + ph);
    float bend = sway.x * gust * (0.45 + 0.55 * osc);
    float2 off = _IF_Wind.xy * bend * f * f * tall;
    // Leaves flutter across the wind on their own phases.
    float lp = frac(sin(dot(lp3.xz + lp3.yy, float2(41.3, 289.1))) * 9871.0) * IF_TAU;
    float fl = sin(IF_TAU * sway.y * 3.1 * t + lp) * (0.6 + 0.4 * sin(IF_TAU * sway.y * 0.7 * t + lp * 1.7));
    off += float2(-_IF_Wind.y, _IF_Wind.x) * sway.x * 0.22 * fl * gust * f * f * tall;
    w.xz += off;
    w.y -= 0.5 * dot(off, off) / max(h, 0.1);
    return IF_FromGL(w);
}

#endif // INTOFRAME_BUNDLE_COMMON
