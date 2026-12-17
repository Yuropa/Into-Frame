// The physics fields a bundle shader may read (docs/viewer/FORMAT.md "physics"): the wind grid,
// the plants' sway response and the water's surface, set as globals by WindGrid.cs and
// WaterGrid.cs. Each is off (its rect's w = 0) until its grid runs, and every use below falls
// back to the analytic formulas of BundleCommon.hlsl / WaterCommon.hlsl then.
// Include after BundleCommon.hlsl.
#ifndef INTOFRAME_PHYSICS_COMMON
#define INTOFRAME_PHYSICS_COMMON

TEXTURE2D(_IF_WindTex);        SAMPLER(sampler_IF_WindTex);     // xy: wind at 10 m (GL x, z), z: speed
TEXTURE2D_ARRAY(_IF_SwayTex);  SAMPLER(sampler_IF_SwayTex);     // xy lean (rad, GL x, z). Layer s: the trunk mode of
                                                                // slice s; layer slices + s: its crown (the boughs)
TEXTURE2D(_IF_WaterTex);       SAMPLER(sampler_IF_WaterTex);    // r: surface over rest (m), g: depth, ba: velocity (GL x, z; m/s)
float4 _IF_LiveWind;           // the wind as it blows now: direction (GL x, z), speed m/s, on
float  _IF_WindTravel;         // metres the live wind has blown since the scene loaded
float4 _IF_WindRect;           // x0, z0 (GL), 1 / size, on
float4 _IF_WaterRect;          // x0, z0 (GL), 1 / size, on
float4 _IF_PhysSway;           // lean gain, base wind speed (m/s), slices, crown gain
float4 _IF_SliceCrown[16];     // per slice: crown base (share of height), crown radius (m), flutter m per (m/s)^1.5, flutter Hz
float4 _IF_SliceCrownB[16];    // per slice: bough length (m), has a crown, has its own flutter, flutter gain
float  _IF_WindTexel;         // 1 / the wind grid's cells across
float4 _IF_TouchA[16];         // a touch on the plants (IFPlantTouch): GL x, y, z, radius (m)
float4 _IF_TouchB[16];         // its direction (GL x, z), seconds since, momentum (N s)
float4 _IF_SlicePlant[16];     // per slice: frequency (Hz), damping ratio, mass (kg, 0 unknown), height (m)
TEXTURE2D(_IF_RippleFine);     SAMPLER(sampler_IF_RippleFine);  // WaterRipples: x height (m), yz slope (GL x, z)
TEXTURE2D(_IF_RippleWide);     SAMPLER(sampler_IF_RippleWide);
float4 _IF_RippleFineRect;     // x0, z0 (GL), 1 / size, on
float4 _IF_RippleWideRect;
float  _IF_RippleGain;
TEXTURE2D(_IF_WavesA);         SAMPLER(sampler_IF_WavesA);      // WindWaves' tiles: x height, yz slope, w crest
TEXTURE2D(_IF_WavesB);         SAMPLER(sampler_IF_WavesB);
TEXTURE2D(_IF_FoamTex);        SAMPLER(sampler_IF_FoamTex);     // x foam 0..1, on the water grid
float4 _IF_WavesP;             // 1 / size of each tile (1/m), on, the sea has a simulated shore
float  _IF_WaterGain;          // how much of the simulated height moves the mesh

float IF_Hash2(float2 p, float2 k, float m) { return frac(sin(dot(p, k)) * m); }

// How a plant rooted at b (GL) answers the bodies that went through it: metres along GL x and z
// at the share f of its height. Each is a damped spring struck once: the stem's first mode has a
// quarter of its mass at the tip, so a momentum J at height z leans it J (z / tall) / (m w tall),
// and no further than the body itself can push a stem over. It then swings at its own frequency
// and dies away by its own damping. A kind's numbers are the scene's, scaled to this plant's
// height; a plant of no kind takes the usual ones of its height.
float2 IF_Touch(float3 b, float f, float tall, float slice)
{
    float4 k = float4(1.4 / sqrt(tall), 0.08, 2.5 * tall * tall * tall, tall);
    if (slice > -0.5)
    {
        float4 s = _IF_SlicePlant[(int)clamp(slice + 0.5, 0.0, 15.0)];
        float size = s.w > 0.0 ? tall / s.w : 1.0;
        if (s.x > 0.0) k.xy = float2(s.x / sqrt(max(size, 0.05)), s.y);
        if (s.z > 0.0) k.z = s.z * size * size * size;
    }
    float w = 6.2831853 * k.x;
    float2 lean = 0.0;
    [loop] for (int i = 0; i < 16; i++)
    {
        float4 a = _IF_TouchA[i];
        float4 t = _IF_TouchB[i];
        if (t.w <= 0.0) continue;
        float reach = a.w + 0.3 * min(tall, 1.0);                          // the body's half width and the plant's
        float hit = 1.0 - smoothstep(0.5 * reach, reach, distance(b.xz, a.xz));
        float z = a.y - b.y;
        hit *= 1.0 - smoothstep(tall, tall + a.w + 0.05, z);               // it passed over the top
        float struck = t.w * clamp(z / tall, 0.2, 1.0) / max(0.25 * k.z * w * tall, 1e-4);
        float swing = (1.0 - exp(-4.0 * w * t.z)) * exp(-k.y * w * t.z) * cos(w * t.z);
        lean += t.xy * (hit * min(struck, 1.0) * swing);
    }
    float l = length(lean);
    return lean * (min(l, 1.0) / max(l, 1e-5)) * f * f * tall;
}

// A plant snapped in two (IFPlantBreak) is drawn as the part of its mesh between two heights:
// what lies beyond is drawn in to the stem's axis there, which leaves a ragged end.
float3 IF_Cut(float3 p, float2 keep)
{
    float y = clamp(p.y, keep.x, keep.y);
    return y == p.y ? p : float3(0.0, y, 0.0);
}

// IF_Sway for a plant the wind grid does not reach: the same formula, by the user's wind as it
// blows now. The bend grows as the speed to the 3/2 from the bundle's own, easing off toward 0.35 rad.
float3 IF_SwayLive(float3 worldPos, float3 originWS, float3 localPos, float4 sway)
{
    if (_IF_LiveWind.w < 0.5) return IF_Sway(worldPos, originWS, localPos, sway);
    float3 w = IF_ToGL(worldPos);
    float3 b = IF_ToGL(originWS);
    float2 d = _IF_LiveWind.xy;
    float t = _IF_Time;
    float h = max(w.y - b.y, 0.0);
    float tall = max(sway.z, 0.05);
    float f = clamp(h / tall, 0.0, 1.5);
    float amp = sway.x * pow(max(_IF_LiveWind.z, 0.0) / max(_IF_Wind.z, 0.5), 1.5);
    amp = amp / (1.0 + amp / 0.35);
    float gust = 1.0 - sway.w + sway.w * (0.5 + 0.5 * sin(IF_TAU * (dot(b.xz, d) - _IF_WindTravel) / max(_IF_Wind.w, 1.0)));
    float ph = frac(sin(dot(b.xz, float2(12.9898, 78.233))) * 43758.5453) * IF_TAU;
    float bend = amp * gust * (0.45 + 0.55 * sin(IF_TAU * sway.y * t + ph));
    float2 off = d * bend * f * f * tall;
    float lp = frac(sin(dot(float2(-localPos.x, localPos.z) + localPos.yy, float2(41.3, 289.1))) * 9871.0) * IF_TAU;
    float fl = sin(IF_TAU * sway.y * 3.1 * t + lp) * (0.6 + 0.4 * sin(IF_TAU * sway.y * 0.7 * t + lp * 1.7));
    off += float2(-d.y, d.x) * amp * 0.22 * fl * gust * f * f * tall;
    w.xz += off;
    w.y -= 0.5 * dot(off, off) / max(h, 0.1);
    return IF_FromGL(w);
}

// The sway of FORMAT "instances.json" with the analytic gust and oscillator replaced by the
// response field, as three levels (server/physics/plant.py vertex_offset is this function):
//   trunk    the lean (radians, along GL x and z) of this kind in the instance's cell;
//   crown    the boughs' own swing, from the kind's crown layer, sampled a little way out
//            along the bough and up the crown so that a crown does not move as one piece
//            and a gust is seen passing through it;
//   flutter  leaves, per vertex, as hard as the wind there blows.
// A vertex belongs to the crown by its height over the crown's base and its distance from
// the stem's axis (the instance's origin), which holds for meshes and for flat cards alike.
// sway = (amplitudeRad, frequencyHz, heightM, gustiness) as IF_Sway takes it; slice < 0, the
// field off, or an instance outside the grid: IF_SwayLive.
float3 IF_SwayField(float3 worldPos, float3 originWS, float3 localPos, float4 sway, float slice)
{
    float3 b = IF_ToGL(originWS);
    float2 uv = (b.xz - _IF_WindRect.xy) * _IF_WindRect.z;
    float3 w = IF_ToGL(worldPos);
    float2 touched = IF_Touch(b, clamp((w.y - b.y) / max(sway.z, 0.05), 0.0, 1.5), max(sway.z, 0.05), slice);
    float sink = 0.5 * dot(touched, touched) / max(w.y - b.y, 0.1);
    if (_IF_WindRect.w < 0.5 || slice < -0.5 || any(uv < 0.0) || any(uv > 1.0))
        return IF_SwayLive(worldPos, originWS, localPos, sway) + float3(-touched.x, -sink, touched.y);
    float3 lp3 = float3(-localPos.x, localPos.y, localPos.z);
    float t = _IF_Time;
    float h = max(w.y - b.y, 0.0);
    float tall = max(sway.z, 0.05);
    float f = clamp(h / tall, 0.0, 1.5);
    int si = (int)clamp(slice + 0.5, 0.0, 15.0);
    float4 ca = _IF_SliceCrown[si];
    float4 cb = _IF_SliceCrownB[si];
    float2 lean = SAMPLE_TEXTURE2D_ARRAY_LOD(_IF_SwayTex, sampler_IF_SwayTex, uv, slice, 0).xy * _IF_PhysSway.x;
    float3 wind = SAMPLE_TEXTURE2D_LOD(_IF_WindTex, sampler_IF_WindTex, uv, 0).xyz;
    float2 wd = wind.z > 1e-4 ? wind.xy / wind.z : _IF_Wind.xy;
    // neighbours in one cell are not one plant: each answers a little more or less
    float own = 0.8 + 0.4 * IF_Hash2(b.xz, float2(12.9898, 78.233), 43758.5453);
    float2 trunk = lean * own * f * f * tall;
    float2 off = trunk;
    float drop = 0.0;
    float2 rxz = w.xz - b.xz;
    float r = length(rxz);
    float rr = saturate(r / max(ca.y, 0.02));
    float wl = f * f;
    if (cb.y > 0.5)
    {
        float c0 = ca.x;
        float g = smoothstep(c0, c0 + 0.3 * (1.0 - c0), f);
        float cell = _IF_WindTexel;                         // one wind cell, in uv
        float2 uvc = uv + (rxz / max(r, 1e-4) * rr * 1.5 + wd * (f - c0)) * cell;
        float2 cl = SAMPLE_TEXTURE2D_ARRAY_LOD(_IF_SwayTex, sampler_IF_SwayTex, uvc, slice + _IF_PhysSway.z, 0).xy * _IF_PhysSway.w;
        float own2 = 0.75 + 0.5 * IF_Hash2(b.zx, float2(12.9898, 78.233), 43758.5453);
        float wb = g * (0.3 + 0.7 * rr);
        float2 crown = cl * own2 * wb * cb.x;
        off += crown;
        drop = 0.35 * length(crown) * rr;
        wl = g * (0.25 + 0.75 * rr);
    }
    float bob = 0.0;
    if (cb.z > 0.5)
    {
        // Leaves and twigs: amplitude in metres, growing as the wind's speed to the 3/2.
        float a = ca.z * min(pow(max(wind.z, 0.0), 1.5), 35.0) * wl * cb.w * _IF_PhysSway.x;
        float lp = IF_Hash2(rxz + (w.y - b.y), float2(41.3, 289.1), 9871.0) * IF_TAU;
        float fl1 = sin(IF_TAU * ca.w * t + lp) * (0.6 + 0.4 * sin(IF_TAU * ca.w * 0.23 * t + 1.7 * lp));
        float fl2 = sin(IF_TAU * ca.w * 1.31 * t + 2.1 * lp);
        off += float2(-wd.y, wd.x) * a * fl1 + wd * 0.4 * a * fl2;
        bob = 0.5 * a * fl2;
    }
    else
    {
        // A bundle written before the levels: the flutter of IF_Sway, as hard as the wind blows.
        float gust = clamp(wind.z / max(_IF_PhysSway.y, 0.1), 0.0, 3.0);
        float lp = frac(sin(dot(lp3.xz + lp3.yy, float2(41.3, 289.1))) * 9871.0) * IF_TAU;
        float fl = sin(IF_TAU * sway.y * 3.1 * t + lp) * (0.6 + 0.4 * sin(IF_TAU * sway.y * 0.7 * t + lp * 1.7));
        off += float2(-wd.y, wd.x) * sway.x * 0.22 * fl * gust * f * f * tall;
    }
    w.xz += off + touched;
    w.y += bob - drop - sink - 0.5 * dot(trunk, trunk) / max(h, 0.1);
    return IF_FromGL(w);
}

// The wind that raises the water's small waves at a GL point: the user's wind, as hard as the
// field blows just there (a gust is seen crossing the water); the bundle's own without a field.
float4 IF_WaterWind(float2 p)
{
    if (_IF_LiveWind.w < 0.5) return _IF_Wind;
    float speed = _IF_LiveWind.z;
    float2 uv = (p - _IF_WindRect.xy) * _IF_WindRect.z;
    if (_IF_WindRect.w > 0.5 && all(uv >= 0.0) && all(uv <= 1.0)) speed = SAMPLE_TEXTURE2D_LOD(_IF_WindTex, sampler_IF_WindTex, uv, 0).z;
    return float4(_IF_LiveWind.xy, speed, _IF_Wind.w);
}

// The simulated water surface over a world point: metres over the rest level (0 off the grid).
float IF_WaterEta(float3 worldPos)
{
    if (_IF_WaterRect.w < 0.5) return 0.0;
    float2 uv = (IF_ToGL(worldPos).xz - _IF_WaterRect.xy) * _IF_WaterRect.z;
    if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
    return SAMPLE_TEXTURE2D_LOD(_IF_WaterTex, sampler_IF_WaterTex, uv, 0).r;
}

// A wave too high for its depth falls over forward: how far its crest is thrown ahead (world x, z, m).
float2 IF_WaterLean(float3 worldPos)
{
    if (_IF_WaterRect.w < 0.5) return float2(0.0, 0.0);
    float2 uv = (IF_ToGL(worldPos).xz - _IF_WaterRect.xy) * _IF_WaterRect.z;
    if (any(uv < 0.0) || any(uv > 1.0)) return float2(0.0, 0.0);
    float4 s = SAMPLE_TEXTURE2D_LOD(_IF_WaterTex, sampler_IF_WaterTex, uv, 0);
    float v = length(s.ba);
    float over = smoothstep(0.35, 0.8, s.r / max(s.g - s.r, 0.5)) * smoothstep(0.1, 0.4, s.r) * smoothstep(0.2, 0.8, v);
    float2 d = s.ba / max(v, 1e-3) * min(1.2 * s.r, 2.0) * over;
    return float2(-d.x, d.y);      // Unity's x is the GL frame's -x
}

// Its slope (d eta / d x, d eta / d z in the GL frame), by central differences two cells apart.
float2 IF_WaterSlope(float3 worldPos, float cellM)
{
    float3 dx = float3(cellM, 0.0, 0.0), dz = float3(0.0, 0.0, cellM);
    // Unity's x is the GL frame's -x
    float ex = IF_WaterEta(worldPos - dx) - IF_WaterEta(worldPos + dx);
    float ez = IF_WaterEta(worldPos + dz) - IF_WaterEta(worldPos - dz);
    return float2(ex, ez) / (2.0 * cellM);
}

// The height of the wind's waves that the water's mesh can carry (its vertices are about a metre apart).
float IF_WavesEta(float3 worldPos)
{
    if (_IF_WavesP.z < 0.5) return 0.0;
    return SAMPLE_TEXTURE2D_LOD(_IF_WavesA, sampler_IF_WavesA, IF_ToGL(worldPos).xz * _IF_WavesP.x, 3.5).x;
}

float3 IF_RipplePatch(TEXTURE2D_PARAM(tex, smp), float4 rect, float2 p)
{
    if (rect.w < 0.5) return float3(0.0, 0.0, 0.0);
    float2 uv = (p - rect.xy) * rect.z;
    if (any(uv < 0.0) || any(uv > 1.0)) return float3(0.0, 0.0, 0.0);
    return SAMPLE_TEXTURE2D_LOD(tex, smp, uv, 0).xyz;
}

// The height of the waves the water's mesh is fine enough to carry (the wide patch), metres.
float IF_RippleEta(float3 worldPos)
{
    return IF_RipplePatch(TEXTURE2D_ARGS(_IF_RippleWide, sampler_IF_RippleWide), _IF_RippleWideRect, IF_ToGL(worldPos).xz).x * _IF_RippleGain;
}

// The fine waves at a GL point (x, z): their slope, no steeper than water stands, and how much
// of it is breaking. water.glsl's WA_RIPPLE.
float3 IF_Ripples(float2 p)
{
    float2 s = (IF_RipplePatch(TEXTURE2D_ARGS(_IF_RippleFine, sampler_IF_RippleFine), _IF_RippleFineRect, p).yz
              + IF_RipplePatch(TEXTURE2D_ARGS(_IF_RippleWide, sampler_IF_RippleWide), _IF_RippleWideRect, p).yz) * _IF_RippleGain;
    float k = length(s);
    return float3(s * min(1.0, 0.7 / max(k, 1e-4)), 0.8 * smoothstep(0.45, 0.9, k));
}

#endif // INTOFRAME_PHYSICS_COMMON
