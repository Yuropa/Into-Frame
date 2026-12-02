// The physics fields a bundle shader may read (docs/viewer/FORMAT.md "physics"): the wind grid,
// the plants' sway response and the water's surface, set as globals by WindGrid.cs and
// WaterGrid.cs. Each is off (its rect's w = 0) until its grid runs, and every use below falls
// back to the analytic formulas of BundleCommon.hlsl / WaterCommon.hlsl then.
// Include after BundleCommon.hlsl.
#ifndef INTOFRAME_PHYSICS_COMMON
#define INTOFRAME_PHYSICS_COMMON

TEXTURE2D(_IF_WindTex);        SAMPLER(sampler_IF_WindTex);     // xy: wind at 10 m (GL x, z), z: speed
TEXTURE2D_ARRAY(_IF_SwayTex);  SAMPLER(sampler_IF_SwayTex);     // slice per kind: xy lean (rad, GL x, z)
TEXTURE2D(_IF_WaterTex);       SAMPLER(sampler_IF_WaterTex);    // r: surface over rest (m), g: depth, a: wet
float4 _IF_WindRect;           // x0, z0 (GL), 1 / size, on
float4 _IF_WaterRect;          // x0, z0 (GL), 1 / size, on
float4 _IF_PhysSway;           // lean gain, base wind speed (m/s), slices, 0
float  _IF_WaterGain;          // how much of the simulated height moves the mesh

// The sway of FORMAT "instances.json" with the analytic gust and oscillator replaced by the
// response field: the lean (radians, along GL x and z) of this kind in the instance's cell.
// sway = (amplitudeRad, frequencyHz, heightM, gustiness) as IF_Sway takes it; slice < 0, the
// field off, or an instance outside the grid: IF_Sway itself.
float3 IF_SwayField(float3 worldPos, float3 originWS, float3 localPos, float4 sway, float slice)
{
    float3 b = IF_ToGL(originWS);
    float2 uv = (b.xz - _IF_WindRect.xy) * _IF_WindRect.z;
    if (_IF_WindRect.w < 0.5 || slice < -0.5 || any(uv < 0.0) || any(uv > 1.0))
        return IF_Sway(worldPos, originWS, localPos, sway);
    float3 w = IF_ToGL(worldPos);
    float3 lp3 = float3(-localPos.x, localPos.y, localPos.z);
    float t = _IF_Time;
    float h = max(w.y - b.y, 0.0);
    float tall = max(sway.z, 0.05);
    float f = clamp(h / tall, 0.0, 1.5);
    float2 lean = SAMPLE_TEXTURE2D_ARRAY_LOD(_IF_SwayTex, sampler_IF_SwayTex, uv, slice, 0).xy * _IF_PhysSway.x;
    float3 wind = SAMPLE_TEXTURE2D_LOD(_IF_WindTex, sampler_IF_WindTex, uv, 0).xyz;
    // neighbours in one cell are not one plant: each answers a little more or less
    float own = 0.8 + 0.4 * frac(sin(dot(b.xz, float2(12.9898, 78.233))) * 43758.5453);
    float2 off = lean * own * f * f * tall;
    // Leaves flutter across the wind as in IF_Sway, as hard as the wind there blows.
    float gust = clamp(wind.z / max(_IF_PhysSway.y, 0.1), 0.0, 3.0);
    float2 wd = wind.z > 1e-4 ? wind.xy / wind.z : _IF_Wind.xy;
    float lp = frac(sin(dot(lp3.xz + lp3.yy, float2(41.3, 289.1))) * 9871.0) * IF_TAU;
    float fl = sin(IF_TAU * sway.y * 3.1 * t + lp) * (0.6 + 0.4 * sin(IF_TAU * sway.y * 0.7 * t + lp * 1.7));
    off += float2(-wd.y, wd.x) * sway.x * 0.22 * fl * gust * f * f * tall;
    w.xz += off;
    w.y -= 0.5 * dot(off, off) / max(h, 0.1);
    return IF_FromGL(w);
}

// The simulated water surface over a world point: metres over the rest level (0 off the grid).
float IF_WaterEta(float3 worldPos)
{
    if (_IF_WaterRect.w < 0.5) return 0.0;
    float2 uv = (IF_ToGL(worldPos).xz - _IF_WaterRect.xy) * _IF_WaterRect.z;
    if (any(uv < 0.0) || any(uv > 1.0)) return 0.0;
    return SAMPLE_TEXTURE2D_LOD(_IF_WaterTex, sampler_IF_WaterTex, uv, 0).r;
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

#endif // INTOFRAME_PHYSICS_COMMON
