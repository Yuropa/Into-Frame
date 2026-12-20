// The ground's dents and heaps round the viewer (Physics/IFGround.cs writes the texture from the
// CPU; it is only sampled here). r: the surface's offset (m, down negative), g: how much darker the
// pressed surface looks. The mesh is too coarse for a stone's dent, so the dent is shading: the
// height field's own normal lit by the scene's sun and sky against the flat ground's, a little
// less sky in a hollow, and the packed surface's darkening. Needs BundleCommon.hlsl.
#ifndef INTOFRAME_GROUND_DENT
#define INTOFRAME_GROUND_DENT

TEXTURE2D(_IF_GroundDent); SAMPLER(sampler_IF_GroundDent);
float4 _IF_GroundDentRect;     // x0, z0 (GL), 1 / size, on
float  _IF_GroundDentTexel;    // 1 / cells across

// The factor the ground's colour takes at worldPos (1 off the patch or where nothing pressed).
float IF_GroundDentShade(float3 worldPos, float3 normalWS)
{
    if (_IF_GroundDentRect.w < 0.5) return 1.0;
    float2 uv = (IF_ToGL(worldPos).xz - _IF_GroundDentRect.xy) * _IF_GroundDentRect.z;
    if (any(uv <= 0.0) || any(uv >= 1.0)) return 1.0;
    float t = _IF_GroundDentTexel;
    float2 c = SAMPLE_TEXTURE2D_LOD(_IF_GroundDent, sampler_IF_GroundDent, uv, 0).rg;
    float hx1 = SAMPLE_TEXTURE2D_LOD(_IF_GroundDent, sampler_IF_GroundDent, uv + float2(t, 0.0), 0).r;
    float hx0 = SAMPLE_TEXTURE2D_LOD(_IF_GroundDent, sampler_IF_GroundDent, uv - float2(t, 0.0), 0).r;
    float hz1 = SAMPLE_TEXTURE2D_LOD(_IF_GroundDent, sampler_IF_GroundDent, uv + float2(0.0, t), 0).r;
    float hz0 = SAMPLE_TEXTURE2D_LOD(_IF_GroundDent, sampler_IF_GroundDent, uv - float2(0.0, t), 0).r;
    float cellM = t / _IF_GroundDentRect.z;
    float2 slopeGL = float2(hx1 - hx0, hz1 - hz0) / (2.0 * cellM);      // dh/dx, dh/dz in GL
    if (abs(c.x) + abs(slopeGL.x) + abs(slopeGL.y) + c.y < 1e-5) return 1.0;
    // the height field's normal is (-dh/dx, 1, -dh/dz) in GL; Unity's x is GL's mirrored
    float3 n0 = normalize(normalWS);
    float3 n = normalize(n0 + float3(slopeGL.x, 0.0, -slopeGL.y));
    float3 lum = float3(0.2126, 0.7152, 0.0722);
    float sun = dot(_IF_SunRadiance.rgb, lum);
    float sky = dot(_IF_Ambient.rgb, lum);
    float3 toSun = normalize(_IF_SunDir.xyz);
    float lit0 = sun * saturate(dot(n0, toSun)) + sky * (0.5 + 0.5 * n0.y);
    float lit = sun * saturate(dot(n, toSun)) + sky * (0.5 + 0.5 * n.y);
    float relief = lit / max(lit0, 1e-3);
    float hollow = 1.0 - 0.3 * saturate(-c.x * 6.0);         // less of the sky in a hollow
    return clamp(relief * hollow * (1.0 - c.y), 0.25, 1.6);
}

#endif
