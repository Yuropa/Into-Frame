// A bundle's water.glb (docs/viewer/FORMAT.md "water.glb"): the photographed water with the
// moving surface of docs/viewer/water.glsl laid over it -- the same code the web viewer and
// render-scene.py --animate run, translated by scripts/sync-unity-shaders.py into
// WaterCommon.hlsl. Its inputs are filled here exactly as viewer.js fills them; the
// script's --check fails when water.glsl grows an input this file does not set.
Shader "IntoFrame/Bundle/Water"
{
    Properties
    {
        [MainTexture] _BaseMap ("Photographed Water", 2D) = "white" {}
        _IsSea ("Sea (1) or River/Lake (0)", Float) = 0
        [NoScaleOffset] _ConeTex ("Photographed cone patch", 2D) = "grey" {}
        _ConeRect ("Patch rect (u0, v0, u1, v1; v from the top)", Vector) = (0, 0, 1, 1)
        _ConeOn ("Patch on", Float) = 0
        _IFShade ("Scene shade taken (lighting.glsl)", Float) = 0.5
    }
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry+10" }
        Pass
        {
            Name "BundleWater"
            Tags { "LightMode" = "UniversalForward" }
            Cull Off

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
            #include "BundleCommon.hlsl"
            #include "PhysicsCommon.hlsl"
            #include "LightingCommon.hlsl"

            TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
            TEXTURE2D(_ConeTex); SAMPLER(sampler_ConeTex);
            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                float  _IsSea;
                float4 _ConeRect;
                float  _ConeOn;
                float  _IFShade;
            CBUFFER_END

            // The photographed water in linear RGB (an sRGB texture reads back linear). water.glsl
            // works in glTF's uv (v down); the mesh carries Unity's (v up), so flip back here.
            // waterCone (FORMAT "waterCone"): the photographed cone at the photograph's resolution
            // for the fine detail (bias under 0.5), as viewer.js's water_tex.
            float3 water_tex(float2 uv, float bias)
            {
                float3 c = SAMPLE_TEXTURE2D_BIAS(_BaseMap, sampler_BaseMap, float2(uv.x, 1.0 - uv.y), bias).rgb;
                if (_ConeOn > 0.5 && bias < 0.5)
                {
                    float2 q = (uv - _ConeRect.xy) / (_ConeRect.zw - _ConeRect.xy);
                    float e = min(min(q.x, 1.0 - q.x) * (_ConeRect.z - _ConeRect.x) * 360.0, min(q.y, 1.0 - q.y) * (_ConeRect.w - _ConeRect.y) * 180.0);
                    if (e > 0.0) c = lerp(c, SAMPLE_TEXTURE2D_BIAS(_ConeTex, sampler_ConeTex, float2(q.x, 1.0 - q.y), bias).rgb, saturate(e));
                }
                return c;
            }

            #define WA_RIPPLE IF_Ripples
            #include "WaterCommon.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float2 uv         : TEXCOORD0;
                float2 current    : TEXCOORD1;   // _CURRENT, m/s, GL frame (x, z)
                float4 shoreSwell : TEXCOORD2;   // _SHORE, _SWELL.x, _SWELL.y
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv         : TEXCOORD0;
                float2 current    : TEXCOORD1;
                float4 shoreSwell : TEXCOORD2;
                float3 positionWS : TEXCOORD3;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes i)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.positionWS = TransformObjectToWorld(i.positionOS.xyz);
                // The simulated height field (WaterGrid, FORMAT "physics") moves the sheet; off, eta = 0.
                o.positionWS.y += IF_WaterEta(o.positionWS) * _IF_WaterGain + IF_RippleEta(o.positionWS);
                o.positionCS = TransformWorldToHClip(o.positionWS);
                o.uv = float2(i.uv.x, 1.0 - i.uv.y);
                o.current = i.current;
                o.shoreSwell = i.shoreSwell;
                return o;
            }

            half4 Frag(Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                WaterColourArgs w;
                w.uv = i.uv;
                w.wpos = IF_ToGL(i.positionWS);
                w.campos = IF_ToGL(GetCameraPositionWS());
                w.vel = i.current;
                w.shore = i.shoreSwell.x;
                w.swell = i.shoreSwell.yz;
                w.sea = _IsSea;
                w.t = _IF_Time;
                w.wind = IF_WaterWind(w.wpos.xz);
                w.surf = _IF_Surf.xy;
                w.boatA = _IF_BoatA;
                w.boatB = _IF_BoatB;
                w.sun_l = _IF_SunDirGL.xyz;
                w.sun_c = _IF_SunColourRaw.rgb;
                w.sky_zen = _IF_SkyZen.rgb;
                w.sky_hor = _IF_SkyHor.rgb;
                float3 rgb = water_colour_s(w);
                // A boat's (or a quay's) shadow on the water, as the viewer draws it (lighting.glsl).
                float shadowLit = 1.0;
            #if defined(_MAIN_LIGHT_SHADOWS) || defined(_MAIN_LIGHT_SHADOWS_CASCADE)
                shadowLit = MainLightRealtimeShadow(TransformWorldToShadowCoord(i.positionWS));
            #endif
                rgb *= lerp(float3(1.0, 1.0, 1.0), if_light_mod(_IF_Tone.rgb, 1.0, 1.0, shadowLit, 0.0), _IFShade);
                // The simulated waves' faces: brighter toward the sun, darker away (a plain slope
                // term, not water.glsl's optics; the sheet's own displacement is too coarse to shade).
                if (_IF_WaterRect.w > 0.5)
                {
                    float2 slope = IF_WaterSlope(i.positionWS, 0.5 / max(_IF_WaterRect.z * 256.0, 1e-4)) * _IF_WaterGain;
                    rgb *= 1.0 + clamp(-dot(slope, _IF_SunDirGL.xz) * 2.5, -0.3, 0.3);
                }
                float2 ripple = IF_Ripples(w.wpos.xz).xy;
                rgb *= 1.0 + clamp(-dot(ripple, _IF_SunDirGL.xz) * 2.5, -0.45, 0.45);
                return half4(rgb * _IF_Exposure, 1.0);
            }
            ENDHLSL
        }
    }
}
