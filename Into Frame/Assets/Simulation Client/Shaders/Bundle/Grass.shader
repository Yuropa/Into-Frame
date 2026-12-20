// The bundle's grass field (docs/viewer/FORMAT.md "grass.bin"): one instance per tuft, drawn by
// BundleSceneLoader.BuildGrass from a template of blades per tuft size, as the web viewer draws
// it (docs/viewer/viewer.js grassMaterial). Each blade bends about its own root: by the wind
// field's sway response where the physics runs (PhysicsCommon.hlsl IF_SwayField, the small
// plants' single mode), by the analytic sway of FORMAT "instances.json" where it does not.
// Blades are darker at the root and brighter at the tip, lit with an up normal, shaded by the
// ground's baked light where they stand and by the sun's shadow map, with the air drawn over.
Shader "IntoFrame/Bundle/Grass"
{
    Properties
    {
        _Sway ("Sway (amplitude rad, frequency Hz, unused, gustiness)", Vector) = (0.18, 1.4, 1, 0.4)
        _SwaySlice ("Sway response slice of the wind field (-1: analytic sway)", Float) = -1
        _GrassFade ("Fade (centre x, 0, centre z, radius m; Unity world)", Vector) = (0, 0, 0, 1000000)
    }
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Name "GrassForward"
            Tags { "LightMode" = "UniversalForward" }
            Cull Off
            ZWrite On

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

            TEXTURE2D(_IF_LightMap); SAMPLER(sampler_IF_LightMap);   // the ground's baked sun (r) and sky (g)

            // FORMAT light.lightMap, as BundleSurface.shader reads it for the small plants.
            float2 IF_LightMapAt(float3 worldPos)
            {
                float3 g = IF_ToGL(worldPos);
                float2 q = (g.xz - _IF_LmRect.xy) * _IF_LmRect.zw;
                if (_IF_LmRect.z <= 0.0 || any(q <= 0.0) || any(q >= 1.0)) return float2(1.0, 1.0);
                return SAMPLE_TEXTURE2D_LOD(_IF_LightMap, sampler_IF_LightMap, float2(q.x, 1.0 - q.y), 0).rg;
            }

            CBUFFER_START(UnityPerMaterial)
                float4 _Sway;
                float  _SwaySlice;
                float4 _GrassFade;
            CBUFFER_END

            // The tuft's colour (linear), one per instance (the loader's MaterialPropertyBlock arrays).
            UNITY_INSTANCING_BUFFER_START(GrassProps)
                UNITY_DEFINE_INSTANCED_PROP(float4, _TuftColor)
            UNITY_INSTANCING_BUFFER_END(GrassProps)

            struct Attributes
            {
                float4 positionOS : POSITION;
                float2 uv         : TEXCOORD0;      // x: the blade's shade at this height (linear)
                float4 blade      : TEXCOORD1;      // root x, root z, height above the root, blade height (template units)
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 colour     : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                float2 light      : TEXCOORD2;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes i)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                float4x4 m = GetObjectToWorldMatrix();
                float gs = length(float3(m._m01, m._m11, m._m21));             // the tuft's height (its scale)
                float3 rootWS = TransformObjectToWorld(float3(i.blade.x, 0.0, i.blade.y));
                float3 ws = TransformObjectToWorld(i.positionOS.xyz);
                // The last tufts drawn shrink into the ground.
                float fade = 1.0 - smoothstep(_GrassFade.w * 0.8, _GrassFade.w, distance(rootWS.xz, _GrassFade.xz));
                ws = rootWS + (ws - rootWS) * fade;
                float tall = max(i.blade.w * gs * fade, 0.03);
                ws = IF_SwayField(ws, rootWS, i.positionOS.xyz, float4(_Sway.x, _Sway.y, tall, _Sway.w), _SwaySlice);
                o.positionCS = TransformWorldToHClip(ws);
                o.positionWS = ws;
                float4 tc = UNITY_ACCESS_INSTANCED_PROP(GrassProps, _TuftColor);
                o.colour = tc.rgb * i.uv.x;
                o.light = IF_LightMapAt(rootWS);
                return o;
            }

            half4 Frag(Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float3 rgb = IF_Light(i.colour, float3(0.0, 1.0, 0.0), false, 1.0);
                float shadowLit = 1.0;
            #if defined(_MAIN_LIGHT_SHADOWS) || defined(_MAIN_LIGHT_SHADOWS_CASCADE)
                shadowLit = MainLightRealtimeShadow(TransformWorldToShadowCoord(i.positionWS));
            #endif
                rgb *= if_light_mod(_IF_Tone.rgb, i.light.x, i.light.y, shadowLit, 0.0);
                rgb = if_grade(rgb, _IF_GradeR.xyz, _IF_GradeG.xyz, _IF_GradeB.xyz, 1.0);
                rgb = if_haze(rgb, distance(_WorldSpaceCameraPos, i.positionWS), _IF_Haze);
                return half4(rgb * _IF_Exposure, 1.0);
            }
            ENDHLSL
        }
    }
}
