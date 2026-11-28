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

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "BundleCommon.hlsl"

            TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                float  _IsSea;
            CBUFFER_END

            // The photographed water in linear RGB (an sRGB texture reads back linear). water.glsl
            // works in glTF's uv (v down); the mesh carries Unity's (v up), so flip back here.
            float3 water_tex(float2 uv, float bias)
            {
                return SAMPLE_TEXTURE2D_BIAS(_BaseMap, sampler_BaseMap, float2(uv.x, 1.0 - uv.y), bias).rgb;
            }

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
                w.wind = _IF_Wind;
                w.surf = _IF_Surf.xy;
                w.boatA = _IF_BoatA;
                w.boatB = _IF_BoatB;
                w.sun_l = _IF_SunDirGL.xyz;
                w.sun_c = _IF_SunColourRaw.rgb;
                float3 rgb = water_colour_s(w);
                return half4(rgb * _IF_Exposure, 1.0);
            }
            ENDHLSL
        }
    }
}
