// Everything of a scene bundle that is not the sky or the water (docs/viewer/FORMAT.md): the
// terrain and its overlays, walls, formations, backdrops, the placed models. One shader, set
// up per piece by BundleSceneLoader the way the web viewer sets up its materials; the lighting
// and the sway are BundleCommon.hlsl's, the same formulas as render-scene.py and the viewer.
Shader "IntoFrame/Bundle/Surface"
{
    Properties
    {
        [MainTexture] _BaseMap ("Base Colour", 2D) = "white" {}
        [MainColor] _BaseColor ("Base Colour Factor", Color) = (1, 1, 1, 1)
        _OcclusionMap ("Occlusion (R, ambient only)", 2D) = "white" {}
        _Cutoff ("Alpha Cutoff (0 = none)", Float) = 0
        _Sway ("Sway (amplitude rad, frequency Hz, height m, gustiness)", Vector) = (0, 0, 1, 0)
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 2
        [Enum(Off, 0, On, 1)] _ZWrite ("Z Write", Float) = 1
        [Enum(UnityEngine.Rendering.BlendMode)] _SrcBlend ("Src Blend", Float) = 1
        [Enum(UnityEngine.Rendering.BlendMode)] _DstBlend ("Dst Blend", Float) = 0
        _OffsetFactor ("Depth Offset Factor", Float) = 0
        _OffsetUnits ("Depth Offset Units", Float) = 0
    }
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Opaque" "Queue" = "Geometry" }
        Pass
        {
            Name "BundleForward"
            Tags { "LightMode" = "UniversalForward" }
            Cull [_Cull]
            ZWrite [_ZWrite]
            Blend [_SrcBlend] [_DstBlend]
            Offset [_OffsetFactor], [_OffsetUnits]

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            // multi_compile, not shader_feature: the loader makes these materials at run time,
            // so no variant may be stripped from a build for want of a material asset using it.
            #pragma multi_compile_local _ _IF_UNLIT
            #pragma multi_compile_local _ _IF_FOLIAGE
            #pragma multi_compile_local _ _IF_SWAY
            #pragma multi_compile_local _ _IF_VERTEX_COLOR
            #pragma multi_compile_local _ _ALPHATEST_ON
            #pragma multi_compile_local _ _IF_OCCLUSION

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "BundleCommon.hlsl"

            TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
            TEXTURE2D(_OcclusionMap); SAMPLER(sampler_OcclusionMap);
            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                float4 _BaseColor;
                float  _Cutoff;
                float4 _Sway;
                float  _Cull, _ZWrite, _SrcBlend, _DstBlend, _OffsetFactor, _OffsetUnits;
            CBUFFER_END

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
                float4 color      : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv         : TEXCOORD0;
                float3 normalWS   : TEXCOORD1;
                float4 color      : COLOR;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes i)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                float3 ws = TransformObjectToWorld(i.positionOS.xyz);
            #if defined(_IF_SWAY)
                ws = IF_Sway(ws, TransformObjectToWorld(float3(0, 0, 0)), i.positionOS.xyz, _Sway);
            #endif
                o.positionCS = TransformWorldToHClip(ws);
                o.normalWS = TransformObjectToWorldNormal(i.normalOS);
                o.uv = i.uv;
                o.color = i.color;
                return o;
            }

            half4 Frag(Varyings i, FRONT_FACE_TYPE face : FRONT_FACE_SEMANTIC) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float4 c = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv);
            #if defined(_IF_FOLIAGE)
                c.rgb = IF_SrgbToLinear(c.rgb);      // stored sRGB, filtered as stored (render-scene)
            #endif
                c *= _BaseColor;
                float ao = 1.0;
            #if defined(_IF_OCCLUSION)
                ao = SAMPLE_TEXTURE2D(_OcclusionMap, sampler_OcclusionMap, i.uv).r;
            #endif
            #if defined(_IF_VERTEX_COLOR)
                c *= i.color;               // a terrain overlay: COLOR_0's alpha is its blend weight
            #endif
            #if defined(_ALPHATEST_ON)
                clip(c.a - _Cutoff);
            #endif
            #if defined(_IF_UNLIT)
                float3 rgb = c.rgb;          // photographed light, drawn as is
            #else
                float3 n = normalize(i.normalWS);
                n = IS_FRONT_VFACE(face, n, -n);     // a back face is lit from its own side
            #if defined(_IF_FOLIAGE)
                float3 rgb = IF_Light(c.rgb, n, true, ao);
            #else
                float3 rgb = IF_Light(c.rgb, n, false, ao);
            #endif
            #endif
                return half4(rgb * _IF_Exposure, c.a);
            }
            ENDHLSL
        }
    }
}
