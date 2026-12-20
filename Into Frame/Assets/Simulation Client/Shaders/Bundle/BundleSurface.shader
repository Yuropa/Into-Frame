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
        _Cut ("Drawn between these heights of the model (x, y; a snapped plant)", Vector) = (-1000000, 1000000, 0, 0)
        _SwaySlice ("Sway response slice of the wind field (-1: analytic sway)", Float) = -1
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 2
        [Enum(Off, 0, On, 1)] _ZWrite ("Z Write", Float) = 1
        [Enum(UnityEngine.Rendering.BlendMode)] _SrcBlend ("Src Blend", Float) = 1
        [Enum(UnityEngine.Rendering.BlendMode)] _DstBlend ("Dst Blend", Float) = 0
        _OffsetFactor ("Depth Offset Factor", Float) = 0
        _OffsetUnits ("Depth Offset Units", Float) = 0
        _IFShade ("Scene shade taken (0..1, lighting.glsl)", Float) = 0
        _IFHazed ("Air drawn over it (0/1)", Float) = 0
        _DetailMap ("Terrain detail (linear data, REPEAT)", 2D) = "gray" {}
        _Detail ("Terrain detail (mode, period m, gain, 0)", Vector) = (0, 4, 1, 0)
        _IFDent ("Ground that shows its dents (0/1, Physics/IFGround.cs)", Float) = 0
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
            #pragma multi_compile_local _ _IF_LIGHT_ATTR _IF_LIGHT_MAP
            #pragma multi_compile_local _ _IF_DETAIL
            // The sun's shadow map round the viewer (URP's main light; the loader makes one).
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
            #include "BundleCommon.hlsl"
            #include "PhysicsCommon.hlsl"
            #include "LightingCommon.hlsl"
            #include "GroundDent.hlsl"

            TEXTURE2D(_IF_LightMap); SAMPLER(sampler_IF_LightMap);   // the ground's baked sun (r) and sky (g)
            
            // FORMAT light.lightMap: the ground's baked sun and sky seen where a plant stands (1, 1 outside).
            float2 IF_LightMapAt(float3 worldPos)
            {
                float3 g = IF_ToGL(worldPos);
                float2 q = (g.xz - _IF_LmRect.xy) * _IF_LmRect.zw;
                if (_IF_LmRect.z <= 0.0 || any(q <= 0.0) || any(q >= 1.0)) return float2(1.0, 1.0);
                return SAMPLE_TEXTURE2D_LOD(_IF_LightMap, sampler_IF_LightMap, float2(q.x, 1.0 - q.y), 0).rg;
            }

            TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
            TEXTURE2D(_OcclusionMap); SAMPLER(sampler_OcclusionMap);
            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                float4 _BaseColor;
                float  _Cutoff;
                float4 _Sway;
                float  _SwaySlice;
                float4 _Cut;
                float  _Cull, _ZWrite, _SrcBlend, _DstBlend, _OffsetFactor, _OffsetUnits;
                float  _IFShade, _IFHazed;
                float4 _Detail;
                float4 _BaseMap_TexelSize;
                float  _IFDent;
            CBUFFER_END

            // The terrain detail (docs/viewer/terrain.glsl, translated to TerrainCommon.hlsl): the
            // host's sampler of the bundle's detail texture (linear data, REPEAT).
            TEXTURE2D(_DetailMap); SAMPLER(sampler_DetailMap);
            float3 terrain_detail_tex(float2 uv, float2 dx, float2 dy)
            {
                return SAMPLE_TEXTURE2D_GRAD(_DetailMap, sampler_DetailMap, uv, dx, dy).rgb;
            }
            #include "TerrainCommon.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
                float4 color      : COLOR;
                float3 light      : TEXCOORD3;      // the bundle's _LIGHT: sun seen, sky seen, photo
                float3 detailw    : TEXCOORD4;      // the bundle's _DETAILW: the detail layers' weights
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv         : TEXCOORD0;
                float3 normalWS   : TEXCOORD1;
                float4 color      : COLOR;
                float3 positionWS : TEXCOORD2;
                float3 light      : TEXCOORD3;
                float3 detailw    : TEXCOORD4;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes i)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                float3 ws = TransformObjectToWorld(IF_Cut(i.positionOS.xyz, _Cut.xy));
            #if defined(_IF_SWAY)
                ws = IF_SwayField(ws, TransformObjectToWorld(float3(0, 0, 0)), i.positionOS.xyz, _Sway, _SwaySlice);
            #endif
                o.positionCS = TransformWorldToHClip(ws);
                o.normalWS = TransformObjectToWorldNormal(i.normalOS);
                o.uv = i.uv;
                o.color = i.color;
                o.positionWS = ws;
                o.detailw = i.detailw;
            #if defined(_IF_LIGHT_ATTR)
                o.light = i.light;
            #elif defined(_IF_LIGHT_MAP)
                o.light = float3(IF_LightMapAt(ws), 0.0);   // where the plant stands
            #else
                o.light = float3(1.0, 1.0, 0.0);
            #endif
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
            #if defined(_IF_DETAIL)
                // The base terrain's bake holds its tiles' low frequencies; the detail brings the
                // high ones back (mode 1), or fills in where an overlay's own texels are magnified
                // (mode 2), as render-scene and the viewer do.
                float tdAmt = _Detail.x > 1.5 ? terrain_detail_amount(i.uv, _BaseMap_TexelSize.zw) : 1.0;
                c.rgb = terrain_detail(c.rgb, i.detailw, i.positionWS, cross(ddx(i.positionWS), ddy(i.positionWS)),
                                       tdAmt, _Detail.y, _Detail.z);
            #endif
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
                // The scene light (docs/viewer/lighting.glsl, as render-scene and the viewer): the
                // shade from the baked sun and sky and this sun's shadow map, then the air.
                float shadowLit = 1.0;
            #if defined(_MAIN_LIGHT_SHADOWS) || defined(_MAIN_LIGHT_SHADOWS_CASCADE)
                shadowLit = MainLightRealtimeShadow(TransformWorldToShadowCoord(i.positionWS));
            #endif
                rgb *= lerp(float3(1.0, 1.0, 1.0), if_light_mod(_IF_Tone.rgb, i.light.x, i.light.y, shadowLit, i.light.z), _IFShade);
                rgb = if_grade(rgb, _IF_GradeR.xyz, _IF_GradeG.xyz, _IF_GradeB.xyz, 1.0);
                if (_IFHazed > 0.5) rgb = if_haze(rgb, distance(_WorldSpaceCameraPos, i.positionWS), _IF_Haze);
            #endif
                // The ground's dents and heaps (GroundDent.hlsl): new relief the photograph never saw,
                // so it shades the unlit overlays as well as the lit terrain.
                if (_IFDent > 0.5) rgb *= IF_GroundDentShade(i.positionWS, i.normalWS);
                return half4(rgb * _IF_Exposure, c.a);
            }
            ENDHLSL
        }

        // Casting into the sun's shadow map: the same sway and cutout as the forward pass.
        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ZWrite On
            ZTest LEqual
            ColorMask 0
            Cull [_Cull]

            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex ShadowVert
            #pragma fragment ShadowFrag
            #pragma multi_compile_instancing
            #pragma multi_compile_local _ _IF_SWAY
            #pragma multi_compile_local _ _ALPHATEST_ON

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
            #include "BundleCommon.hlsl"
            #include "PhysicsCommon.hlsl"

            float3 _LightDirection;     // set by URP for the shadow pass

            TEXTURE2D(_BaseMap); SAMPLER(sampler_BaseMap);
            CBUFFER_START(UnityPerMaterial)
                float4 _BaseMap_ST;
                float4 _BaseColor;
                float  _Cutoff;
                float4 _Sway;
                float  _SwaySlice;
                float4 _Cut;
                float  _Cull, _ZWrite, _SrcBlend, _DstBlend, _OffsetFactor, _OffsetUnits;
                float  _IFShade, _IFHazed;
                float4 _Detail;
                float4 _BaseMap_TexelSize;
                float  _IFDent;
            CBUFFER_END

            struct SAttributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                float2 uv         : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct SVaryings
            {
                float4 positionCS : SV_POSITION;
                float2 uv         : TEXCOORD0;
            };

            SVaryings ShadowVert(SAttributes i)
            {
                SVaryings o = (SVaryings)0;
                UNITY_SETUP_INSTANCE_ID(i);
                float3 ws = TransformObjectToWorld(IF_Cut(i.positionOS.xyz, _Cut.xy));
            #if defined(_IF_SWAY)
                ws = IF_SwayField(ws, TransformObjectToWorld(float3(0, 0, 0)), i.positionOS.xyz, _Sway, _SwaySlice);
            #endif
                float3 nws = TransformObjectToWorldNormal(i.normalOS);
                float4 cs = TransformWorldToHClip(ApplyShadowBias(ws, nws, _LightDirection));
            #if UNITY_REVERSED_Z
                cs.z = min(cs.z, UNITY_NEAR_CLIP_VALUE);
            #else
                cs.z = max(cs.z, UNITY_NEAR_CLIP_VALUE);
            #endif
                o.positionCS = cs;
                o.uv = i.uv;
                return o;
            }

            half4 ShadowFrag(SVaryings i) : SV_Target
            {
            #if defined(_ALPHATEST_ON)
                clip(SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, i.uv).a * _BaseColor.a - _Cutoff);
            #endif
                return 0;
            }
            ENDHLSL
        }
    }
}
