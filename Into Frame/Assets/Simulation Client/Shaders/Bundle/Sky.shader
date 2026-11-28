// A bundle's sky.jpg as Unity's skybox (docs/viewer/FORMAT.md "sky.jpg"): looked up per pixel
// with BundleCommon.hlsl's IF_SkyUV, as the web viewer and render-scene.py's render_sky do;
// sky.driftDegS turns it with the animation clock; sky.cone, the photographed sky at the
// photograph's resolution, is drawn over it inside its rect.
Shader "IntoFrame/Bundle/Sky"
{
    Properties
    {
        [NoScaleOffset] _MainTex ("Sky (equirectangular)", 2D) = "grey" {}
        _YawRad ("Yaw (rad)", Float) = 0
        _DriftRadS ("Drift (rad/s)", Float) = 0
        [NoScaleOffset] _ConeTex ("Photographed sky patch", 2D) = "grey" {}
        _ConeRect ("Patch rect (u0, v0, u1, v1; v from the top)", Vector) = (0, 0, 1, 1)
        _ConeOn ("Patch on", Float) = 0
    }
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "Queue" = "Background" "RenderType" = "Background" "PreviewType" = "Skybox" }
        Cull Off ZWrite Off
        Pass
        {
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "BundleCommon.hlsl"

            TEXTURE2D(_MainTex); SAMPLER(sampler_MainTex);
            TEXTURE2D(_ConeTex); SAMPLER(sampler_ConeTex);
            float _YawRad, _DriftRadS, _ConeOn;
            float4 _ConeRect;

            struct Attributes { float4 positionOS : POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; float3 dir : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };

            Varyings Vert(Attributes i)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.positionCS = TransformObjectToHClip(i.positionOS.xyz);
                o.dir = i.positionOS.xyz;          // a skybox's object space is world directions
                return o;
            }

            half4 Frag(Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float2 uv = IF_SkyUV(i.dir, _YawRad, _DriftRadS, _IF_Time);
                // No mips (the loader makes none): the longitude wraps at the back, where a mip
                // lookup across the seam would draw a line.
                float3 c = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, uv, 0).rgb;
                if (_ConeOn > 0.5)
                {
                    float3 q = IF_SkyCone(uv, _ConeRect);
                    if (q.z > 0.0) c = lerp(c, SAMPLE_TEXTURE2D_LOD(_ConeTex, sampler_ConeTex, q.xy, 0).rgb, q.z);
                }
                return half4(c, 1.0);
            }
            ENDHLSL
        }
    }
}
