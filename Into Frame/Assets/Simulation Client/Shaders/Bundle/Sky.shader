// A bundle's sky.jpg as Unity's skybox (docs/viewer/FORMAT.md "sky.jpg"): looked up per pixel
// with BundleCommon.hlsl's IF_SkyUV, as the web viewer and render-scene.py's render_sky do;
// sky.driftDegS turns it with the animation clock.
Shader "IntoFrame/Bundle/Sky"
{
    Properties
    {
        [NoScaleOffset] _MainTex ("Sky (equirectangular)", 2D) = "grey" {}
        _YawRad ("Yaw (rad)", Float) = 0
        _DriftRadS ("Drift (rad/s)", Float) = 0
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
            float _YawRad, _DriftRadS;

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
                return half4(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, uv, 0).rgb, 1.0);
            }
            ENDHLSL
        }
    }
}
