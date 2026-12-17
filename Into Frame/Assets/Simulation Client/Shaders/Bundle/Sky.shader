// A bundle's sky.jpg as Unity's skybox (docs/viewer/FORMAT.md "sky.jpg"): looked up per pixel
// with BundleCommon.hlsl's IF_SkyUV, as the web viewer and render-scene.py's render_sky do;
// With a wind field (WindGrid) the clouds go with the wind, as a flat layer overhead: fast above,
// slow toward the horizon, the sun and the horizon staying put. The one picture is slid a quarter of
// the layer's height at most, two such slides half a stretch apart fading into each other. Without one,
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

            float4 _IF_Clouds;                 // the clouds' way (Unity x, z), phase 0..1, on

            float3 SkyAt(float3 dir, float drift)
            {
                float2 uv = IF_SkyUV(dir, _YawRad, drift, _IF_Time);
                // No mips (the loader makes none): the longitude wraps at the back, where a mip
                // lookup across the seam would draw a line.
                float3 c = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, uv, 0).rgb;
                if (_ConeOn > 0.5)
                {
                    float3 q = IF_SkyCone(uv, _ConeRect);
                    if (q.z > 0.0) c = lerp(c, SAMPLE_TEXTURE2D_LOD(_ConeTex, sampler_ConeTex, q.xy, 0).rgb, q.z);
                }
                return c;
            }

            // the direction whose sky has come here after the layer slid by s (in layer heights)
            float3 Upwind(float3 d, float s)
            {
                float h = max(d.y, 0.04);
                float still = smoothstep(0.02, 0.12, d.y) * (1.0 - smoothstep(0.94, 0.985, dot(d, _IF_SunDir.xyz)));
                return normalize(float3(d.x / h - _IF_Clouds.x * s * still, d.y / h, d.z / h - _IF_Clouds.y * s * still));
            }

            half4 Frag(Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                float3 d = normalize(i.dir);
                if (_IF_Clouds.w < 0.5) return half4(SkyAt(d, _DriftRadS), 1.0);
                float p = _IF_Clouds.z, q = frac(p + 0.5);
                float3 c = lerp(SkyAt(Upwind(d, 0.25 * (q - 0.5)), 0.0), SkyAt(Upwind(d, 0.25 * (p - 0.5)), 0.0),
                                smoothstep(0.0, 1.0, 1.0 - abs(2.0 * p - 1.0)));
                return half4(c, 1.0);
            }
            ENDHLSL
        }
    }
}
