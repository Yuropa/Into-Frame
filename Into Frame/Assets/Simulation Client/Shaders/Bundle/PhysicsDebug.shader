// PhysicsDebugView's map: one channel of a float field through a colour ramp.
Shader "IntoFrame/Physics/DebugField"
{
    Properties
    {
        _MainTex ("Field", 2D) = "black" {}
        _Channel ("Channel (0 r, 1 g, 2 b)", Float) = 0
        _Range ("lo, hi, diverging", Vector) = (0, 1, 0, 0)
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Overlay" }
        Pass
        {
            ZTest Always ZWrite Off Cull Off
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            TEXTURE2D(_MainTex); SAMPLER(sampler_MainTex);
            float  _Channel;
            float4 _Range;

            struct Attributes { float4 positionOS : POSITION; float2 uv : TEXCOORD0; };
            struct Varyings { float4 positionCS : SV_POSITION; float2 uv : TEXCOORD0; };

            Varyings Vert(Attributes i)
            {
                Varyings o;
                o.positionCS = TransformObjectToHClip(i.positionOS.xyz);
                o.uv = i.uv;
                return o;
            }

            half4 Frag(Varyings i) : SV_Target
            {
                float4 s = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, i.uv);
                float v = _Channel < 0.5 ? s.r : (_Channel < 1.5 ? s.g : s.b);
                float t = saturate((v - _Range.x) / max(_Range.y - _Range.x, 1e-6));
                float3 c;
                if (_Range.z > 0.5)
                {
                    float3 lo = float3(0.10, 0.25, 0.55), mid = float3(0.90, 0.90, 0.90), hi = float3(0.60, 0.15, 0.10);
                    c = t < 0.5 ? lerp(lo, mid, t * 2.0) : lerp(mid, hi, t * 2.0 - 1.0);
                }
                else
                {
                    c = lerp(float3(0.06, 0.09, 0.16), float3(0.98, 0.92, 0.66), t);
                }
                return half4(c, 1.0);
            }
            ENDHLSL
        }
    }
}
