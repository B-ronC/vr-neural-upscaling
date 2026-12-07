Shader "Custom/StereoSideBySideOptimized"
{
    Properties
    {
        _MainTex ("Stereo JPEG Frame", 2D) = "white" {}
        _FlipY ("Flip Vertically", Float) = 0
        // Kept for material compatibility.  The current server sends JPEG,
        // which Unity decodes to RGB; leave this at 0.
        _NativeBgr ("Legacy BGR Swap", Float) = 0
        // Kept for existing materials.  The C# receiver sets it to 0 because
        // native and SR frames now share the same JPEG orientation.
        _NativeFlipY ("Legacy Native Flip", Float) = 0
    }

    SubShader
    {
        Tags
        {
            "RenderPipeline" = "UniversalPipeline"
            "Queue" = "Background"
            "RenderType" = "Opaque"
        }

        LOD 100
        Cull Off
        ZWrite Off
        ZTest Always
        Blend Off

        Pass
        {
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            TEXTURE2D(_MainTex);
            SAMPLER(sampler_MainTex);

            float _FlipY;
            float _NativeBgr;
            float _NativeFlipY;

            struct Attributes
            {
                float4 positionOS : POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                output.positionHCS = TransformObjectToHClip(input.positionOS.xyz);
                output.uv = input.uv;

                // One orientation is used for both modes.  _NativeFlipY is
                // retained only so older materials can still force a flip.
                float flipY = (_NativeFlipY > 0.5) ? 1.0 : _FlipY;
                if (flipY > 0.5)
                    output.uv.y = 1.0 - output.uv.y;

                return output;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                // Eye 0 samples [0, 0.5); eye 1 samples [0.5, 1.0).
                float2 uv = input.uv;
                uv.x = uv.x * 0.5 + (float)unity_StereoEyeIndex * 0.5;

                half4 color = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, uv);
                if (_NativeBgr > 0.5)
                    color.rgb = color.bgr;
                return color;
            }
            ENDHLSL
        }
    }
}
