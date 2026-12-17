// Copies one slice of Meta's environment depth texture array into a float render
// texture, so the app can read the depth of a capture back to the CPU.
Shader "Hidden/SpatialLive/Depth Slice"
{
    SubShader
    {
        Pass
        {
            ZTest Always Cull Off ZWrite Off

            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #pragma target 3.5
            #include "UnityCG.cginc"

            UNITY_DECLARE_TEX2DARRAY(_DepthArray);
            float _Slice;

            float4 frag(v2f_img input) : SV_Target
            {
                return UNITY_SAMPLE_TEX2DARRAY(_DepthArray, float3(input.uv, _Slice)).r;
            }
            ENDCG
        }
    }
}
