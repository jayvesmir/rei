[vk::constant_id(0)] const float reach = 1.0;
[vk::constant_id(1)] const float strength = 1.0;

struct varying {
    float4 clip : SV_Position;
    float3 tint;
};

[shader("vertex")]
varying vertex(float2 position, float3 color) {
    varying result;
    result.clip = float4(position * reach, 0.0, 1.0);
    result.tint = color;

    return result;
}

[shader("fragment")]
float4 fragment(float3 tint) : SV_Target {
    return float4(tint * strength, 1.0);
}
