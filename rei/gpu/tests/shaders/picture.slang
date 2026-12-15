float level(uint value) {
    return float(value & 255) / 255.0;
}

[shader("vertex")]
float4 vertex(uint index : SV_VulkanVertexID) : SV_Position {
    const float2 corner = float2((index << 1) & 2, index & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fragment(float4 position : SV_Position) : SV_Target {
    const uint2 at = uint2(position.xy);
    return float4(level(at.x * 7 + at.y * 13 + 1), level(at.x * 11 + at.y * 5 + 3), 0.0, 1.0);
}
