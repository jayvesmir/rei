struct sizes {
    uint channels;
    uint height;
    uint width;
    uint source_height;
    uint source_width;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> picture;
StructuredBuffer<float> positions;
RWStructuredBuffer<float> result;

float mixed(float4 corners, float2 part) {
    const float upper = lerp(corners.x, corners.y, part.x);
    const float lower = lerp(corners.z, corners.w, part.x);
    return lerp(upper, lower, part.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void warp(uint3 thread : SV_DispatchThreadID) {
    if (thread.x >= pushed.width || thread.y >= pushed.height) {
        return;
    }

    const uint plane = pushed.height * pushed.width;
    const uint pixel = thread.y * pushed.width + thread.x;
    const uint at = thread.z * 2u * plane + pixel;
    const float2 last = float2(pushed.source_width - 1u, pushed.source_height - 1u);
    const float2 position = clamp(float2(positions[at], positions[at + plane]), float2(0.0), last);
    const uint2 near = uint2(position);
    const uint2 far = min(near + 1u, uint2(last));
    const uint4 corner = uint4(near.yy, far.yy) * pushed.source_width + uint4(near.x, far.x, near.x, far.x);

    for (uint channel = 0u; channel < pushed.channels; channel++) {
        const uint layer = thread.z * pushed.channels + channel;
        const uint4 from = layer * pushed.source_height * pushed.source_width + corner;
        const float4 corners = float4(picture[from.x], picture[from.y], picture[from.z], picture[from.w]);
        result[layer * plane + pixel] = mixed(corners, position - float2(near));
    }
}
