struct conversion {
    float luma_scale;
    float luma_offset;
    float red_luma;
    float red_chroma;
    float red_offset;
    float green_blue;
    float green_red;
    float green_offset;
    float blue_luma;
    float blue_chroma;
    float blue_offset;
    float sample_top;
    float top;
    uint width;
    uint height;
    uint orientation;
    uint gray;
    uint encodes;
};

[[vk::push_constant]] ConstantBuffer<conversion> constants;

Texture2D<float> luma;
Texture2D<float2> chroma;

uint2 stored(uint2 shown) {
    const uint right = constants.width - 1;
    const uint bottom = constants.height - 1;

    switch (constants.orientation) {
    case 2:
        return uint2(right - shown.x, shown.y);
    case 3:
        return uint2(right - shown.x, bottom - shown.y);
    case 4:
        return uint2(shown.x, bottom - shown.y);
    case 5:
        return uint2(shown.y, shown.x);
    case 6:
        return uint2(shown.y, bottom - shown.x);
    case 7:
        return uint2(right - shown.y, bottom - shown.x);
    case 8:
        return uint2(right - shown.y, shown.x);
    default:
        return shown;
    }
}

float code_of(float sample) {
    return round(sample * constants.sample_top);
}

float2 chroma_codes(int2 at) {
    const float2 pair = chroma.Load(int3(at, 0));

    return float2(code_of(pair.x), code_of(pair.y));
}

float quantized(float value) {
    return clamp(floor(value * constants.top + 0.5), 0.0, constants.top) / constants.top;
}

float3 linear_of(float3 encoded) {
    return select(encoded <= 0.04045, encoded / 12.92, pow((encoded + 0.055) / 1.055, 2.4));
}

[shader("vertex")]
float4 vertex(uint index : SV_VulkanVertexID) : SV_Position {
    const float2 corner = float2((index << 1) & 2, index & 2);

    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}

[shader("fragment")]
float4 fragment(float4 position : SV_Position) : SV_Target {
    const uint2 at = stored(uint2(position.xy));
    const float y = code_of(luma.Load(int3(at, 0)));

    if (constants.gray != 0) {
        return float4(quantized(y * constants.luma_scale + constants.luma_offset), 1.0, 0.0, 1.0);
    }

    const int2 last = int2((constants.width + 1) / 2, (constants.height + 1) / 2) - 1;
    const int2 near = int2(at / 2);
    const int2 step = select((at & 1) != 0, int2(1), int2(-1));
    const int2 far = clamp(near + step, int2(0), last);

    const float2 column = chroma_codes(near) * 3.0 + chroma_codes(int2(near.x, far.y));
    const float2 side = chroma_codes(int2(far.x, near.y)) * 3.0 + chroma_codes(far);
    const float2 sums = column * 3.0 + side;
    const float blue = sums.x;
    const float red = sums.y;

    const float3 color = float3(
        y * constants.red_luma + (red * constants.red_chroma + constants.red_offset),
        y * constants.luma_scale +
            ((constants.green_offset - blue * constants.green_blue) - red * constants.green_red),
        y * constants.blue_luma + (blue * constants.blue_chroma + constants.blue_offset));
    const float3 codes = float3(quantized(color.r), quantized(color.g), quantized(color.b));

    return float4(constants.encodes != 0 ? linear_of(codes) : codes, 1.0);
}
