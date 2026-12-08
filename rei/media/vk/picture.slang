struct conversion {
    uint decodes;
};

[[vk::push_constant]] ConstantBuffer<conversion> constants;

Texture2D<float4> source;
[[vk::image_format("r8")]]
RWTexture2D<float> luma;
[[vk::image_format("rg8")]]
RWTexture2D<float2> chroma;

static const float3 weights = float3(0.2126, 0.7152, 0.0722);

float3 encoded_of(float3 linear) {
    return select(linear <= 0.0031308, linear * 12.92, 1.055 * pow(linear, 1.0 / 2.4) - 0.055);
}

float3 texel(int2 place) {
    uint width;
    uint height;
    source.GetDimensions(width, height);

    const float3 stored = source.Load(int3(clamp(place, int2(0), int2(width, height) - 1), 0)).rgb;
    return constants.decodes != 0 ? encoded_of(stored) : stored;
}

float code(float value) {
    return clamp(floor(value + 0.5), 0.0, 255.0) / 255.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void picture(uint3 thread : SV_DispatchThreadID) {
    uint width;
    uint height;
    chroma.GetDimensions(width, height);
    if (thread.x >= width || thread.y >= height) {
        return;
    }

    const int2 corner = int2(thread.xy) * 2;
    float3 sum = float3(0.0);
    for (int down = 0; down < 2; down++) {
        for (int across = 0; across < 2; across++) {
            const int2 place = corner + int2(across, down);
            const float3 colour = texel(place);
            luma[place] = code(16.0 + 219.0 * dot(weights, colour));
            sum += colour;
        }
    }

    const float3 mean = sum / 4.0;
    const float level = dot(weights, mean);
    const float blue = 128.0 + 224.0 * (mean.b - level) / (2.0 * (1.0 - weights.b));
    const float red = 128.0 + 224.0 * (mean.r - level) / (2.0 * (1.0 - weights.r));
    chroma[thread.xy] = float2(code(blue), code(red));
}
