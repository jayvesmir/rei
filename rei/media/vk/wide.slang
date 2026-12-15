struct conversion {
    float red;
    float blue;
    uint on_column;
    uint on_row;
};

struct frame_size {
    uint width;
    uint height;
};

[[vk::push_constant]] ConstantBuffer<conversion> constants;
[[vk::push_constant]] ConstantBuffer<frame_size> copied;

Texture2D<float4> source;
[[vk::image_format("r16ui")]]
Texture2D<uint> frame_luma;
[[vk::image_format("rg16ui")]]
Texture2D<uint2> frame_chroma;
[[vk::image_format("r16ui")]]
RWTexture2D<uint> luma;
[[vk::image_format("rg16ui")]]
RWTexture2D<uint2> chroma;

float3 texel(int2 place) {
    uint width;
    uint height;
    source.GetDimensions(width, height);

    return saturate(source.Load(int3(clamp(place, int2(0), int2(width, height) - 1), 0)).rgb);
}

uint code(float value) {
    return uint(clamp(floor(value + 0.5), 0.0, 1023.0)) << 6;
}

float tap(int offset, uint cosited) {
    if (cosited == 0) {
        return 0.5;
    }
    return offset == 0 ? 0.5 : 0.25;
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

    const float3 weights = float3(constants.red, 1.0 - constants.red - constants.blue, constants.blue);
    const int2 corner = int2(thread.xy) * 2;
    const int first_column = constants.on_column != 0 ? -1 : 0;
    const int first_row = constants.on_row != 0 ? -1 : 0;
    float3 mean = float3(0.0);
    for (int down = first_row; down < 2; down++) {
        for (int across = first_column; across < 2; across++) {
            const int2 place = corner + int2(across, down);
            const float3 colour = texel(place);
            if (down >= 0 && across >= 0) {
                luma[place] = code(64.0 + 876.0 * dot(weights, colour));
            }
            mean += tap(down, constants.on_row) * tap(across, constants.on_column) * colour;
        }
    }

    const float level = dot(weights, mean);
    const float blue = 512.0 + 896.0 * (mean.b - level) / (2.0 * (1.0 - weights.b));
    const float red = 512.0 + 896.0 * (mean.r - level) / (2.0 * (1.0 - weights.r));
    chroma[thread.xy] = uint2(code(blue), code(red));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void copy(uint3 thread : SV_DispatchThreadID) {
    uint width;
    uint height;
    chroma.GetDimensions(width, height);
    if (thread.x >= width || thread.y >= height) {
        return;
    }

    const int2 last = int2(copied.width, copied.height) - 1;
    const int2 corner = int2(thread.xy) * 2;
    for (int down = 0; down < 2; down++) {
        for (int across = 0; across < 2; across++) {
            const int2 place = corner + int2(across, down);
            luma[place] = frame_luma.Load(int3(min(place, last), 0));
        }
    }

    chroma[thread.xy] = frame_chroma.Load(int3(min(int2(thread.xy), last / 2), 0));
}
