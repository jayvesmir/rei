[[vk::image_format("r8")]]
RWTexture2D<float> luma;
[[vk::image_format("rg8")]]
RWTexture2D<float2> chroma;

float level(uint value) {
    return float(value & 255) / 255.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void stores(uint3 thread : SV_DispatchThreadID) {
    uint width;
    uint height;
    luma.GetDimensions(width, height);

    if (thread.x < width && thread.y < height) {
        luma[thread.xy] = level(thread.x * 3 + thread.y * 29 + 101);
    }
    if (thread.x < width / 2 && thread.y < height / 2) {
        chroma[thread.xy] = float2(level(thread.x * 17 + thread.y * 2 + 50), level(thread.x * 23 + thread.y * 19 + 77));
    }
}
