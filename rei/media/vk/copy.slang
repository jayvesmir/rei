struct frame_size {
    uint width;
    uint height;
};

[[vk::push_constant]] ConstantBuffer<frame_size> constants;

Texture2D<float> frame_luma;
Texture2D<float2> frame_chroma;
[[vk::image_format("r8")]]
RWTexture2D<float> luma;
[[vk::image_format("rg8")]]
RWTexture2D<float2> chroma;

[shader("compute")]
[numthreads(8, 8, 1)]
void copy(uint3 thread : SV_DispatchThreadID) {
    uint width;
    uint height;
    chroma.GetDimensions(width, height);
    if (thread.x >= width || thread.y >= height) {
        return;
    }

    const int2 last = int2(constants.width, constants.height) - 1;
    const int2 corner = int2(thread.xy) * 2;
    for (int down = 0; down < 2; down++) {
        for (int across = 0; across < 2; across++) {
            const int2 place = corner + int2(across, down);
            luma[place] = frame_luma.Load(int3(min(place, last), 0));
        }
    }

    chroma[thread.xy] = frame_chroma.Load(int3(min(int2(thread.xy), last / 2), 0));
}
