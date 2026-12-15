Texture2D<float> luma;
Texture2D<float2> chroma;
RWStructuredBuffer<float> samples;

[shader("compute")]
[numthreads(1, 1, 1)]
void planes(uint3 thread : SV_DispatchThreadID) {
    uint width;
    uint height;
    luma.GetDimensions(width, height);

    samples[thread.y * width + thread.x] = luma.Load(int3(thread.xy, 0));

    if (thread.x < width / 2 && thread.y < height / 2) {
        const float2 pair = chroma.Load(int3(thread.xy, 0));
        const uint at = width * height + (thread.y * width / 2 + thread.x) * 2;
        samples[at] = pair.x;
        samples[at + 1] = pair.y;
    }
}
