[vk::constant_id(0)] const uint width = 4u;
[vk::constant_id(1)] const int shift = -3;
[vk::constant_id(2)] const float factor = 1.5;
[vk::constant_id(5)] const bool negated = false;

RWStructuredBuffer<float> results;

[shader("compute")]
[numthreads(width, 1, 1)]
void specialized(uint3 thread : SV_DispatchThreadID) {
    const float value = float(int(thread.x) + shift) * factor;
    results[thread.x] = negated ? -value : value;
}
