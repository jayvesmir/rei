RWStructuredBuffer<BFloat16> numbers;
RWStructuredBuffer<float> widened;

[shader("compute")]
[numthreads(4, 1, 1)]
void sample(uint3 thread : SV_DispatchThreadID) {
    widened[thread.x] = float(numbers[thread.x]);
    numbers[thread.x] = BFloat16(1.5f);
}
