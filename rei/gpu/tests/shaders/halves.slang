StructuredBuffer<half> halves;
RWStructuredBuffer<float> floats;

[shader("compute")]
[numthreads(1, 1, 1)]
void widen(uint3 thread : SV_DispatchThreadID) {
    floats[thread.x] = float(halves[thread.x]);
}
