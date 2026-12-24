StructuredBuffer<uint> wide;
StructuredBuffer<uint8_t> narrow;
RWStructuredBuffer<uint> same_wide;
RWStructuredBuffer<uint> same_narrow;
RWStructuredBuffer<uint> length;

[shader("compute")]
[numthreads(4, 1, 1)]
void same(uint3 thread : SV_DispatchThreadID) {
    uint count;
    uint stride;
    wide.GetDimensions(count, stride);
    if (thread.x == 0u) {
        length[0] = count;
    }
    if (thread.x < count) {
        same_wide[thread.x] = wide[thread.x];
        same_narrow[thread.x] = uint(narrow[thread.x]);
    }
}
