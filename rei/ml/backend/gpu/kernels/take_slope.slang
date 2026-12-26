import rei.ml.backend.gpu.kernels.element;

[vk::constant_id(0)] const uint rank = 1u;

struct sizes {
    uint count;
    uint row;
    uint rows;
    uint width;
    float unit;
    uint extents[max_rank];
    placement slopes;
    placement indices;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> slopes;
StructuredBuffer<uint> indices;
RWStructuredBuffer<TOTAL> result;

[shader("compute")]
[numthreads(64, 1, 1)]
void take_slope(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.slopes, pushed.indices);
    const uint wanted = indices[at.second];
    if (wanted >= pushed.rows) {
        return;
    }

    const uint onto = wanted * pushed.width + index % pushed.width;
#if defined(WHOLE)
    if (isfinite(slopes[at.first])) {
        InterlockedAdd(result[onto], int64_t(rint(slopes[at.first] * pushed.unit)));
    }
#else
    InterlockedAdd(result[onto], slopes[at.first]);
#endif
}
