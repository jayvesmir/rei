import rei.ml.vk.kernels.element;

[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const bool padded = false;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement source;
    placement result;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<WORD> source;
RWStructuredBuffer<WORD> result;

[shader("compute")]
[numthreads(64, 1, 1)]
void copy(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    if (!padded) {
        const pair at = place(index, rank, pushed.extents, pushed.source, pushed.result);
        result[at.second] = source[at.first];
        return;
    }

    uint rest = index;
    uint from = pushed.source.offset;
    bool inside = true;
    for (uint axis = 0u; axis < rank; axis++) {
        const uint here = rest / pushed.result.strides[axis];
        inside = inside && here < pushed.extents[axis];
        from += here * pushed.source.strides[axis];
        rest -= here * pushed.result.strides[axis];
    }

    result[pushed.result.offset + index] = inside ? source[from] : WORD(0);
}
