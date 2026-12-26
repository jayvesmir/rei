import rei.ml.vk.kernels.element;

[vk::constant_id(1)] const uint rank = 1u;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    uint held[max_rank];
    placement source;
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

    uint rest = index;
    uint at = pushed.source.offset;
    bool inside = true;
    for (uint axis = rank - 1u; axis > 0u; axis--) {
        const uint outer = rest / pushed.extents[axis];
        const uint here = rest - outer * pushed.extents[axis];
        inside = inside && here < pushed.held[axis];
        at += here * pushed.source.strides[axis];
        rest = outer;
    }
    inside = inside && rest < pushed.held[0];
    at += rest * pushed.source.strides[0];

    result[index] = inside ? source[at] : WORD(0);
}
