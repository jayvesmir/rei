import rei.ml.vk.kernels.element;

[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const bool padded = false;
[vk::constant_id(3)] const uint wide = 1u;
[vk::constant_id(4)] const uint tall = 1u;
[vk::constant_id(5)] const uint unit = 1u;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement source;
    placement result;
    uint source_step;
    uint result_step;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<WORD> source;
RWStructuredBuffer<WORD> result;

static const uint max_side = 8u;

void copy_tile(uint index) {
    const pair at = place(index, rank, pushed.extents, pushed.source, pushed.result);
    WORD values[max_side * max_side];

    [unroll]
    for (uint i = 0u; i < tall; i++) {
        const uint from = (at.first + i * pushed.source_step) & ~(unit - 1u);
        [unroll]
        for (uint j = 0u; j < wide; j++) {
            values[i * wide + j] = source[from + j];
        }
    }
    [unroll]
    for (uint j = 0u; j < wide; j++) {
        const uint onto = (at.second + j * pushed.result_step) & ~(unit - 1u);
        [unroll]
        for (uint i = 0u; i < tall; i++) {
            result[onto + i] = values[i * wide + j];
        }
    }
}

void copy_or_fill(uint index) {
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

[shader("compute")]
[numthreads(64, 1, 1)]
void copy(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    if (padded) {
        copy_or_fill(index);
    } else {
        copy_tile(index);
    }
}
