import rei.ml.backend.gpu.kernels.element;

[vk::constant_id(0)] const uint chosen = 0u;
[vk::constant_id(1)] const uint rank = 1u;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement left;
    placement right;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> left;
StructuredBuffer<kind.stored> right;
RWStructuredBuffer<uint8_t> result;

[shader("compute")]
[numthreads(64, 1, 1)]
void comparison(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.left, pushed.right);
    const kind.value a = kind.widen(left[at.first]);
    const kind.value b = kind.widen(right[at.second]);
    result[index] = uint8_t(holds<kind.value>(comparison_operation(chosen), a, b));
}
