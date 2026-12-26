import rei.ml.vk.kernels.element;

[vk::constant_id(1)] const uint rank = 1u;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement condition;
    placement if_true;
    placement if_false;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<uint8_t> condition;
StructuredBuffer<WORD> if_true;
StructuredBuffer<WORD> if_false;
RWStructuredBuffer<WORD> result;

[shader("compute")]
[numthreads(64, 1, 1)]
void select(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.if_true, pushed.if_false);
    const pair asked = place(index, rank, pushed.extents, pushed.condition, pushed.condition);
    result[index] = condition[asked.first] != 0 ? if_true[at.first] : if_false[at.second];
}
