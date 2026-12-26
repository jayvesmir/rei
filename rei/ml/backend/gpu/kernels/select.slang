import rei.ml.backend.gpu.kernels.element;

[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const bool true_in_place = false;
[vk::constant_id(3)] const bool false_in_place = false;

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
    WORD chosen;
    if (condition[asked.first] != 0) {
        chosen = true_in_place ? result[index] : if_true[at.first];
    } else {
        chosen = false_in_place ? result[index] : if_false[at.second];
    }
    result[index] = chosen;
}
