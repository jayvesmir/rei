import rei.ml.backend.gpu.kernels.element;

[vk::constant_id(0)] const uint rank = 1u;

struct sizes {
    uint count;
    uint row;
    uint rows;
    uint stride;
    uint extents[max_rank];
    placement indices;
    placement table;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<WORD> table;
StructuredBuffer<uint> indices;
RWStructuredBuffer<WORD> result;

[shader("compute")]
[numthreads(64, 1, 1)]
void take(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.indices, pushed.table);
    const uint wanted = indices[at.first];
    WORD found = WORD(0);
    if (wanted < pushed.rows) {
        found = table[at.second + wanted * pushed.stride];
    }
    result[index] = found;
}
