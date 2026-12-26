import rei.ml.backend.gpu.kernels.element;

[vk::constant_id(0)] const uint rank = 1u;
[vk::constant_id(1)] const bool holds_exponents = false;
[vk::constant_id(2)] const uint burst = 8u;

struct sizes {
    uint count;
    uint turns;
    uint extents[max_rank];
    placement source;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<uint> source;
RWStructuredBuffer<uint> result;

static const uint threads = 64u;

groupshared uint parts[threads];

[shader("compute")]
[numthreads(threads, 1, 1)]
void largest_exponent(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    const uint begin = group.x * pushed.turns * burst * threads + thread;
    uint largest = 0u;
    for (uint turn = 0u; turn < pushed.turns; turn++) {
        uint found[burst];
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            const uint index = min(begin + (turn * burst + i) * threads, pushed.count - 1u);
            found[i] = source[place(index, rank, pushed.extents, pushed.source, pushed.source).first];
        }
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            largest = max(largest, holds_exponents ? found[i] : (found[i] >> 23u) & 0xFFu);
        }
    }
    parts[thread] = largest;
    GroupMemoryBarrierWithGroupSync();

    if (thread > 0u) {
        return;
    }
    for (uint i = 1u; i < threads; i++) {
        largest = max(largest, parts[i]);
    }
    result[group.x] = largest;
}
