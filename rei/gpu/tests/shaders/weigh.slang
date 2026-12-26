struct sizes {
    uint rounds;
}

[[vk::constant_id(0)]] const uint count = 4u;
[[vk::constant_id(1)]] const uint lanes = 8u;
[[vk::constant_id(2)]] const float scale = 0.5f;
[[vk::constant_id(3)]] const int shift = -3;
[[vk::constant_id(4)]] const bool skips = false;

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> numbers;
RWStructuredBuffer<float> results;

groupshared float held[count];

[shader("compute")]
[numthreads(lanes, 1, 1)]
void weigh(uint3 thread : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    float weights[count];
    [unroll]
    for (uint i = 0u; i < count; i++) {
        weights[i] = 0.0f;
        [unroll]
        for (uint j = 0u; j < 3u; j++) {
            weights[i] += float(i + j);
        }
    }
    if (lane < count) {
        held[lane] = numbers[thread.x] * weights[lane];
    }
    GroupMemoryBarrierWithGroupSync();

    float total = 0.0f;
    for (uint round = 0u; round < pushed.rounds; round++) {
        if (skips && (round % 2u) == 1u) {
            continue;
        }

        total += (held[round % count] * scale) + float(shift);
    }
    results[thread.x] = total;
}
