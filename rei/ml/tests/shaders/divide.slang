struct sizes {
    uint count;
    uint divisor;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<uint> numbers;
RWStructuredBuffer<uint> quotients;
RWStructuredBuffer<uint> remainders;
RWStructuredBuffer<uint> counts;

[shader("compute")]
[numthreads(4, 1, 1)]
void divide(uint3 thread : SV_DispatchThreadID) {
    if (thread.x >= pushed.count) {
        return;
    }

    const uint number = numbers[thread.x];
    const uint remainder = number % pushed.divisor;
    quotients[thread.x] = number / pushed.divisor;
    remainders[thread.x] = remainder;
    InterlockedAdd(counts[remainder], 1u);
}
