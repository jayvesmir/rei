struct sizes {
    uint divisor;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<uint> source;
RWStructuredBuffer<float> target;

[shader("compute")]
[numthreads(1, 1, 1)]
void divide(uint3 thread : SV_DispatchThreadID) {
    const NUMBERS quotient = NUMBERS(source[thread.x]) / NUMBERS(pushed.divisor);
    target[thread.x] = float(quotient.x);
}
