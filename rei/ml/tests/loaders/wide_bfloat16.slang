import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<BFloat16> values;
StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> typed;
RWStructuredBuffer<uint2> bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void wide_bfloat16(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(source)) {
        typed[thread.x] = uint2(asuint(float(load<BFloat16>(values, source, thread.x))), 0u);
        bits[thread.x] = uint2(asuint(load_bfloat16(words, source, thread.x)), 0u);
    }
}
