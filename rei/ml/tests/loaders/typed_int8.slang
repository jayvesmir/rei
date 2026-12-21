import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<int8_t> values;
StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> typed;
RWStructuredBuffer<uint2> bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void typed_int8(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(source)) {
        typed[thread.x] = uint2(asuint(int(load<int8_t>(values, source, thread.x))), 0u);
        bits[thread.x] = uint2(asuint(load_int8(words, source, thread.x)), 0u);
    }
}
