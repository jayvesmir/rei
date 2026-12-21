import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<half> values;
StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> typed;
RWStructuredBuffer<uint2> bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void typed_float16(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(source)) {
        typed[thread.x] = uint2(asuint(float(load<half>(values, source, thread.x))), 0u);
        bits[thread.x] = uint2(asuint(load_float16(words, source, thread.x)), 0u);
    }
}
