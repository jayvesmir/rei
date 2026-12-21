import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<FloatE4M3> values;
StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> typed;
RWStructuredBuffer<uint2> bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void wide_float8_e4m3(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(source)) {
        typed[thread.x] = uint2(asuint(float(load<FloatE4M3>(values, source, thread.x))), 0u);
        bits[thread.x] = uint2(asuint(load_float8_e4m3(words, source, thread.x)), 0u);
    }
}
