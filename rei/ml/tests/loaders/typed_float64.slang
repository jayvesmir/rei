import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<double> values;
StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> typed;
RWStructuredBuffer<uint2> bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void typed_float64(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(source)) {
        uint low;
        uint high;
        asuint(load<double>(values, source, thread.x), low, high);
        typed[thread.x] = uint2(low, high);
        bits[thread.x] = load_float64(words, source, thread.x);
    }
}
