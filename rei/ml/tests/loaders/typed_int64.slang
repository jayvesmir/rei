import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<int64_t> values;
StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> typed;
RWStructuredBuffer<uint2> bits;

[shader("compute")]
[numthreads(64, 1, 1)]
void typed_int64(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(source)) {
        const int64_t value = load<int64_t>(values, source, thread.x);
        typed[thread.x] = uint2(uint(value), uint(value >> 32));
        bits[thread.x] = load_int64(words, source, thread.x);
    }
}
