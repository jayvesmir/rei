import rei.ml.vk.tensor;

enum dtype : uint {
    uint8 = 4,
    float16 = 13,
    float32 = 17,
}

struct decoding {
    tensor source;
    dtype loader;
}

[[vk::push_constant]] ConstantBuffer<decoding> parameters;

StructuredBuffer<uint> words;
RWStructuredBuffer<float> values;

[shader("compute")]
[numthreads(64, 1, 1)]
void decode(uint3 thread : SV_DispatchThreadID) {
    const tensor source = parameters.source;
    if (thread.x >= elements(source)) {
        return;
    }

    switch (parameters.loader) {
    case dtype.uint8:
        values[thread.x] = float(load_uint8(words, source, thread.x));
        break;
    case dtype.float16:
        values[thread.x] = load_float16(words, source, thread.x);
        break;
    case dtype.float32:
        values[thread.x] = load_float32(words, source, thread.x);
        break;
    }
}
