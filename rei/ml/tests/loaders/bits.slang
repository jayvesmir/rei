import rei.ml.vk.tensor;

enum dtype : uint {
    boolean = 0,
    uint8 = 4,
    int8 = 5,
    float8_e5m2 = 6,
    float8_e4m3 = 7,
    float8_e4m3fnuz = 9,
    float8_e5m2fnuz = 10,
    int16 = 11,
    uint16 = 12,
    float16 = 13,
    bfloat16 = 14,
    int32 = 15,
    uint32 = 16,
    float32 = 17,
    complex64 = 18,
    float64 = 19,
    int64 = 20,
    uint64 = 21,
}

struct decoding {
    tensor source;
    dtype loader;
}

[[vk::push_constant]] ConstantBuffer<decoding> parameters;

StructuredBuffer<uint> words;
RWStructuredBuffer<uint2> results;

uint2 decode(tensor source, dtype loader, uint index) {
    switch (loader) {
    case dtype.boolean:
        return uint2(load_boolean(words, source, index) ? 1u : 0u, 0u);
    case dtype.uint8:
        return uint2(load_uint8(words, source, index), 0u);
    case dtype.int8:
        return uint2(asuint(load_int8(words, source, index)), 0u);
    case dtype.float8_e5m2:
        return uint2(asuint(load_float8_e5m2(words, source, index)), 0u);
    case dtype.float8_e4m3:
        return uint2(asuint(load_float8_e4m3(words, source, index)), 0u);
    case dtype.float8_e4m3fnuz:
        return uint2(asuint(load_float8_e4m3fnuz(words, source, index)), 0u);
    case dtype.float8_e5m2fnuz:
        return uint2(asuint(load_float8_e5m2fnuz(words, source, index)), 0u);
    case dtype.int16:
        return uint2(asuint(load_int16(words, source, index)), 0u);
    case dtype.uint16:
        return uint2(load_uint16(words, source, index), 0u);
    case dtype.float16:
        return uint2(asuint(load_float16(words, source, index)), 0u);
    case dtype.bfloat16:
        return uint2(asuint(load_bfloat16(words, source, index)), 0u);
    case dtype.int32:
        return uint2(asuint(load_int32(words, source, index)), 0u);
    case dtype.uint32:
        return uint2(load_uint32(words, source, index), 0u);
    case dtype.float32:
        return uint2(asuint(load_float32(words, source, index)), 0u);
    case dtype.complex64:
        return asuint(load_complex64(words, source, index));
    case dtype.float64:
        return load_float64(words, source, index);
    case dtype.int64:
        return load_int64(words, source, index);
    case dtype.uint64:
        return load_uint64(words, source, index);
    }

    return uint2(0u, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void bits(uint3 thread : SV_DispatchThreadID) {
    if (thread.x < elements(parameters.source)) {
        results[thread.x] = decode(parameters.source, parameters.loader, thread.x);
    }
}
