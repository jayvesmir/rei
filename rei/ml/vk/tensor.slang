module tensor;

public static const uint tensor_max_rank = 8;

public struct tensor {
    public uint offset;
    public uint rank;
    public uint extents[tensor_max_rank];
}

public uint elements(tensor source) {
    uint count = 1u;
    for (uint axis = 0u; axis < source.rank; axis++) {
        count *= source.extents[axis];
    }
    return count;
}

public uint flat(tensor source, uint2 index) {
    return (index.x * source.extents[1]) + index.y;
}

public uint flat(tensor source, uint3 index) {
    return (flat(source, index.xy) * source.extents[2]) + index.z;
}

public uint flat(tensor source, uint4 index) {
    return (flat(source, index.xyz) * source.extents[3]) + index.w;
}

public uint flat(tensor source, uint index[tensor_max_rank]) {
    uint position = 0u;
    for (uint axis = 0u; axis < source.rank; axis++) {
        position = (position * source.extents[axis]) + index[axis];
    }
    return position;
}

uint lane8(StructuredBuffer<uint> words, tensor source, uint index) {
    return (words[source.offset + (index / 4u)] >> ((index % 4u) * 8u)) & 0xFFu;
}

uint lane16(StructuredBuffer<uint> words, tensor source, uint index) {
    return (words[source.offset + (index / 2u)] >> ((index % 2u) * 16u)) & 0xFFFFu;
}

float minifloat(uint bits, uint exponent_bits, uint mantissa_bits, uint bias) {
    const uint sign = (bits >> (exponent_bits + mantissa_bits)) << 31u;
    const uint exponent = (bits >> mantissa_bits) & ((1u << exponent_bits) - 1u);
    const uint mantissa = bits & ((1u << mantissa_bits) - 1u);
    if (exponent == 0u) {
        const float unit = asfloat((128u - bias - mantissa_bits) << 23u);
        return asfloat(asuint(float(mantissa) * unit) | sign);
    }

    return asfloat(sign | ((exponent + 127u - bias) << 23u) | (mantissa << (23u - mantissa_bits)));
}

public bool load_boolean(StructuredBuffer<uint> words, tensor source, uint index) {
    return lane8(words, source, index) != 0u;
}

public uint load_uint8(StructuredBuffer<uint> words, tensor source, uint index) {
    return lane8(words, source, index);
}

public int load_int8(StructuredBuffer<uint> words, tensor source, uint index) {
    return asint(lane8(words, source, index) << 24u) >> 24u;
}

public float load_float8_e5m2(StructuredBuffer<uint> words, tensor source, uint index) {
    const uint bits = lane8(words, source, index);
    if ((bits & 0x7Cu) == 0x7Cu) {
        return asfloat(((bits & 0x80u) << 24u) | 0x7F800000u | ((bits & 0x3u) << 21u));
    }

    return minifloat(bits, 5u, 2u, 15u);
}

public float load_float8_e4m3(StructuredBuffer<uint> words, tensor source, uint index) {
    const uint bits = lane8(words, source, index);
    if ((bits & 0x7Fu) == 0x7Fu) {
        return asfloat(((bits & 0x80u) << 24u) | 0x7FC00000u);
    }

    return minifloat(bits, 4u, 3u, 7u);
}

public float load_float8_e4m3fnuz(StructuredBuffer<uint> words, tensor source, uint index) {
    const uint bits = lane8(words, source, index);
    if (bits == 0x80u) {
        return asfloat(0x7FC00000u);
    }

    return minifloat(bits, 4u, 3u, 8u);
}

public float load_float8_e5m2fnuz(StructuredBuffer<uint> words, tensor source, uint index) {
    const uint bits = lane8(words, source, index);
    if (bits == 0x80u) {
        return asfloat(0x7FC00000u);
    }

    return minifloat(bits, 5u, 2u, 16u);
}

public int load_int16(StructuredBuffer<uint> words, tensor source, uint index) {
    return asint(lane16(words, source, index) << 16u) >> 16u;
}

public uint load_uint16(StructuredBuffer<uint> words, tensor source, uint index) {
    return lane16(words, source, index);
}

public float load_float16(StructuredBuffer<uint> words, tensor source, uint index) {
    const uint bits = lane16(words, source, index);
    if ((bits & 0x7C00u) == 0x7C00u) {
        return asfloat(((bits & 0x8000u) << 16u) | 0x7F800000u | ((bits & 0x3FFu) << 13u));
    }

    return minifloat(bits, 5u, 10u, 15u);
}

public float load_bfloat16(StructuredBuffer<uint> words, tensor source, uint index) {
    return asfloat(lane16(words, source, index) << 16u);
}

public int load_int32(StructuredBuffer<uint> words, tensor source, uint index) {
    return asint(load_uint32(words, source, index));
}

public uint load_uint32(StructuredBuffer<uint> words, tensor source, uint index) {
    return words[source.offset + index];
}

public float load_float32(StructuredBuffer<uint> words, tensor source, uint index) {
    return asfloat(load_uint32(words, source, index));
}

public float2 load_complex64(StructuredBuffer<uint> words, tensor source, uint index) {
    return asfloat(load_uint64(words, source, index));
}

public uint2 load_float64(StructuredBuffer<uint> words, tensor source, uint index) {
    return load_uint64(words, source, index);
}

public uint2 load_int64(StructuredBuffer<uint> words, tensor source, uint index) {
    return load_uint64(words, source, index);
}

public uint2 load_uint64(StructuredBuffer<uint> words, tensor source, uint index) {
    const uint first = source.offset + (index * 2u);
    return uint2(words[first], words[first + 1u]);
}

public T load<T>(StructuredBuffer<T> values, tensor source, uint index) {
    return values[(source.offset * 4u / sizeof(T)) + index];
}
