module element;

public interface element {
    public associatedtype stored;
    public associatedtype value : __BuiltinArithmeticType;
    public static value widen(stored source);
    public static stored narrow(value source);
}

public struct plain<T : __BuiltinArithmeticType> : element {
    public typealias stored = T;
    public typealias value = T;
    public static T widen(T source) { return source; }
    public static T narrow(T source) { return source; }
}

public struct bfloat16_bits : element {
    public typealias stored = uint16_t;
    public typealias value = float;
    public static float widen(uint16_t source) { return asfloat(uint(source) << 16u); }
    public static uint16_t narrow(float source) {
        const uint bits = asuint(source);
        const uint rounded = (bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u;
        return uint16_t((bits & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC0u : rounded);
    }
}

public struct float16_bits : element {
    public typealias stored = uint16_t;
    public typealias value = float;
    public static float widen(uint16_t source) {
        const uint word = source;
        const float2 both = spirv_asm {
            result:$$float2 = OpExtInst glsl450 UnpackHalf2x16 $word
        };
        return both.x;
    }
    public static uint16_t narrow(float source) {
        const uint bits = asuint(source);
        const uint sign = (bits >> 16u) & 0x8000u;
        const uint magnitude = bits & 0x7FFFFFFFu;
        if (magnitude > 0x7F800000u) {
            return uint16_t(0x7E00u);
        }
        if (magnitude >= 0x47800000u) {
            return uint16_t(sign | 0x7C00u);
        }
        const uint exponent = magnitude >> 23u;
        const bool is_normal = exponent > 112u;
        const uint digits = is_normal ? magnitude - (112u << 23u) : (magnitude & 0x7FFFFFu) | 0x800000u;
        const uint dropped = is_normal ? 13u : min(126u - exponent, 25u);
        const uint kept = digits >> dropped;
        const uint half_way = 1u << (dropped - 1u);
        return uint16_t(sign | ((digits + half_way - 1u + (kept & 1u)) >> dropped));
    }
}

public struct float16_nearest : element {
    public typealias stored = half;
    public typealias value = float;
    public static float widen(half source) { return float(source); }
    public static half narrow(float source) {
        return spirv_asm {
            %rounded:$$half = OpFConvert $source;
            OpDecorate %rounded FPRoundingMode 0;
            result:$$half = OpCopyObject %rounded
        };
    }
}

public struct float64_bits : element {
    public typealias stored = uint2;
    public typealias value = float;
    public static float widen(uint2 source) {
        const uint sign = source.y & 0x80000000u;
        const uint exponent = (source.y >> 20u) & 0x7FFu;
        const uint high = source.y & 0xFFFFFu;
        if (exponent == 0x7FFu) {
            return asfloat(sign | 0x7F800000u | ((high | source.x) != 0u ? 0x400000u : 0u));
        }
        const uint kept = (high << 3u) | (source.x >> 29u);
        const uint rest = source.x & 0x1FFFFFFFu;
        const uint up = (rest > 0x10000000u || (rest == 0x10000000u && (kept & 1u) != 0u)) ? 1u : 0u;
        const int biased = int(exponent) - 1023 + 127;
        if (biased <= 0) {
            return asfloat(sign);
        }
        if (biased >= 255) {
            return asfloat(sign | 0x7F800000u);
        }
        return asfloat(sign | ((uint(biased) << 23u) + kept + up));
    }
    public static uint2 narrow(float source) {
        const uint bits = asuint(source);
        const uint sign = bits & 0x80000000u;
        const uint exponent = (bits >> 23u) & 0xFFu;
        const uint mantissa = bits & 0x7FFFFFu;
        if (exponent == 0u) {
            return uint2(0u, sign);
        }
        const uint wide = exponent == 0xFFu ? 0x7FFu : exponent - 127u + 1023u;
        return uint2(mantissa << 29u, sign | (wide << 20u) | (mantissa >> 3u));
    }
}

public struct widened<S : __BuiltinIntegerType, T : __BuiltinIntegerType> : element {
    public typealias stored = S;
    public typealias value = T;
    public static T widen(S source) { return __intCast<T>(source); }
    public static S narrow(T source) { return __intCast<S>(source); }
}

public static const uint max_rank = 8u;

public struct placement {
    public uint offset;
    public uint strides[max_rank];
}

public struct pair {
    public uint first;
    public uint second;
}

public pair place(uint index, uint rank, uint extents[max_rank], placement first, placement second) {
    pair at = { first.offset, second.offset };
    uint rest = index;
    for (uint axis = rank - 1u; axis > 0u; axis--) {
        const uint outer = rest / extents[axis];
        const uint here = rest - outer * extents[axis];
        at.first += here * first.strides[axis];
        at.second += here * second.strides[axis];
        rest = outer;
    }
    at.first += rest * first.strides[0];
    at.second += rest * second.strides[0];
    return at;
}
