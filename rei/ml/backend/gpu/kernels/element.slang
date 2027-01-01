module element;

#if defined(RARE_FUNCTIONS)
import rei.ml.backend.gpu.kernels.rare;
#endif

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

public static const uint steps_of_a_part = 16u;

public T sum_as_written<T : __BuiltinArithmeticType>(T left, T right) {
    if (T is int || T is uint) {
        return left + right;
    }
    return spirv_asm {
        %sum:$$T = OpFAdd $left $right;
        OpDecorate %sum NoContraction;
        result:$$T = OpCopyObject %sum
    };
}

public enum unary_operation : uint {
    exp,
    log,
    sqrt,
    reciprocal,
    tanh,
    sigmoid,
    relu,
    leaky_relu,
    absolute,
    sin,
    cos,
    floor,
    round,
    erf,
}

public enum binary_operation : uint {
    add,
    subtract,
    multiply,
    divide,
    maximum,
    minimum,
    power,
}

public enum comparison_operation : uint {
    equal,
    not_equal,
    less,
    less_equal,
}

public enum rectifier : uint {
    none,
    relu,
    leaky_relu,
}

#if !defined(NO_FUNCTIONS)
T logistic<T : __BuiltinFloatingPointType>(T x) {
    const T decay = exp(-abs(x));
    return (x < T(0) ? decay : T(1)) / (T(1) + decay);
}

T hyperbolic_tangent<T : __BuiltinFloatingPointType>(T x) {
    const T square = x * x;
    T series = T(62.0 / 2835.0);
    series = T(17.0 / 315.0) - square * series;
    series = T(2.0 / 15.0) - square * series;
    series = T(1.0 / 3.0) - square * series;
    return abs(x) < T(0.25) ? x - x * square * series : tanh(x);
}
#endif

public T apply<T : __BuiltinFloatingPointType>(unary_operation operation, T x, T slope) {
    switch (operation) {
#if !defined(NO_FUNCTIONS)
    case unary_operation.exp:
        return exp(x);
    case unary_operation.log:
        return log(x);
    case unary_operation.tanh:
        return hyperbolic_tangent(x);
    case unary_operation.sigmoid:
        return logistic(x);
#endif
#if defined(RARE_FUNCTIONS)
    case unary_operation.sin:
        return __realCast<T>(wave_of(__realCast<float>(x), false));
    case unary_operation.cos:
        return __realCast<T>(wave_of(__realCast<float>(x), true));
    case unary_operation.floor:
        return floor(x);
    case unary_operation.round:
        return rint(x);
    case unary_operation.erf:
        return __realCast<T>(error_function_of(__realCast<float>(x)));
#endif
    case unary_operation.sqrt:
        return sqrt(x);
    case unary_operation.reciprocal:
        return T(1) / x;
    case unary_operation.relu:
        return x < T(0) ? T(0) : x;
    case unary_operation.leaky_relu:
        return x > T(0) ? x : x * slope;
    case unary_operation.absolute:
        return abs(x);
    default:
        return x;
    }
}

public T apply<T : __BuiltinArithmeticType>(binary_operation operation, T a, T b) {
    switch (operation) {
    case binary_operation.add:
        return a + b;
    case binary_operation.subtract:
        return a - b;
    case binary_operation.multiply:
        return a * b;
    case binary_operation.divide:
        return a / b;
#if defined(RARE_FUNCTIONS)
    case binary_operation.power:
        return reinterpret<T>(power_of(reinterpret<float>(a), reinterpret<float>(b)));
#endif
    case binary_operation.maximum:
        return max(a, b);
    default:
        return min(a, b);
    }
}

public bool holds<T : __BuiltinArithmeticType>(comparison_operation operation, T a, T b) {
    switch (operation) {
    case comparison_operation.equal:
        return a == b;
    case comparison_operation.not_equal:
        return a != b;
    case comparison_operation.less:
        return a < b;
    default:
        return a <= b;
    }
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
