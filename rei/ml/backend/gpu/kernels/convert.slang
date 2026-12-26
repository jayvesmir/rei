import rei.ml.backend.gpu.kernels.element;

enum encoding : uint {
    boolean,
    unsigned_integer,
    signed_integer,
    ieee,
    finite,
    finite_unsigned_zero,
}

[vk::constant_id(0)] const uint from_encoding = 1u;
[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const uint from_bits = 32u;
[vk::constant_id(3)] const uint from_exponent_bits = 0u;
[vk::constant_id(4)] const uint to_encoding = 1u;
[vk::constant_id(5)] const uint to_bits = 32u;
[vk::constant_id(6)] const uint to_exponent_bits = 0u;
[vk::constant_id(7)] const uint scales = 0u;
[vk::constant_id(8)] const uint top = 0u;
[vk::constant_id(9)] const int way = 1;
[vk::constant_id(10)] const bool hides_nan = false;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement source;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

interface target {
    static This cut(uint2 bits);
}

extension uint8_t : target {
    static uint8_t cut(uint2 bits) {
        return uint8_t(bits.x);
    }
}

extension uint16_t : target {
    static uint16_t cut(uint2 bits) {
        return uint16_t(bits.x);
    }
}

extension uint : target {
    static uint cut(uint2 bits) {
        return bits.x;
    }
}

extension uint2 : target {
    static uint2 cut(uint2 bits) {
        return bits;
    }
}

StructuredBuffer<uint> source;
StructuredBuffer<uint> first_exponent;
StructuredBuffer<uint> second_exponent;
RWStructuredBuffer<WORD> result;

static const uint2 one = uint2(1u, 0u);
static const int beyond_every_format = 4096;
static const uint of_no_number = 255u;

struct format {
    encoding kind;
    uint bits;
    uint exponent_bits;

    bool is_integer() {
        return exponent_bits == 0u;
    }

    uint mantissa_bits() {
        return bits - 1u - exponent_bits;
    }

    uint top_exponent() {
        return (1u << exponent_bits) - 1u;
    }

    int lowest_unit() {
        const int bias = (1 << (exponent_bits - 1u)) - (kind == encoding.finite_unsigned_zero ? 0 : 1);
        return 1 - bias - int(mantissa_bits());
    }
}

struct number {
    bool negative;
    bool is_nan;
    int unit;
    uint2 magnitude;
}

uint2 shifted_left(uint2 bits, uint count) {
    if (count >= 64u) {
        return uint2(0u, 0u);
    }
    if (count >= 32u) {
        return uint2(0u, bits.x << (count - 32u));
    }
    return uint2(bits.x << count, (bits.y << count) | ((bits.x >> 1u) >> (31u - count)));
}

uint2 shifted_right(uint2 bits, uint count) {
    if (count >= 64u) {
        return uint2(0u, 0u);
    }
    if (count >= 32u) {
        return uint2(bits.y >> (count - 32u), 0u);
    }
    return uint2((bits.x >> count) | ((bits.y << 1u) << (31u - count)), bits.y >> count);
}

uint2 low_bits(uint count) {
    return shifted_right(uint2(~0u, ~0u), 64u - count);
}

uint2 sum(uint2 left, uint2 right) {
    const uint low = left.x + right.x;
    return uint2(low, left.y + right.y + (low < left.x ? 1u : 0u));
}

uint2 negated(uint2 bits) {
    return sum(~bits, one);
}

bool is_zero(uint2 bits) {
    return (bits.x | bits.y) == 0u;
}

bool is_less(uint2 left, uint2 right) {
    return left.y < right.y || (left.y == right.y && left.x < right.x);
}

int highest_bit(uint2 bits) {
    return bits.y != 0u ? 32 + int(firstbithigh(bits.y)) : int(firstbithigh(bits.x));
}

uint2 rounded_right(uint2 bits, uint count) {
    const uint2 kept = shifted_right(bits, count);
    const uint2 rest = bits & low_bits(count);
    const uint2 half_way = shifted_left(one, count - 1u);
    const bool is_odd = (kept.x & 1u) != 0u;
    const bool up = is_less(half_way, rest) || (is_odd && all(rest == half_way));
    return up ? sum(kept, one) : kept;
}

uint2 load(uint index, uint bits) {
    if (bits == 64u) {
        return uint2(source[2u * index], source[(2u * index) + 1u]);
    }

    const uint per_word = 32u / bits;
    const uint shift = (index % per_word) * bits;
    return uint2(source[index / per_word] >> shift, 0u) & low_bits(bits);
}

number from_integer(uint2 bits, format from) {
    const bool is_negative = shifted_right(bits, from.bits - 1u).x != 0u;

    number value;
    value.negative = from.kind == encoding.signed_integer && is_negative;
    value.is_nan = false;
    value.unit = 0;
    value.magnitude = value.negative ? negated(bits) & low_bits(from.bits) : bits;
    if (from.kind == encoding.boolean) {
        value.magnitude = is_zero(bits) ? uint2(0u, 0u) : one;
    }
    return value;
}

number from_float(uint2 bits, format from) {
    const uint mantissa_bits = from.mantissa_bits();
    const uint2 mantissa = bits & low_bits(mantissa_bits);
    const uint exponent = shifted_right(bits, mantissa_bits).x & from.top_exponent();
    const bool is_top = exponent == from.top_exponent();
    const bool is_filled = all(mantissa == low_bits(mantissa_bits));

    number value;
    value.negative = shifted_right(bits, from.bits - 1u).x != 0u;
    value.is_nan = false;
    value.unit = from.lowest_unit() + int(max(exponent, 1u)) - 1;
    value.magnitude = exponent == 0u ? mantissa : mantissa | shifted_left(one, mantissa_bits);

    if (from.kind == encoding.ieee) {
        value.is_nan = is_top && !is_zero(mantissa);
        if (value.is_nan) {
            value.magnitude = shifted_left(mantissa, 64u - mantissa_bits);
        } else if (is_top) {
            value.unit = beyond_every_format;
        }
    } else {
        const bool is_negative_zero = value.negative && is_zero(value.magnitude);
        value.is_nan = from.kind == encoding.finite ? is_top && is_filled : is_negative_zero;
        if (value.is_nan) {
            value.negative = false;
            value.magnitude = uint2(0u, 0u);
        }
    }
    return value;
}

uint2 to_float(number value, format to) {
    const uint mantissa_bits = to.mantissa_bits();
    const uint2 sign = value.negative ? shifted_left(one, to.bits - 1u) : uint2(0u, 0u);
    const uint2 infinity = shifted_left(uint2(to.top_exponent(), 0u), mantissa_bits);
    const uint2 beyond = to.kind == encoding.finite ? low_bits(to.bits - 1u) : infinity;

    if (value.is_nan) {
        const uint2 payload = shifted_right(value.magnitude, 64u - mantissa_bits);
        return sign | beyond | (is_zero(payload) ? shifted_left(one, mantissa_bits - 1u) : payload);
    }
    if (is_zero(value.magnitude)) {
        return sign;
    }

    const int lowest = to.lowest_unit();
    const int unit = max(value.unit + highest_bit(value.magnitude) - int(mantissa_bits), lowest);
    const int dropped = unit - value.unit;
    const uint2 digits = dropped > 0 ? rounded_right(value.magnitude, uint(dropped))
                                     : shifted_left(value.magnitude, uint(-dropped));

    const uint steps = uint(unit - lowest);
    const uint2 field = sum(shifted_left(uint2(steps, 0u), mantissa_bits), digits);
    const bool is_finite = steps <= to.top_exponent() && is_less(field, beyond);
    return sign | (is_finite ? field : beyond);
}

uint2 wrapped(number value) {
    return value.negative ? negated(value.magnitude) : value.magnitude;
}

uint2 clamped(number value, format to) {
    const bool is_signed = to.kind == encoding.signed_integer;
    if (value.is_nan || (value.negative && !is_signed)) {
        return uint2(0u, 0u);
    }

    const bool is_scaled = scales > 0u;
    const uint2 largest = low_bits(is_signed ? to.bits - 1u : to.bits);
    const uint2 limit = value.negative && !is_scaled ? sum(largest, one) : largest;
    uint2 whole = shifted_left(value.magnitude, uint(value.unit));
    if (value.unit < 0) {
        const uint dropped = uint(-value.unit);
        whole = is_scaled ? rounded_right(value.magnitude, dropped) : shifted_right(value.magnitude, dropped);
    }
    const bool is_beyond = value.unit + highest_bit(value.magnitude) >= 64 || is_less(limit, whole);
    value.magnitude = is_beyond ? limit : whole;
    return wrapped(value);
}

number scaled(number value) {
    uint exponents = first_exponent[0];
    uint largest = first_exponent[0];
    if (scales == 2u) {
        exponents += second_exponent[0];
        largest = max(largest, second_exponent[0]);
    }

    value.unit += way * (int(scales * top) - int(exponents));
    value.is_nan = value.is_nan || ((way > 0 || hides_nan) && largest == of_no_number);
    return value;
}

uint2 converted(uint2 bits, format from, format to) {
    number value = from.is_integer() ? from_integer(bits, from) : from_float(bits, from);
    if (scales > 0u) {
        value = scaled(value);
    }
    if (!to.is_integer()) {
        return to_float(value, to);
    }
    return from.is_integer() ? wrapped(value) : clamped(value, to);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void convert(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const format from = { encoding(from_encoding), from_bits, from_exponent_bits };
    const format to = { encoding(to_encoding), to_bits, to_exponent_bits };
    const pair at = place(index, rank, pushed.extents, pushed.source, pushed.source);
    result[index] = WORD.cut(converted(load(at.first, from.bits), from, to));
}
