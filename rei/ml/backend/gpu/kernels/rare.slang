module rare;

static const float infinite = asfloat(0x7F800000u);
static const float no_number = asfloat(0x7FC00000u);

bool is_no_number(float x) {
    return (asuint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

bool is_below_zero(float x) {
    return (asuint(x) >> 31u) != 0u;
}

// Sums that have to stay as they are written are precise: Mesa's KosmicKrisp regroups every other one.

// The parts of pi and the polynomial are those of Sin and Cos in Highway (hwy/contrib/math/math-inl.h).
public float wave_of(float x, bool is_cosine) {
    const float size = abs(x);
    if (!(size < 39000.0)) {
        return size < infinite ? (is_cosine ? cos(x) : sin(x)) : no_number;
    }

    const float turns = size * 0.31830988618379067153;
    const uint quarters = is_cosine ? 2u * uint(turns) + 1u : 2u * uint(turns + 0.5);
    const float parts = float(quarters);
    precise const float rest = ((size - parts * 1.5703125) - parts * 0.00048351287841796875) -
                               parts * 3.13855707645416259765e-7 - parts * 6.077100628276710381e-11;

    precise const float square = rest * rest;
    precise float series = -1.981069071916863322258e-4 + square * 2.6083159809786593541503e-6;
    series = 8.33307858556509017944336e-3 + square * series;
    series = -1.66666597127914428710938e-1 + square * series;
    precise const float wave = rest + rest * (square * series);
    const bool is_turned = ((quarters & 2u) != 0u) != (is_cosine || is_below_zero(x));
    return is_turned ? -wave : wave;
}

public float error_function_of(float x) {
    if (is_no_number(x)) {
        return no_number;
    }

    const float size = abs(x);
    if (size < 1.0) {
        precise const float square = x * x;
        precise float series = -8.01019254e-4 + square * 7.85385782e-5;
        series = 5.18832775e-3 + square * series;
        series = -2.6853811e-2 + square * series;
        series = 1.12835854e-1 + square * series;
        series = -3.7612626e-1 + square * series;
        series = 1.28379166e-1 + square * series;
        precise const float found = x + x * series;
        return found;
    }

    const float held = min(size, 4.0);
    precise float power = -4.41336364e-4 + held * 2.16868502e-5;
    power = 4.20456193e-3 + held * power;
    power = -2.52082571e-2 + held * power;
    power = 1.08418576e-1 + held * power;
    power = 6.33219898e-1 + held * power;
    power = 1.12957847 + held * power;
    power = -1.88040227e-4 + held * power;
    const float found = 1.0 - exp(-power);
    return is_below_zero(x) ? -found : found;
}

// logarithm and power_of_two are adapted from e_powf.c of fdlibm, converted to float by Ian Lance Taylor,
// Cygnus Support, ian@cygnus.com.
//
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business. Permission to use, copy, modify, and distribute
// this software is freely granted, provided that this notice is preserved.
struct split {
    float high;
    float low;
}

float high_of(float x) {
    return asfloat(asuint(x) & 0xFFFFF000u);
}

split logarithm(float x) {
    const bool is_subnormal = x < 1.17549435e-38;
    const uint bits = asuint(is_subnormal ? x * 16777216.0 : x);
    const uint digits = bits & 0x007FFFFFu;
    const bool is_small = digits <= 0x1CC471u;
    const bool is_large = digits >= 0x5DB3D7u;
    const bool is_between = !is_small && !is_large;
    const float whole = float(int(bits >> 23u) - (is_subnormal ? 151 : 127) + (is_large ? 1 : 0));
    const float part = asfloat(digits | (is_large ? 0x3F000000u : 0x3F800000u));
    const float middle = is_between ? 1.5 : 1.0;

    precise const float above = part - middle;
    precise const float inverse = 1.0 / (part + middle);
    precise const float ratio = above * inverse;
    const float ratio_high = high_of(ratio);
    const uint sum_bits = ((asuint(part) >> 1u) & 0xFFFFF000u) | 0x20000000u;
    const float sum_high = asfloat(sum_bits + 0x00400000u + (is_between ? 0x00200000u : 0u));
    precise const float sum_low = part - (sum_high - middle);
    precise const float ratio_low = inverse * ((above - ratio_high * sum_high) - ratio_high * sum_low);

    precise const float square = ratio * ratio;
    precise float series = 2.3066075146e-01 + square * 2.0697501302e-01;
    series = 2.7272811532e-01 + square * series;
    series = 3.3333334327e-01 + square * series;
    series = 4.2857143283e-01 + square * series;
    series = 6.0000002384e-01 + square * series;
    precise const float rest = square * square * series + ratio_low * (ratio_high + ratio);
    precise const float square_high = ratio_high * ratio_high;
    precise const float factor_high = high_of(3.0 + square_high + rest);
    precise const float factor_low = rest - ((factor_high - 3.0) - square_high);

    precise const float first = ratio_high * factor_high;
    precise const float second = ratio_low * factor_high + factor_low * ratio;
    precise const float sum = high_of(first + second);
    precise const float scaled = 9.6191406250e-01 * sum;
    precise const float lost = -1.1736857402e-04 * sum + (second - (sum - first)) * 9.6179670095e-01 +
                       (is_between ? 1.56322085e-06 : 0.0);
    const float offset = is_between ? 5.84960938e-01 : 0.0;

    precise const float high = high_of(((scaled + lost) + offset) + whole);
    precise const float low = lost - (((high - whole) - offset) - scaled);
    const split made = { high, low };
    return made;
}

float power_of_two(float high, float low) {
    const float whole = floor(high + low + 0.5);
    precise const float left = high - whole;
    const float sum = asfloat(asuint(left + low) & 0xFFFF8000u);
    precise const float first = sum * 6.93145752e-01;
    precise const float second = (low - (sum - left)) * 6.9314718246e-01 + sum * 1.42860654e-06;
    precise const float x = first + second;
    precise const float lost = second - (x - first);

    precise const float square = x * x;
    precise float series = -1.6533901999e-06 + square * 4.1381369442e-08;
    series = 6.6137559770e-05 + square * series;
    series = -2.7777778450e-03 + square * series;
    series = 1.6666667163e-01 + square * series;
    precise const float reduced = x - square * series;
    precise const float found = 1.0 - (((x * reduced) / (reduced - 2.0) - (lost + x * lost)) - x);

    const int half = int(whole) / 2;
    return found * asfloat(uint(half + 127) << 23u) * asfloat(uint(int(whole) - half + 127) << 23u);
}

float power_of_a_size(float size, float exponent) {
    const split taken = logarithm(size);
    precise const float estimate = exponent * taken.high;
    if (abs(estimate) >= 160.0) {
        return estimate > 0.0 ? infinite : 0.0;
    }

    const float exponent_high = high_of(exponent);
    precise const float high = exponent_high * taken.high;
    precise const float low = (exponent - exponent_high) * taken.high + exponent * taken.low;
    return power_of_two(high, low);
}

public float power_of(float base, float exponent) {
    if (exponent == 0.0 || base == 1.0) {
        return 1.0;
    }

    const float size = abs(base);
    const float span = abs(exponent);
    const bool is_whole = floor(span) == span;
    if (is_no_number(base) || is_no_number(exponent) || (base < 0.0 && size < infinite && !is_whole)) {
        return no_number;
    }

    float found;
    if (size == 0.0 || size == infinite) {
        found = (size == 0.0) == (exponent > 0.0) ? 0.0 : infinite;
    } else if (span == infinite) {
        found = size == 1.0 ? 1.0 : ((size > 1.0) == (exponent > 0.0) ? infinite : 0.0);
    } else {
        found = power_of_a_size(size, exponent);
    }

    const bool is_odd = is_whole && span < 16777216.0 && (uint(span) & 1u) != 0u;
    return is_below_zero(base) && is_odd ? -found : found;
}
