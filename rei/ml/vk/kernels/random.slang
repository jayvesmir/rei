enum distribution : uint {
    uniform,
    normal,
}

[vk::constant_id(0)] const uint chosen = 0u;
[vk::constant_id(1)] const uint digits = 24u;

struct sizes {
    uint count;
    uint row;
    uint key[2];
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

RWStructuredBuffer<float> result;

static const uint words_of_a_block = 2u;
static const uint rounds = 20u;
static const uint rotations[8] = { 13u, 15u, 26u, 6u, 17u, 29u, 16u, 24u };

static const uint terms = 8u;
static const float logarithm[terms] = {
    1.16992474, -0.416255981, 0.191343963, -0.0976869836, 0.0522617064, -0.0291830543, 0.0204903465, -0.0123706432,
};
static const float centre[terms] = {
    2.21791959, 0.23928301, -0.00346882478, -0.000480987743, 6.78254146e-05, -2.05909487e-06, -3.91131238e-07, 3.81981309e-08,
};
static const float tail[terms] = {
    5.03539705, 0.132769704, -0.00163078925, 3.89628258e-05, -1.22604422e-06, 4.396097e-08, -5.57591695e-10, -2.937596e-11,
};

// Threefry 2x32 with 20 rounds, by J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw ("Parallel
// random numbers: as easy as 1, 2, 3", 2011), adapted from Random123's threefry2x32
// (https://github.com/DEShawResearch/random123, Copyright 2010-2011, D. E. Shaw Research,
// 3-clause BSD license).
uint2 threefry(uint block) {
    const uint keys[3] = { pushed.key[0], pushed.key[1], 0x1BD11BDAu ^ pushed.key[0] ^ pushed.key[1] };
    uint left = block + keys[0];
    uint right = keys[1];
    [ForceUnroll]
    for (uint round = 0u; round < rounds; round++) {
        const uint turn = rotations[round % 8u];
        left += right;
        right = ((right << turn) | (right >> (32u - turn))) ^ left;
        if (round % 4u == 3u) {
            const uint added = round / 4u + 1u;
            left += keys[added % 3u];
            right += keys[(added + 1u) % 3u] + added;
        }
    }
    return uint2(left, right);
}

float horner(float at, float factors[terms]) {
    float total = factors[terms - 1u];
    [ForceUnroll]
    for (uint i = terms - 1u; i > 0u; i--) {
        precise float product = total * at;
        precise float next = product + factors[i - 1u];
        total = next;
    }
    return total;
}

// The inverse of the normal distribution by the method of M. Giles, "Approximating the erfinv function"
// (GPU Computing Gems Jade Edition, 2011, https://people.maths.ox.ac.uk/gilesm/codes/erfinv), with
// polynomials fitted for rei.
float normal_number(uint word) {
    const uint twice = (word << 1u) | 1u;
    precise float share = float(twice) * 0x1p-32;
    precise float apart = float(~twice) * 0x1p-32;
    precise float below = share * (2.0 - share);
    const uint bits = asuint(below);
    const float exponent = float(int(bits >> 23u) - 127);
    const float part = asfloat((bits & 0x7FFFFFu) | 0x3F800000u);
    precise float fraction = (part - 1.0) * horner(part - 1.5, logarithm);
    precise float depth = -(exponent + fraction);
    precise float size = apart * (depth < 8.0 ? horner(depth - 4.0, centre) : horner(depth - 20.0, tail));
    return asfloat(asuint(size) ^ (word & 0x80000000u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void random(uint3 thread : SV_DispatchThreadID) {
    const uint block = thread.y * pushed.row + thread.x;
    const uint2 words = threefry(block);
    [ForceUnroll]
    for (uint i = 0u; i < words_of_a_block; i++) {
        const uint index = block * words_of_a_block + i;
        if (index < pushed.count) {
            const float even = float(words[i] >> (32u - digits)) * asfloat((127u - digits) << 23u);
            result[index] = distribution(chosen) == distribution.uniform ? even : normal_number(words[i]);
        }
    }
}
