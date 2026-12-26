import rei.ml.backend.gpu.kernels.element;
import rei.ml.backend.gpu.kernels.records;

enum ordering : uint {
    of_unsigned,
    of_signed,
    of_floats,
}

[vk::constant_id(0)] const uint rank = 1u;
[vk::constant_id(1)] const uint order = 0u;
[vk::constant_id(2)] const uint sign_bit = 0x80000000u;
[vk::constant_id(3)] const uint infinity = 0x7F800000u;
[vk::constant_id(4)] const bool is_wide = false;

struct sizes {
    uint count;
    uint row;
    uint length;
    uint stride;
    uint extents[max_rank];
    placement source;
    placement records;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<WORD> source;
RWStructuredBuffer<uint> result;

static const uint most = 16u;

record record_of(uint high, uint low, uint place) {
    const uint size = high & (sign_bit - 1u);
    record made = { high, low, place };
    switch (ordering(order)) {
    case ordering.of_signed:
        made.high = high ^ sign_bit;
        break;
    case ordering.of_floats:
        if (size > infinity || (size == infinity && low != 0u)) {
            made.high = 0xFFFFFFFFu;
            made.low = 0xFFFFFFFFu;
        } else if ((high & sign_bit) != 0u && (size | low) != 0u) {
            made.high = sign_bit - 1u - size;
            made.low = is_wide ? ~low : 0u;
        } else {
            made.high = size | sign_bit;
        }
        break;
    default:
        break;
    }
    return made;
}

record record_at(uint at, uint place) {
#if defined(WIDE)
    const uint2 word = source[at];
    return record_of(word.y, word.x, place);
#else
    return record_of(uint(source[at]), 0u, place);
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sort(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.source, pushed.records);
    const uint begin = at.second - at.second / pushed.length * pushed.length;
    const uint held = min(most, pushed.length - begin);
    record taken[most];
    [unroll]
    for (uint i = 0u; i < most; i++) {
        taken[i] = record_at(at.first + min(i, held - 1u) * pushed.stride, begin + i);
    }
    [unroll]
    for (uint i = 0u; i < most; i++) {
        uint before = 0u;
        [unroll]
        for (uint j = 0u; j < most; j++) {
            const bool is_first = j < i ? !taken[i].goes_before(taken[j]) : taken[j].goes_before(taken[i]);
            before += j < held && is_first ? 1u : 0u;
        }
        if (i < held) {
            store(result, at.second + before, taken[i], is_wide);
        }
    }
}
