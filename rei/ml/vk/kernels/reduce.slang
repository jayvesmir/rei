import rei.ml.vk.kernels.element;

enum operation : uint {
    sum,
    max,
}

[vk::constant_id(0)] const uint chosen = 0u;
[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const uint most = 128u;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement source;
    placement piece;
    uint folded;
    uint pieces;
    uint stride;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

struct exponent_of_float32 : element {
    typealias stored = uint;
    typealias value = uint;
    static uint widen(uint source) { return (source >> 23u) & 0xFFu; }
    static uint narrow(uint source) { return source; }
}

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> source;
RWStructuredBuffer<kind.value> result;

static const uint burst = 8u;

T join<T : __BuiltinArithmeticType>(T left, T right) {
    return operation(chosen) == operation.sum ? left + right : max(left, right);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reduce(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.source, pushed.piece);
    kind.value total = kind.widen(source[at.first]);
    const uint joins = min((pushed.folded - 1u - at.second) / pushed.pieces, most - 1u);
    const uint step = pushed.pieces * pushed.stride;
    for (uint first = 1u; first <= joins; first += burst) {
        kind.value found[burst];
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            found[i] = kind.widen(source[at.first + (min(first + i, joins) * step)]);
        }
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            total = first + i <= joins ? join(total, found[i]) : total;
        }
    }
    result[index] = total;
}
