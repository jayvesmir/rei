import rei.ml.backend.gpu.kernels.records;

[vk::constant_id(0)] const bool is_wide = false;

struct sizes {
    uint count;
    uint row;
    uint length;
    uint pieces;
    uint run;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<uint> source;
RWStructuredBuffer<uint> result;

static const uint most = 16u;

[shader("compute")]
[numthreads(64, 1, 1)]
void merge(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const uint line = index / pushed.pieces;
    const uint begin = (index - line * pushed.pieces) * most;
    const uint first = begin / (2u * pushed.run) * (2u * pushed.run);
    const uint middle = min(first + pushed.run, pushed.length);
    const uint end = min(middle + pushed.run, pushed.length);
    const uint before = begin - first;
    const uint base = line * pushed.length;

    uint from_left = before - min(before, end - middle);
    uint most_left = min(before, middle - first);
    while (from_left < most_left) {
        const uint tried = (from_left + most_left) / 2u;
        const record left = load(source, base + first + tried, is_wide);
        const record right = load(source, base + middle + before - 1u - tried, is_wide);
        if (right.goes_before(left)) {
            most_left = tried;
        } else {
            from_left = tried + 1u;
        }
    }

    uint at_left = first + from_left;
    uint at_right = middle + before - from_left;
    const uint last = pushed.length - 1u;
    record left = load(source, base + min(at_left, last), is_wide);
    record right = load(source, base + min(at_right, last), is_wide);
    const uint made = min(most, pushed.length - begin);
    for (uint i = 0u; i < made; i++) {
        if (at_right >= end || (at_left < middle && !right.goes_before(left))) {
            store(result, base + begin + i, left, is_wide);
            at_left++;
            left = load(source, base + min(at_left, last), is_wide);
        } else {
            store(result, base + begin + i, right, is_wide);
            at_right++;
            right = load(source, base + min(at_right, last), is_wide);
        }
    }
}
