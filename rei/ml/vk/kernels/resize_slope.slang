import rei.ml.vk.kernels.element;
import rei.ml.vk.kernels.pictures;

[vk::constant_id(0)] const bool down = false;
[vk::constant_id(1)] const uint pack = 1u;
[vk::constant_id(2)] const uint reach = 1024u;

struct sizes {
    uint count;
    uint row;
    uint planes;
    uint channels;
    uint height;
    uint width;
    uint pieces;
    uint offset;
    uint batch;
    uint channel;
    uint rows;
    uint columns;
    uint stride;
    uint readers;
    uint size;
    float ratio;
    float inverse;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> source;
RWStructuredBuffer<kind.value> result;

static const uint most = 8u;

[shader("compute")]
[numthreads(64, 1, 1)]
void resize_slope(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const uint line = index / pushed.pieces;
    const uint layer = line / pushed.height;
    const uint turn = layer / pushed.planes;
    const uint plane = layer - turn * pushed.planes;
    const uint batch = plane / pushed.channels;
    const uint channel = plane - batch * pushed.channels;
    const uint row = line - layer * pushed.height;
    const uint first = (index - line * pushed.pieces) * pack;
    const uint pixel = down ? row : first;
    const uint from = pushed.offset + batch * pushed.batch + channel * pushed.channel + row * pushed.rows;

    kind.value totals[most];
    [unroll]
    for (uint i = 0u; i < pack; i++) {
        totals[i] = kind.value(0.0);
    }

    const float before = (float(pixel) - 0.5) * pushed.inverse - 1.5;
    const uint begin = uint(max(before, 0.0)) + turn * reach;
    const uint end = min(begin + reach, pushed.readers);
    for (uint i = begin; i < end; i++) {
        const place at = place_of(position_of(i, pushed.size, pushed.ratio), pushed.size - 2u);
        if (at.corner > pixel) {
            break;
        }
        if (at.corner + 1u < pixel) {
            continue;
        }

        const kind.value part = kind.value(at.part);
        const kind.value weight = at.corner == pixel ? kind.value(1.0) - part : part;
        [unroll]
        for (uint j = 0u; j < pack; j++) {
            const uint column = min(first + j, pushed.width - 1u) * pushed.columns;
            totals[j] += kind.widen(source[from + i * pushed.stride + column]) * weight;
        }
    }

    [unroll]
    for (uint i = 0u; i < pack; i++) {
        result[line * pushed.width + min(first + i, pushed.width - 1u)] = totals[i];
    }
}
