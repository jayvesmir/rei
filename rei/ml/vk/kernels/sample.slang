import rei.ml.vk.kernels.element;

[vk::constant_id(0)] const uint depth = 1u;

struct operand {
    uint offset;
    uint batch;
    uint channel;
    uint row;
    uint column;
}

struct sizes {
    uint batches;
    uint channels;
    uint height;
    uint width;
    uint row;
    uint across;
    uint down;
    uint source_height;
    uint source_width;
    operand source;
    operand positions;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> source;
StructuredBuffer<float> positions;
RWStructuredBuffer<kind.stored> result;

static const uint lanes_across = 16u;
static const uint lanes_down = 4u;
static const uint most = 4u;

struct place {
    uint corner;
    float part;
}

place place_of(float at, uint size) {
    const float position = asfloat(clamp(asint(at), 0, asint(float(size - 1u))));
    const uint corner = min(uint(position), size - 2u);
    return { corner, position - float(corner) };
}

kind.value mix(kind.value left, kind.value right, float part) {
    const kind.value weight = kind.value(part);
    return left * (kind.value(1.0) - weight) + right * weight;
}

[shader("compute")]
[numthreads(lanes_across, lanes_down, 1)]
void sample(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    const uint order = group.y * pushed.row + group.x;
    const uint band = order / pushed.across;
    const uint layer = band / pushed.down;
    const uint blocks = (pushed.channels + depth - 1u) / depth;
    const uint batch = layer / blocks;
    const uint channel = (layer - batch * blocks) * depth;
    const uint row = (band - layer * pushed.down) * lanes_down + thread.y;
    const uint column = (order - band * pushed.across) * lanes_across + thread.x;
    if (batch >= pushed.batches || row >= pushed.height || column >= pushed.width) {
        return;
    }

    const operand by = pushed.positions;
    const uint at = by.offset + batch * by.batch + row * by.row + column * by.column;
    const place wide = place_of(positions[at], pushed.source_width);
    const place high = place_of(positions[at + by.channel], pushed.source_height);

    const operand from = pushed.source;
    const uint upper = from.offset + batch * from.batch + channel * from.channel + high.corner * from.row + wide.corner * from.column;
    const uint lower = upper + from.row;
    const uint last = pushed.channels - 1u - channel;
    kind.value values[most];
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        const uint deep = min(i, last) * from.channel;
        const kind.value above = mix(kind.widen(source[upper + deep]), kind.widen(source[upper + deep + from.column]), wide.part);
        const kind.value below = mix(kind.widen(source[lower + deep]), kind.widen(source[lower + deep + from.column]), wide.part);
        values[i] = mix(above, below, high.part);
    }

    const uint plane = pushed.height * pushed.width;
    const uint start = (batch * pushed.channels + channel) * plane + row * pushed.width + column;
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        result[start + min(i, last) * plane] = kind.narrow(values[i]);
    }
}
