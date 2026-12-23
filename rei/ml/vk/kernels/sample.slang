import rei.ml.vk.kernels.element;
import rei.ml.vk.kernels.pictures;

[vk::constant_id(0)] const uint depth = 1u;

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
    const place wide = place_within(positions[at], pushed.source_width);
    const place high = place_within(positions[at + by.channel], pushed.source_height);
    const bool has_right = wide.corner + 1u < pushed.source_width;
    const bool has_lower = high.corner + 1u < pushed.source_height;

    const operand from = pushed.source;
    const uint start = from.offset + batch * from.batch + channel * from.channel;
#if defined(SCATTER)
    const uint side = pushed.source_width;
    const uint plane = pushed.source_height * side;
    const uint corner = (batch * pushed.channels + channel) * plane + high.corner * side + wide.corner;
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        if (channel + i < pushed.channels) {
            const float slope = kind.widen(source[start + i * from.channel + row * from.row + column * from.column]);
            const float above = slope * (1.0 - high.part);
            const float below = slope * high.part;
            const uint onto = corner + i * plane;
            InterlockedAdd(result[onto], above * (1.0 - wide.part));
            if (has_right) {
                InterlockedAdd(result[onto + 1u], above * wide.part);
            }
            if (has_lower) {
                InterlockedAdd(result[onto + side], below * (1.0 - wide.part));
            }
            if (has_right && has_lower) {
                InterlockedAdd(result[onto + side + 1u], below * wide.part);
            }
        }
    }
#else
    const uint corner = start + high.corner * from.row + wide.corner * from.column;
    const uint right = has_right ? from.column : 0u;
    const uint lower = has_lower ? from.row : 0u;
    const uint last = pushed.channels - 1u - channel;
    kind.value values[most];
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        const uint first = corner + min(i, last) * from.channel;
        const kind.value none = kind.value(0.0);
        const kind.value beside = has_right ? kind.widen(source[first + right]) : none;
        const kind.value under = has_lower ? kind.widen(source[first + lower]) : none;
        const kind.value across = has_right && has_lower ? kind.widen(source[first + lower + right]) : none;
        values[i] = mix(mix(kind.widen(source[first]), beside, wide.part), mix(under, across, wide.part), high.part);
    }

    const uint plane = pushed.height * pushed.width;
    const uint onto = (batch * pushed.channels + channel) * plane + row * pushed.width + column;
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        result[onto + min(i, last) * plane] = kind.narrow(values[i]);
    }
#endif
}
