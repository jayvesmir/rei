import rei.ml.backend.gpu.kernels.element;
import rei.ml.backend.gpu.kernels.pictures;

[vk::constant_id(0)] const uint reach = 1024u;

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
    operand slopes;
    operand source;
    operand positions;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> slopes;
StructuredBuffer<kind.stored> source;
StructuredBuffer<float> positions;
RWStructuredBuffer<float> result;

static const uint threads_across = 16u;
static const uint threads_down = 4u;

[shader("compute")]
[numthreads(threads_across, threads_down, 1)]
void sample_positions(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    const uint order = group.y * pushed.row + group.x;
    const uint band = order / pushed.across;
    const uint layer = band / pushed.down;
    const uint turn = layer / pushed.batches;
    const uint batch = layer - turn * pushed.batches;
    const uint row = (band - layer * pushed.down) * threads_down + thread.y;
    const uint column = (order - band * pushed.across) * threads_across + thread.x;
    const uint begin = turn * reach;
    if (begin >= pushed.channels || row >= pushed.height || column >= pushed.width) {
        return;
    }

    const operand by = pushed.positions;
    const uint at = by.offset + batch * by.batch + row * by.row + column * by.column;
    const place wide = place_within(positions[at], pushed.source_width);
    const place high = place_within(positions[at + by.channel], pushed.source_height);
    const bool has_right = wide.corner + 1u < pushed.source_width;
    const bool has_lower = high.corner + 1u < pushed.source_height;

    const operand from = pushed.source;
    const operand of = pushed.slopes;
    const uint corner = from.offset + batch * from.batch + high.corner * from.row + wide.corner * from.column;
    const uint start = of.offset + batch * of.batch + row * of.row + column * of.column;
    const uint right = has_right ? from.column : 0u;
    const uint lower = has_lower ? from.row : 0u;
    const uint end = min(begin + reach, pushed.channels);
    kind.value across_total = kind.value(0.0);
    kind.value down_total = kind.value(0.0);
    for (uint i = begin; i < end; i++) {
        const uint first = corner + i * from.channel;
        const kind.value slope = kind.widen(slopes[start + i * of.channel]);
        const kind.value none = kind.value(0.0);
        const kind.value here = kind.widen(source[first]);
        const kind.value beside = has_right ? kind.widen(source[first + right]) : none;
        const kind.value under = has_lower ? kind.widen(source[first + lower]) : none;
        const kind.value across = has_right && has_lower ? kind.widen(source[first + lower + right]) : none;
        across_total += slope * mix(beside - here, across - under, high.part);
        down_total += slope * mix(under - here, across - beside, wide.part);
    }

    const uint plane = pushed.height * pushed.width;
    const uint onto = layer * 2u * plane + row * pushed.width + column;
    const bool is_between_columns = has_right && (wide.corner > 0u || wide.part > 0.0);
    const bool is_between_rows = has_lower && (high.corner > 0u || high.part > 0.0);
    result[onto] = is_between_columns ? float(across_total) : 0.0;
    result[onto + plane] = is_between_rows ? float(down_total) : 0.0;
}
