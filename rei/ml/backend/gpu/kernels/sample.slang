import rei.ml.backend.gpu.kernels.element;
import rei.ml.backend.gpu.kernels.pictures;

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
    float unit;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> source;
StructuredBuffer<float> positions;
#if defined(WHOLE)
RWStructuredBuffer<int64_t> result;
#else
RWStructuredBuffer<kind.stored> result;
#endif

static const uint threads_across = 16u;
static const uint threads_down = 4u;

#if defined(SCATTER)
static const uint threads = threads_across * threads_down;

groupshared uint corners[threads];
groupshared float2 to_right[depth][threads];
groupshared float2 to_lower[depth][threads];
#endif

[shader("compute")]
[numthreads(threads_across, threads_down, 1)]
void sample(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID, uint self : SV_GroupIndex) {
    const uint order = group.y * pushed.row + group.x;
    const uint band = order / pushed.across;
    const uint layer = band / pushed.down;
    const uint blocks = (pushed.channels + depth - 1u) / depth;
    const uint batch = layer / blocks;
    const uint channel = (layer - batch * blocks) * depth;
    const uint row = (band - layer * pushed.down) * threads_down + thread.y;
    const uint column = (order - band * pushed.across) * threads_across + thread.x;
    const bool is_outside = batch >= pushed.batches || row >= pushed.height || column >= pushed.width;
#if !defined(SCATTER)
    if (is_outside) {
        return;
    }
#endif

    const operand by = pushed.positions;
    const uint at = is_outside ? by.offset : by.offset + batch * by.batch + row * by.row + column * by.column;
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
    float4 shares[depth];
    corners[self] = corner;
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        shares[i] = float4(0.0);
        if (!is_outside && channel + i < pushed.channels) {
            const float slope = kind.widen(source[start + i * from.channel + row * from.row + column * from.column]);
            const float above = slope * (1.0 - high.part);
            const float below = has_lower ? slope * high.part : 0.0;
            shares[i].xz = float2(above, below) * (1.0 - wide.part);
            shares[i].yw = has_right ? float2(above, below) * wide.part : float2(0.0);
        }
        to_right[i][self] = shares[i].yw;
    }
    GroupMemoryBarrierWithGroupSync();

    const bool takes_left = thread.x > 0u && corners[self - 1u] + 1u == corner;
    const bool gives_right = thread.x + 1u < threads_across && corners[self + 1u] == corner + 1u;
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        if (takes_left) {
            shares[i].xz += to_right[i][self - 1u];
        }
        if (gives_right) {
            shares[i].yw = float2(0.0);
        }
        to_lower[i][self] = shares[i].zw;
    }
    GroupMemoryBarrierWithGroupSync();

    const bool takes_upper = thread.y > 0u && corners[self - threads_across] + side == corner;
    const bool gives_lower = thread.y + 1u < threads_down && corners[self + threads_across] == corner + side;
    [unroll]
    for (uint i = 0u; i < depth; i++) {
        if (takes_upper) {
            shares[i].xy += to_lower[i][self - threads_across];
        }
        if (gives_lower) {
            shares[i].zw = float2(0.0);
        }
        [unroll]
        for (uint j = 0u; j < 4u; j++) {
            if (shares[i][j] != 0.0) {
                const uint onto = corner + i * plane + j / 2u * side + j % 2u;
#if defined(WHOLE)
                if (isfinite(shares[i][j])) {
                    InterlockedAdd(result[onto], int64_t(rint(shares[i][j] * pushed.unit)));
                }
#else
                InterlockedAdd(result[onto], shares[i][j]);
#endif
            }
        }
    }
#else
    const uint corner = start + high.corner * from.row + wide.corner * from.column;
    const uint right = has_right ? from.column : 0u;
    const uint lower = has_lower ? from.row : 0u;
    const uint last = pushed.channels - 1u - channel;
    kind.value values[depth];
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
