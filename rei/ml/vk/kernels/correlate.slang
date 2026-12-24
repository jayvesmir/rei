import rei.ml.vk.kernels.element;
import rei.ml.vk.kernels.pictures;

[vk::constant_id(0)] const uint outputs = 1u;
[vk::constant_id(1)] const uint inputs = 1u;
[vk::constant_id(2)] const bool adds_in_parts = false;

struct sizes {
    uint row;
    uint chunks;
    uint positions;
    uint groups;
    uint outputs;
    uint inputs;
    uint rows;
    uint columns;
    uint pictures;
    uint small_height;
    uint small_width;
    uint large_height;
    uint large_width;
    uint stride_down;
    uint stride_across;
    uint padding_down;
    uint padding_across;
    uint dilation_down;
    uint dilation_across;
    operand small;
    operand large;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> small;
StructuredBuffer<kind.stored> large;
RWStructuredBuffer<kind.value> result;

static const uint lanes = 64u;
static const uint most_channels = 8u;
static const uint turns = 4u;
static const uint steps_of_a_part = 16u;
static const uint lanes_of_a_part = 8u;

groupshared kind.value parts[lanes * outputs * inputs];

[shader("compute")]
[numthreads(lanes, 1, 1)]
void correlate(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    const uint height = pushed.small_height;
    const uint width = pushed.small_width;
    const uint taps = pushed.rows * pushed.columns;
    const uint blocks_out = (pushed.outputs - 1u) / outputs + 1u;
    const uint blocks_in = (pushed.inputs - 1u) / inputs + 1u;

    const uint order = group.y * pushed.row + group.x;
    const uint chunk = order % pushed.chunks;
    const uint share = order / pushed.chunks;
    const uint tap = share % taps;
    const uint input = share / taps % blocks_in * inputs;
    const uint output = share / taps / blocks_in % blocks_out * outputs;
    const uint split = share / taps / blocks_in / blocks_out;
    if (split >= pushed.groups) {
        return;
    }

    const uint tap_row = tap / pushed.columns * pushed.dilation_down - pushed.padding_down;
    const uint tap_column = tap % pushed.columns * pushed.dilation_across - pushed.padding_across;
    const uint start_small = pushed.small.offset + split * pushed.outputs * pushed.small.channel;
    const uint start_large = pushed.large.offset + split * pushed.inputs * pushed.large.channel;
    uint planes_small[most_channels];
    uint planes_large[most_channels];
    [unroll]
    for (uint i = 0u; i < outputs; i++) {
        planes_small[i] = start_small + min(output + i, pushed.outputs - 1u) * pushed.small.channel;
    }
    [unroll]
    for (uint j = 0u; j < inputs; j++) {
        planes_large[j] = start_large + min(input + j, pushed.inputs - 1u) * pushed.large.channel;
    }

    kind.value sums[most_channels * most_channels];
    kind.value wholes[most_channels * most_channels];
    [unroll]
    for (uint i = 0u; i < outputs * inputs; i++) {
        sums[i] = kind.value(0);
        wholes[i] = kind.value(0);
    }

    const uint begin = chunk * pushed.positions;
    const uint end = min(begin + pushed.positions, pushed.pictures * height * width);
    const uint next_column = lanes % width;
    const uint next_row = lanes / width % height;
    const uint next_picture = lanes / width / height;
    uint column = (begin + lane) % width;
    uint row = (begin + lane) / width % height;
    uint picture = (begin + lane) / width / height;
    uint steps = 0u;
    for (uint position = begin + lane; position < end; position += lanes * turns) {
        kind.value lefts[turns * most_channels];
        kind.value rights[turns * most_channels];
        [ForceUnroll]
        for (uint turn = 0u; turn < turns; turn++) {
            const bool counts = position + turn * lanes < end;
            const uint held_picture = min(picture, pushed.pictures - 1u);
            const uint from_row = row * pushed.stride_down + tap_row;
            const uint from_column = column * pushed.stride_across + tap_column;
            const uint held_row = min(from_row, pushed.large_height - 1u);
            const uint held_column = min(from_column, pushed.large_width - 1u);
            const bool inside = counts && from_row == held_row && from_column == held_column;
            const uint at_small = held_picture * pushed.small.batch + row * pushed.small.row + column * pushed.small.column;
            const uint at_large = held_picture * pushed.large.batch + held_row * pushed.large.row + held_column * pushed.large.column;

            [unroll]
            for (uint i = 0u; i < outputs; i++) {
                const kind.value read = kind.widen(small[planes_small[i] + at_small]);
                lefts[turn * outputs + i] = counts ? read : kind.value(0);
            }
            [unroll]
            for (uint j = 0u; j < inputs; j++) {
                const kind.value read = kind.widen(large[planes_large[j] + at_large]);
                rights[turn * inputs + j] = inside ? read : kind.value(0);
            }

            column += next_column;
            const bool next_line = column >= width;
            column -= next_line ? width : 0u;
            row += next_row + (next_line ? 1u : 0u);
            const bool wraps = row >= height;
            row -= wraps ? height : 0u;
            picture += next_picture + (wraps ? 1u : 0u);
        }

        kind.value before[most_channels * most_channels];
        [unroll]
        for (uint i = 0u; i < outputs * inputs; i++) {
            before[i] = sums[i];
            sums[i] = adds_in_parts ? kind.value(0) : sums[i];
        }
        [ForceUnroll]
        for (uint turn = 0u; turn < turns; turn++) {
            [unroll]
            for (uint i = 0u; i < outputs; i++) {
                [unroll]
                for (uint j = 0u; j < inputs; j++) {
                    sums[i * inputs + j] += lefts[turn * outputs + i] * rights[turn * inputs + j];
                }
            }
        }
        if (adds_in_parts) {
            [unroll]
            for (uint i = 0u; i < outputs * inputs; i++) {
                sums[i] = sum_as_written(before[i], sums[i]);
            }
        }

        steps++;
        if (adds_in_parts && steps % steps_of_a_part == 0u) {
            [unroll]
            for (uint i = 0u; i < outputs * inputs; i++) {
                wholes[i] += sums[i];
                sums[i] = kind.value(0);
            }
        }
    }

    [unroll]
    for (uint i = 0u; i < outputs * inputs; i++) {
        parts[lane * outputs * inputs + i] = adds_in_parts ? wholes[i] + sums[i] : sums[i];
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane >= outputs * inputs) {
        return;
    }
    const uint to = output + lane / inputs;
    const uint from = input + lane % inputs;
    if (to >= pushed.outputs || from >= pushed.inputs) {
        return;
    }

    kind.value total = parts[lane];
    if (adds_in_parts) {
        total = kind.value(0);
        for (uint first = 0u; first < lanes; first += lanes_of_a_part) {
            kind.value part = parts[first * outputs * inputs + lane];
            [unroll]
            for (uint i = 1u; i < lanes_of_a_part; i++) {
                part += parts[(first + i) * outputs * inputs + lane];
            }
            total += part;
        }
    } else {
        for (uint i = 1u; i < lanes; i++) {
            total += parts[i * outputs * inputs + lane];
        }
    }
    const uint plane = (chunk * pushed.groups + split) * pushed.outputs + to;
    result[(plane * pushed.inputs + from) * taps + tap] = total;
}
