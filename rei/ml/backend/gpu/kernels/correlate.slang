import rei.ml.backend.gpu.kernels.element;
import rei.ml.backend.gpu.kernels.pictures;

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

static const uint threads = 64u;
static const uint burst = 4u;
static const uint threads_of_a_part = 8u;

groupshared kind.value held[threads * outputs * inputs];

[shader("compute")]
[numthreads(threads, 1, 1)]
void correlate(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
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
    uint planes_small[outputs];
    uint planes_large[inputs];
    [unroll]
    for (uint i = 0u; i < outputs; i++) {
        planes_small[i] = start_small + min(output + i, pushed.outputs - 1u) * pushed.small.channel;
    }
    [unroll]
    for (uint j = 0u; j < inputs; j++) {
        planes_large[j] = start_large + min(input + j, pushed.inputs - 1u) * pushed.large.channel;
    }

    kind.value parts[outputs * inputs];
    kind.value sums[outputs * inputs];
    [unroll]
    for (uint i = 0u; i < outputs * inputs; i++) {
        parts[i] = kind.value(0);
        sums[i] = kind.value(0);
    }

    const uint begin = chunk * pushed.positions;
    const uint end = min(begin + pushed.positions, pushed.pictures * height * width);
    const uint next_column = threads % width;
    const uint next_row = threads / width % height;
    const uint next_picture = threads / width / height;
    uint column = (begin + thread) % width;
    uint row = (begin + thread) / width % height;
    uint picture = (begin + thread) / width / height;
    uint steps = 0u;
    for (uint position = begin + thread; position < end; position += threads * burst) {
        kind.value lefts[burst * outputs];
        kind.value rights[burst * inputs];
        [ForceUnroll]
        for (uint turn = 0u; turn < burst; turn++) {
            const bool counts = position + turn * threads < end;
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

        kind.value before[outputs * inputs];
        [unroll]
        for (uint i = 0u; i < outputs * inputs; i++) {
            before[i] = parts[i];
            parts[i] = adds_in_parts ? kind.value(0) : parts[i];
        }
        [ForceUnroll]
        for (uint turn = 0u; turn < burst; turn++) {
            [unroll]
            for (uint i = 0u; i < outputs; i++) {
                [unroll]
                for (uint j = 0u; j < inputs; j++) {
                    parts[i * inputs + j] += lefts[turn * outputs + i] * rights[turn * inputs + j];
                }
            }
        }
        if (adds_in_parts) {
            [unroll]
            for (uint i = 0u; i < outputs * inputs; i++) {
                parts[i] = sum_as_written(before[i], parts[i]);
            }
        }

        steps++;
        if (adds_in_parts && steps % steps_of_a_part == 0u) {
            [unroll]
            for (uint i = 0u; i < outputs * inputs; i++) {
                sums[i] = sum_as_written(sums[i], parts[i]);
                parts[i] = kind.value(0);
            }
        }
    }

    [unroll]
    for (uint i = 0u; i < outputs * inputs; i++) {
        held[thread * outputs * inputs + i] = adds_in_parts ? sum_as_written(sums[i], parts[i]) : parts[i];
    }
    GroupMemoryBarrierWithGroupSync();

    if (thread >= outputs * inputs) {
        return;
    }
    const uint to = output + thread / inputs;
    const uint from = input + thread % inputs;
    if (to >= pushed.outputs || from >= pushed.inputs) {
        return;
    }

    kind.value total = held[thread];
    if (adds_in_parts) {
        total = kind.value(0);
        for (uint first = 0u; first < threads; first += threads_of_a_part) {
            kind.value part = held[first * outputs * inputs + thread];
            [unroll]
            for (uint i = 1u; i < threads_of_a_part; i++) {
                part += held[(first + i) * outputs * inputs + thread];
            }
            total = sum_as_written(total, part);
        }
    } else {
        for (uint i = 1u; i < threads; i++) {
            total += held[i * outputs * inputs + thread];
        }
    }
    const uint plane = (chunk * pushed.groups + split) * pushed.outputs + to;
    result[(plane * pushed.inputs + from) * taps + tap] = total;
}
