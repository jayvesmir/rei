import rei.ml.vk.kernels.element;

[vk::constant_id(0)] const bool transposed = false;
[vk::constant_id(1)] const bool biased = false;
[vk::constant_id(2)] const uint inputs = 1u;
[vk::constant_id(3)] const uint outputs = 1u;
[vk::constant_id(4)] const uint burst = 1u;
[vk::constant_id(5)] const uint rows = 1u;
[vk::constant_id(6)] const uint columns = 1u;
[vk::constant_id(7)] const uint stride_down = 1u;
[vk::constant_id(8)] const uint stride_across = 1u;
[vk::constant_id(9)] const uint dilation_down = 1u;
[vk::constant_id(10)] const uint dilation_across = 1u;
[vk::constant_id(11)] const uint apart_down = 1u;
[vk::constant_id(12)] const uint apart_across = 1u;

struct view {
    uint offset;
    uint picture;
    uint channel;
    uint row;
    uint column;
}

struct extents {
    uint channels;
    uint height;
    uint width;
}

struct sizes {
    uint row;
    uint pictures;
    uint groups;
    extents from;
    extents to;
    uint padding_down;
    uint padding_across;
    view value;
    uint weight;
    uint bias;
    uint bias_stride;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> value;
StructuredBuffer<kind.stored> weight;
StructuredBuffer<kind.stored> bias;
RWStructuredBuffer<kind.stored> result;

static const uint lanes = 64u;
static const uint most_inputs = 4u;
static const uint most_outputs = 8u;
static const uint most_taps = 16u;
static const uint taps = rows * columns;
static const uint taps_down = (rows - 1u) / apart_down + 1u;
static const uint taps_across = (columns - 1u) / apart_across + 1u;

uint first_tap(uint phase, uint padding, uint stride, uint dilation, uint apart, uint most) {
    for (uint tap = 0u; tap < min(apart, most); tap++) {
        if (tap * dilation % stride == (phase + padding) % stride) {
            return tap;
        }
    }
    return most;
}

uint place_of(uint pixel, uint phase, uint tap, uint padding, uint stride, uint dilation) {
    if (transposed) {
        return pixel + (phase + padding) / stride - tap * dilation / stride;
    }
    return pixel * stride + tap * dilation - padding;
}

[shader("compute")]
[numthreads(lanes, 1, 1)]
void convolve(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    const uint phases_down = transposed ? min(stride_down, pushed.to.height) : 1u;
    const uint phases_across = transposed ? min(stride_across, pushed.to.width) : 1u;
    const uint down = transposed ? (pushed.to.height - 1u) / stride_down + 1u : pushed.to.height;
    const uint across = transposed ? (pushed.to.width - 1u) / stride_across + 1u : pushed.to.width;
    const uint pixels = pushed.pictures * down * across;
    const uint runs = (pixels - 1u) / lanes + 1u;
    const uint blocks = pushed.to.channels / outputs;

    const uint order = group.y * pushed.row + group.x;
    const uint pixel = order % runs * lanes + lane;
    const uint block = order / runs % blocks;
    const uint split = order / runs / blocks % pushed.groups;
    const uint phase = order / runs / blocks / pushed.groups;
    const uint phase_down = phase / phases_across;
    const uint phase_across = phase % phases_across;

    const uint picture = pixel / across / down;
    const uint y = pixel / across % down;
    const uint x = pixel % across;
    const uint row = transposed ? y * stride_down + phase_down : y;
    const uint column = transposed ? x * stride_across + phase_across : x;
    if (phase_down >= phases_down || pixel >= pixels || row >= pushed.to.height || column >= pushed.to.width) {
        return;
    }

    const uint channel = split * pushed.to.channels + block * outputs;
    kind.value sums[most_outputs];
    [unroll]
    for (uint i = 0u; i < outputs; i++) {
        sums[i] = kind.value(0);
        if (biased) {
            sums[i] = kind.widen(bias[pushed.bias + (channel + i) * pushed.bias_stride]);
        }
    }

    const uint top = transposed ? first_tap(phase_down, pushed.padding_down, stride_down, dilation_down, apart_down, rows) : 0u;
    const uint start = transposed ? first_tap(phase_across, pushed.padding_across, stride_across, dilation_across, apart_across, columns) : 0u;
    const uint corner = pushed.value.offset + picture * pushed.value.picture + split * pushed.from.channels * pushed.value.channel;
    const uint next_output = (transposed ? 1u : pushed.from.channels) * taps;
    const uint next_input = (transposed ? pushed.to.channels : 1u) * taps;
    const uint weights = pushed.weight + split * pushed.from.channels * pushed.to.channels * taps + block * outputs * next_output;

    for (uint first = 0u; first < taps_down * taps_across; first += burst) {
        bool present[most_taps];
        bool inside[most_taps];
        uint places[most_taps];
        uint cells[most_taps];
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            const uint tap_down = top + (first + i) / taps_across * apart_down;
            const uint tap_across = start + (first + i) % taps_across * apart_across;
            const uint from_row = place_of(y, phase_down, tap_down, pushed.padding_down, stride_down, dilation_down);
            const uint from_column = place_of(x, phase_across, tap_across, pushed.padding_across, stride_across, dilation_across);
            const uint held_row = min(from_row, pushed.from.height - 1u);
            const uint held_column = min(from_column, pushed.from.width - 1u);
            present[i] = !transposed || (tap_down < rows && tap_across < columns);
            inside[i] = present[i] && from_row == held_row && from_column == held_column;
            places[i] = corner + held_row * pushed.value.row + held_column * pushed.value.column;
            cells[i] = present[i] ? tap_down * columns + tap_across : 0u;
        }

        for (uint input = 0u; input < pushed.from.channels; input += inputs) {
            kind.value values[most_taps * most_inputs];
            [unroll]
            for (uint i = 0u; i < burst; i++) {
                [unroll]
                for (uint j = 0u; j < inputs; j++) {
                    const kind.value read = kind.widen(value[places[i] + (input + j) * pushed.value.channel]);
                    values[i * inputs + j] = inside[i] ? read : kind.value(0);
                }
            }

            [unroll]
            for (uint k = 0u; k < outputs; k++) {
                [unroll]
                for (uint i = 0u; i < burst; i++) {
                    [unroll]
                    for (uint j = 0u; j < inputs; j++) {
                        const uint at = weights + k * next_output + (input + j) * next_input + cells[i];
                        const kind.value factor = kind.widen(weight[at]);
                        sums[k] += values[i * inputs + j] * (present[i] ? factor : kind.value(0));
                    }
                }
            }
        }
    }

    [unroll]
    for (uint i = 0u; i < outputs; i++) {
        const uint plane = picture * pushed.groups * pushed.to.channels + channel + i;
        result[(plane * pushed.to.height + row) * pushed.to.width + column] = kind.narrow(sums[i]);
    }
}
