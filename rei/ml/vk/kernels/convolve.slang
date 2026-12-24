import rei.ml.vk.kernels.element;
import rei.ml.vk.kernels.pictures;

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
[vk::constant_id(13)] const bool has_factor = false;
[vk::constant_id(14)] const bool has_addend = false;
[vk::constant_id(15)] const uint function = 0u;
[vk::constant_id(16)] const bool adds_in_parts = false;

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
    operand value;
    uint weight;
    uint bias;
    uint bias_stride;
    uint factor;
    uint factor_stride;
    operand addend;
    uint leak[2];
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> value;
StructuredBuffer<kind.stored> weight;
StructuredBuffer<kind.stored> bias;
StructuredBuffer<kind.stored> factor;
StructuredBuffer<kind.stored> addend;
RWStructuredBuffer<kind.stored> result;

static const uint lanes = 64u;
static const uint most_inputs = 4u;
static const uint most_outputs = 8u;
static const uint most_taps = 16u;
static const uint steps_of_a_part = 16u;
static const uint taps = rows * columns;
static const uint taps_down = (rows - 1u) / apart_down + 1u;
static const uint taps_across = (columns - 1u) / apart_across + 1u;
static const uint relu = 1u;
static const uint leaky_relu = 2u;

uint place_of(uint pixel, uint phase, uint tap, uint padding, uint stride, uint dilation) {
    if (transposed) {
        return pixel + (phase + padding) / stride - tap * dilation / stride;
    }
    return pixel * stride + tap * dilation - padding;
}

kind.value stored_and_read(kind.value value) {
    return kind.widen(kind.narrow(value));
}

kind.value finished(kind.value sum, uint picture, uint channel, uint row, uint column) {
    kind.value value = sum;
    if (has_factor) {
        const kind.value scale = kind.widen(factor[pushed.factor + channel * pushed.factor_stride]);
        precise const kind.value product = stored_and_read(value) * scale;
        value = product;
    }
    if (has_addend) {
        const uint corner = pushed.addend.offset + picture * pushed.addend.batch + channel * pushed.addend.channel;
        const kind.value more = kind.widen(addend[corner + row * pushed.addend.row + column * pushed.addend.column]);
        precise const kind.value total = stored_and_read(value) + more;
        value = total;
    }
    if (function == relu) {
        value = stored_and_read(value);
        value = value < kind.value(0) ? kind.value(0) : value;
    } else if (function == leaky_relu) {
#if defined(WIDE_LEAK)
        const double leak = asdouble(pushed.leak[0], pushed.leak[1]);
#else
        const float leak = float64_bits.widen(uint2(pushed.leak[0], pushed.leak[1]));
#endif
        value = stored_and_read(value);
        precise const kind.value leaked = value * kind.value(leak);
        value = value > kind.value(0) ? value : leaked;
    }
    return value;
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
    kind.value parts[most_outputs];
    [unroll]
    for (uint i = 0u; i < outputs; i++) {
        parts[i] = kind.value(0);
        sums[i] = kind.value(0);
        if (biased) {
            sums[i] = kind.widen(bias[pushed.bias + (channel + i) * pushed.bias_stride]);
        }
    }

    const uint top = transposed ? first_tap(phase_down, pushed.padding_down, stride_down, dilation_down, apart_down, rows) : 0u;
    const uint start = transposed ? first_tap(phase_across, pushed.padding_across, stride_across, dilation_across, apart_across, columns) : 0u;
    const uint corner = pushed.value.offset + picture * pushed.value.batch + split * pushed.from.channels * pushed.value.channel;
    const uint next_output = (transposed ? 1u : pushed.from.channels) * taps;
    const uint next_input = (transposed ? pushed.to.channels : 1u) * taps;
    const uint weights = pushed.weight + split * pushed.from.channels * pushed.to.channels * taps + block * outputs * next_output;

    uint steps = 0u;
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
                kind.value sum = adds_in_parts ? kind.value(0) : sums[k];
                [unroll]
                for (uint i = 0u; i < burst; i++) {
                    [unroll]
                    for (uint j = 0u; j < inputs; j++) {
                        const uint at = weights + k * next_output + (input + j) * next_input + cells[i];
                        const kind.value factor = kind.widen(weight[at]);
                        sum += values[i * inputs + j] * (present[i] ? factor : kind.value(0));
                    }
                }
                if (adds_in_parts) {
                    parts[k] = sum_as_written(parts[k], sum);
                } else {
                    sums[k] = sum;
                }
            }
            steps++;
            if (adds_in_parts && steps % steps_of_a_part == 0u) {
                [unroll]
                for (uint k = 0u; k < outputs; k++) {
                    sums[k] += parts[k];
                    parts[k] = kind.value(0);
                }
            }
        }
    }
    if (adds_in_parts) {
        [unroll]
        for (uint k = 0u; k < outputs; k++) {
            sums[k] += parts[k];
        }
    }

    [unroll]
    for (uint i = 0u; i < outputs; i++) {
        const uint plane = picture * pushed.groups * pushed.to.channels + channel + i;
        const kind.value value = finished(sums[i], picture, channel + i, row, column);
        result[(plane * pushed.to.height + row) * pushed.to.width + column] = kind.narrow(value);
    }
}
