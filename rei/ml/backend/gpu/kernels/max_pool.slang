import rei.ml.backend.gpu.kernels.element;
import rei.ml.backend.gpu.kernels.pictures;

enum sweep : uint {
    largest,
    shares,
    slopes,
    means,
}

[vk::constant_id(0)] const uint chosen = 0u;
[vk::constant_id(1)] const uint window_down = 1u;
[vk::constant_id(2)] const uint window_across = 1u;
[vk::constant_id(3)] const uint stride_down = 1u;
[vk::constant_id(4)] const uint stride_across = 1u;

struct extents {
    uint height;
    uint width;
}

struct sizes {
    uint count;
    uint row;
    uint channels;
    extents from;
    extents to;
    uint padding_down;
    uint padding_across;
    operand value;
    operand slope;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

struct share {
    kind.value largest;
    kind.value slope;
}

StructuredBuffer<kind.stored> value;
StructuredBuffer<kind.stored> slope;
RWStructuredBuffer<share> shares;
RWStructuredBuffer<kind.stored> result;

static const uint most = 16u;
static const bool over_pixels = sweep(chosen) != sweep.slopes;
static const uint steps_down = over_pixels ? window_down : (window_down - 1u) / stride_down + 1u;
static const uint steps_across = over_pixels ? window_across : (window_across - 1u) / stride_across + 1u;
static const uint steps = steps_down * steps_across;
static const uint burst = steps < most ? steps : most;

struct spot {
    uint at;
    bool inside;
}

spot spot_of(uint at, uint step, uint window, uint stride, uint padding, uint size) {
    if (over_pixels) {
        const uint reached = at * stride + step;
        const uint held = clamp(reached, padding, padding + size - 1u);
        return { held - padding, held == reached };
    }
    const uint reached = at + padding;
    const uint index = reached / stride - step;
    const uint held = min(index, size - 1u);
    return { held, held == index && reached - index * stride < window };
}

uint place_in(operand source, uint plane, uint row, uint column) {
    const uint batch = plane / pushed.channels;
    const uint channel = plane - batch * pushed.channels;
    return source.offset + batch * source.batch + channel * source.channel + row * source.row + column * source.column;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void max_pool(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const uint line = index / pushed.to.width;
    const uint column = index - line * pushed.to.width;
    const uint plane = line / pushed.to.height;
    const uint row = line - plane * pushed.to.height;

    kind.value largest = kind.value(asfloat(0xFF800000u));
    if (!over_pixels) {
        largest = kind.widen(value[place_in(pushed.value, plane, row, column)]);
    }
    kind.value total = kind.value(0.0);
    kind.value ties = kind.value(0.0);
    for (uint first = 0u; first < steps; first += burst) {
        bool inside[most];
        uint places[most];
        uint slopes[most];
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            const uint step = min(first + i, steps - 1u);
            const spot down = spot_of(row, step / steps_across, window_down, stride_down, pushed.padding_down, pushed.from.height);
            const spot across = spot_of(column, step % steps_across, window_across, stride_across, pushed.padding_across, pushed.from.width);
            inside[i] = first + i < steps && down.inside && across.inside;
            places[i] = over_pixels ? place_in(pushed.value, plane, down.at, across.at) : (plane * pushed.from.height + down.at) * pushed.from.width + across.at;
            slopes[i] = place_in(pushed.slope, plane, down.at, across.at);
        }

        kind.value found[most];
        kind.value parts[most];
        [unroll]
        for (uint i = 0u; i < burst; i++) {
            if (over_pixels) {
                found[i] = kind.widen(value[places[i]]);
                parts[i] = sweep(chosen) == sweep.means ? kind.widen(slope[slopes[i]]) : kind.value(0.0);
            } else {
                const share read = shares[places[i]];
                found[i] = read.largest;
                parts[i] = read.slope;
            }
        }

        [unroll]
        for (uint i = 0u; i < burst; i++) {
            if (sweep(chosen) == sweep.largest) {
                largest = first + i == 0u ? found[i] : max(largest, found[i]);
            } else if (inside[i] && found[i] == largest) {
                total += parts[i];
                ties += kind.value(1.0);
            } else if (over_pixels && inside[i] && found[i] > largest) {
                largest = found[i];
                total = parts[i];
                ties = kind.value(1.0);
            }
        }
    }

    switch (sweep(chosen)) {
    case sweep.largest:
        result[index] = kind.narrow(largest);
        break;
    case sweep.shares:
        shares[index] = { largest, kind.widen(slope[place_in(pushed.slope, plane, row, column)]) / ties };
        break;
    case sweep.slopes:
        result[index] = kind.narrow(total);
        break;
    case sweep.means:
        result[index] = kind.narrow(total / ties);
        break;
    }
}
