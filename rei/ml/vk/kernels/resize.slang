import rei.ml.vk.kernels.element;

[vk::constant_id(0)] const uint pack = 4u;
[vk::constant_id(1)] const uint reach = 0u;
[vk::constant_id(2)] const bool whole = false;
[vk::constant_id(3)] const bool adjacent = false;

struct axis {
    uint size;
    uint stride;
    float ratio;
}

struct sizes {
    uint planes;
    uint channels;
    uint height;
    uint width;
    uint row;
    uint offset;
    uint batch;
    uint channel;
    axis rows;
    axis columns;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> source;
RWStructuredBuffer<kind.stored> result;

static const uint lanes = 64u;
static const uint most = 8u;

struct place {
    uint corner;
    float part;
}

float position_of(uint target, axis along) {
    return clamp((float(target) + 0.5) * along.ratio - 0.5, 0.0, float(along.size - 1u));
}

place place_of(float position, uint last) {
    const uint corner = min(uint(position), last);
    return { corner, position - float(corner) };
}

kind.value mix(kind.value left, kind.value right, float part) {
    const kind.value weight = kind.value(part);
    return left * (kind.value(1.0) - weight) + right * weight;
}

uint within(uint column) {
    return whole ? column : min(column, pushed.width - 1u);
}

[shader("compute")]
[numthreads(lanes, 1, 1)]
void resize(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    const uint line = group.z * pushed.row + group.y;
    const uint piece = group.x * lanes + thread.x;
    const uint plane = line / pushed.height;
    const uint first = piece * pack;
    if (plane >= pushed.planes || first >= pushed.width) {
        return;
    }

    const axis rows = pushed.rows;
    const axis columns = pushed.columns;
    const uint batch = plane / pushed.channels;
    const uint channel = plane - batch * pushed.channels;
    const uint right = adjacent ? 1u : columns.stride;
    const place high = place_of(position_of(line - plane * pushed.height, rows), rows.size - 2u);
    const uint upper = pushed.offset + batch * pushed.batch + channel * pushed.channel + high.corner * rows.stride;
    const uint lower = upper + rows.stride;

    float positions[most];
    [unroll]
    for (uint i = 0u; i < pack; i++) {
        positions[i] = position_of(within(first + i), columns);
    }

    kind.value values[most];
    if (reach == 0u) {
        [unroll]
        for (uint i = 0u; i < pack; i++) {
            const place wide = place_of(positions[i], columns.size - 2u);
            const uint at = wide.corner * right;
            const kind.value above = mix(kind.widen(source[upper + at]), kind.widen(source[upper + at + right]), wide.part);
            const kind.value below = mix(kind.widen(source[lower + at]), kind.widen(source[lower + at + right]), wide.part);
            values[i] = mix(above, below, high.part);
        }
    } else {
        const uint begin = min(uint(positions[0]), columns.size - reach);
        kind.value shared[most];
        [unroll]
        for (uint i = 0u; i < reach; i++) {
            const uint at = (begin + i) * right;
            shared[i] = mix(kind.widen(source[upper + at]), kind.widen(source[lower + at]), high.part);
        }
        [unroll]
        for (uint i = 0u; i < pack; i++) {
            const place wide = place_of(positions[i], begin + reach - 2u);
            kind.value left = shared[0];
            kind.value other = shared[1];
            [unroll]
            for (uint j = 1u; j + 1u < reach; j++) {
                left = wide.corner - begin >= j ? shared[j] : left;
                other = wide.corner - begin >= j ? shared[j + 1u] : other;
            }
            values[i] = mix(left, other, wide.part);
        }
    }

    [unroll]
    for (uint i = 0u; i < pack; i++) {
        const uint at = whole ? (line * (pushed.width / pack) + piece) * pack + i : line * pushed.width + within(first + i);
        result[at] = kind.narrow(values[i]);
    }
}
