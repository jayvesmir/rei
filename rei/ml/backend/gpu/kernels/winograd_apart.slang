import rei.ml.backend.gpu.kernels.pictures;
import rei.ml.backend.gpu.kernels.winograd;

[vk::constant_id(0)] const uint tile = 4u;
[vk::constant_id(1)] const uint chosen = 0u;
[vk::constant_id(2)] const bool reversed = false;
[vk::constant_id(3)] const bool keeps_zeros = false;
[vk::constant_id(4)] const uint stride_down = 1u;
[vk::constant_id(5)] const uint stride_across = 1u;

struct sizes {
    uint channels;
    uint tiles;
    uint first;
    uint down;
    uint across;
    uint height;
    uint width;
    uint padding_down;
    uint padding_across;
    operand source;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> source;
RWStructuredBuffer<float> result;
RWStructuredBuffer<uint> seen;

static const uint points = tile + 2u;
static const uint made = transform(chosen) == transform.weights ? 3u : tile;
static const uint reach = transform(chosen) == transform.pictures ? points : made;

groupshared uint windows[channels_of_a_group * tiles_of_a_group];

uint windows_in(float values[most_points][most_points]) {
    uint across[most_points][most_points];
    [unroll]
    for (uint i = 0u; i < points; i++) {
        [unroll]
        for (uint j = 0u; j < tile; j++) {
            across[i][j] = asuint(values[i][j]) | asuint(values[i][j + 1u]) | asuint(values[i][j + 2u]);
        }
    }
    uint found = 0u;
    [unroll]
    for (uint i = 0u; i < tile; i++) {
        [unroll]
        for (uint j = 0u; j < tile; j++) {
            const uint window = across[i][j] | across[i + 1u][j] | across[i + 2u][j];
            found |= (window & 0x7FFFFFFFu) != 0u ? window_bit(tile, i, j) : 0u;
        }
    }
    return found;
}

uint take_apart(uint channel, uint place) {
    const origin from = origin_of(pushed.first + place, tile, pushed.down, pushed.across);
    const uint row = from.row - pushed.padding_down;
    const uint column = from.column - pushed.padding_across;
    const uint corner = pushed.source.offset + from.picture * pushed.source.batch + channel * pushed.source.channel;

    float values[most_points][most_points];
    [unroll]
    for (uint i = 0u; i < reach; i++) {
        const uint from_row = row + (reversed ? reach - 1u - i : i);
        const uint held_row = min(from_row / stride_down, pushed.height - 1u);
        [unroll]
        for (uint j = 0u; j < reach; j++) {
            const uint from_column = column + (reversed ? reach - 1u - j : j);
            const uint held_column = min(from_column / stride_across, pushed.width - 1u);
            const float read = source[corner + held_row * pushed.source.row + held_column * pushed.source.column];
            const bool is_held = from_row == held_row * stride_down && from_column == held_column * stride_across;
            values[i][j] = is_held ? read : 0.0;
        }
    }

    float halves[most_points][most_points];
    [unroll]
    for (uint i = 0u; i < points; i++) {
        [unroll]
        for (uint j = 0u; j < reach; j++) {
            float sum = 0.0;
            [unroll]
            for (uint k = 0u; k < reach; k++) {
                const float scale = factor(transform(chosen), tile, i, k);
                if (scale != 0.0) {
                    sum += scale * values[k][j];
                }
            }
            halves[i][j] = sum;
        }
    }

    [unroll]
    for (uint i = 0u; i < points; i++) {
        [unroll]
        for (uint j = 0u; j < points; j++) {
            float sum = 0.0;
            [unroll]
            for (uint k = 0u; k < reach; k++) {
                const float scale = factor(transform(chosen), tile, j, k);
                if (scale != 0.0) {
                    sum += scale * halves[i][k];
                }
            }
            result[held_at(i * points + j, place, channel, held_together(pushed.tiles), pushed.channels)] = sum;
        }
    }
    return keeps_zeros ? windows_in(values) : 0u;
}

[shader("compute")]
[numthreads(channels_of_a_group, tiles_of_a_group, 1)]
void winograd_apart(uint3 thread : SV_DispatchThreadID, uint self : SV_GroupIndex) {
    const uint channel = thread.x;
    const uint place = thread.y;
    uint found = 0u;
    if (channel < pushed.channels && place < pushed.tiles) {
        found = take_apart(channel, place);
    }
#if defined(HELD_TOGETHER)
    if (channel < pushed.channels && place >= pushed.tiles && place < held_together(pushed.tiles)) {
        [unroll]
        for (uint point = 0u; point < points * points; point++) {
            result[held_at(point, place, channel, held_together(pushed.tiles), pushed.channels)] = 0.0;
        }
    }
#endif
    if (keeps_zeros) {
        windows[self] = found;
        GroupMemoryBarrierWithGroupSync();
        if (channel % channels_of_a_group == 0u && place < pushed.tiles) {
            [unroll]
            for (uint i = 1u; i < channels_of_a_group; i++) {
                found |= windows[self + i];
            }
            const uint words = (pushed.channels - 1u) / channels_of_a_group + 1u;
            seen[place * words + channel / channels_of_a_group] = found;
        }
    }
}
