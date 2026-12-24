import rei.ml.vk.kernels.pictures;
import rei.ml.vk.kernels.winograd;

[vk::constant_id(0)] const uint tile = 4u;
[vk::constant_id(1)] const uint chosen = 1u;
[vk::constant_id(2)] const bool adds = false;
[vk::constant_id(3)] const bool biased = false;
[vk::constant_id(4)] const bool has_factor = false;
[vk::constant_id(5)] const bool has_addend = false;
[vk::constant_id(6)] const uint function = 0u;
[vk::constant_id(7)] const bool keeps_zeros = false;

struct sizes {
    uint channels;
    uint words;
    uint blocks;
    uint tiles;
    uint first;
    uint down;
    uint across;
    uint height;
    uint width;
    uint bias;
    uint bias_stride;
    uint factor;
    uint factor_stride;
    operand addend;
    float leak;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> source;
StructuredBuffer<float> bias;
StructuredBuffer<float> scales;
StructuredBuffer<float> addend;
StructuredBuffer<uint> seen;
RWStructuredBuffer<float> result;

static const uint points = tile + 2u;
static const uint reach = transform(chosen) == transform.weights ? 3u : tile;
static const uint relu = 1u;
static const uint leaky_relu = 2u;

groupshared uint windows[channels_of_a_group * tiles_of_a_group];

uint windows_of(uint place, uint lane) {
    const uint begin = lane / channels_of_a_group * channels_of_a_group;
    uint found = 0u;
    if (place < pushed.tiles) {
        for (uint word = lane - begin; word < pushed.words; word += channels_of_a_group) {
            found |= seen[place * pushed.words + word];
        }
    }
    windows[lane] = found;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint i = 0u; i < channels_of_a_group; i++) {
        found |= windows[begin + i];
    }
    return found;
}

float finished(float sum, uint picture, uint channel, uint row, uint column) {
    float value = sum;
    if (biased) {
        precise const float total = value + bias[pushed.bias + channel * pushed.bias_stride];
        value = total;
    }
    if (has_factor) {
        precise const float product = value * scales[pushed.factor + channel * pushed.factor_stride];
        value = product;
    }
    if (has_addend) {
        const uint corner = pushed.addend.offset + picture * pushed.addend.batch + channel * pushed.addend.channel;
        precise const float total = value + addend[corner + row * pushed.addend.row + column * pushed.addend.column];
        value = total;
    }
    if (function == relu) {
        value = value < 0.0 ? 0.0 : value;
    } else if (function == leaky_relu) {
        precise const float leaked = value * pushed.leak;
        value = value > 0.0 ? value : leaked;
    }
    return value;
}

[shader("compute")]
[numthreads(channels_of_a_group, tiles_of_a_group, 1)]
void winograd_together(uint3 thread : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    const uint channel = thread.x;
    const uint place = thread.y;
    const uint found = keeps_zeros ? windows_of(place, lane) : 0u;
    if (channel >= pushed.channels || place >= pushed.tiles) {
        return;
    }

    const uint number = pushed.first + place;
    const uint line = number / pushed.across;
    const uint picture = line / pushed.down;
    const uint first_row = (line - picture * pushed.down) * tile;
    const uint first_column = (number - line * pushed.across) * tile;

    float values[most_points][most_points];
    [unroll]
    for (uint i = 0u; i < points; i++) {
        [unroll]
        for (uint j = 0u; j < points; j++) {
            values[i][j] = source[((i * points + j) * pushed.tiles + place) * pushed.channels + channel];
        }
    }
    if (transform(chosen) == transform.weights) {
        for (uint block = 1u; block < pushed.blocks; block++) {
            [unroll]
            for (uint i = 0u; i < points; i++) {
                [unroll]
                for (uint j = 0u; j < points; j++) {
                    const uint point = (block * points + i) * points + j;
                    values[i][j] += source[(point * pushed.tiles + place) * pushed.channels + channel];
                }
            }
        }
    }

    float halves[most_points][most_points];
    [unroll]
    for (uint i = 0u; i < reach; i++) {
        [unroll]
        for (uint j = 0u; j < points; j++) {
            float sum = 0.0;
            [unroll]
            for (uint k = 0u; k < points; k++) {
                const float scale = factor(transform(chosen), tile, k, i);
                if (scale != 0.0) {
                    sum += scale * values[k][j];
                }
            }
            halves[i][j] = sum;
        }
    }

    const uint plane = (picture * pushed.channels + channel) * pushed.height;
    [unroll]
    for (uint i = 0u; i < reach; i++) {
        [unroll]
        for (uint j = 0u; j < reach; j++) {
            float sum = 0.0;
            [unroll]
            for (uint k = 0u; k < points; k++) {
                const float scale = factor(transform(chosen), tile, k, j);
                if (scale != 0.0) {
                    sum += scale * halves[i][k];
                }
            }
            const uint row = first_row + i;
            const uint column = first_column + j;
            if (row < pushed.height && column < pushed.width) {
                const uint at = (plane + row) * pushed.width + column;
                const bool is_finite = (asuint(sum) & 0x7F800000u) != 0x7F800000u;
                const bool is_zero = keeps_zeros && is_finite && (found & window_bit(tile, i, j)) == 0u;
                const float value = finished(is_zero ? 0.0 : sum, picture, channel, row, column);
                result[at] = adds ? result[at] + value : value;
            }
        }
    }
}
