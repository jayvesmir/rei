import rei.ml.vk.kernels.pictures;
import rei.ml.vk.kernels.winograd;

[vk::constant_id(0)] const uint tile = 4u;
[vk::constant_id(1)] const uint chosen = 0u;
[vk::constant_id(2)] const bool turned = false;

struct sizes {
    uint count;
    uint row;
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

static const uint points = tile + 2u;
static const uint made = transform(chosen) == transform.weights ? 3u : tile;
static const uint reach = transform(chosen) == transform.pictures ? points : made;

[shader("compute")]
[numthreads(64, 1, 1)]
void winograd_apart(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const uint place = index / pushed.channels;
    const uint channel = index - place * pushed.channels;
    const uint number = pushed.first + place;
    const uint line = number / pushed.across;
    const uint picture = line / pushed.down;
    const uint row = (line - picture * pushed.down) * tile - pushed.padding_down;
    const uint column = (number - line * pushed.across) * tile - pushed.padding_across;
    const uint corner = pushed.source.offset + picture * pushed.source.batch + channel * pushed.source.channel;

    float values[most_points][most_points];
    [unroll]
    for (uint i = 0u; i < reach; i++) {
        const uint from_row = row + (turned ? reach - 1u - i : i);
        const uint held_row = min(from_row, pushed.height - 1u);
        [unroll]
        for (uint j = 0u; j < reach; j++) {
            const uint from_column = column + (turned ? reach - 1u - j : j);
            const uint held_column = min(from_column, pushed.width - 1u);
            const float read = source[corner + held_row * pushed.source.row + held_column * pushed.source.column];
            values[i][j] = from_row == held_row && from_column == held_column ? read : 0.0;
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
            result[((i * points + j) * pushed.tiles + place) * pushed.channels + channel] = sum;
        }
    }
}
