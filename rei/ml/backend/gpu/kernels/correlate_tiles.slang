using namespace linalg;

[vk::constant_id(0)] const uint lanes = 32u;
[vk::constant_id(1)] const uint subgroups = 1u;
[vk::constant_id(2)] const uint outputs = 1u;
[vk::constant_id(3)] const uint inputs = 1u;
[vk::constant_id(4)] const uint rows = 1u;
[vk::constant_id(5)] const uint columns = 1u;
[vk::constant_id(6)] const uint new_rows = 1u;
[vk::constant_id(7)] const uint stride_across = 1u;

struct extents {
    uint channels;
    uint height;
    uint width;
}

struct view {
    uint offset;
    uint picture;
    uint channel;
    uint row;
}

struct sizes {
    uint row;
    uint chunks;
    uint lines;
    uint walks;
    uint parts_out;
    uint parts_in;
    uint bands_down;
    uint bands_across;
    extents small;
    extents large;
    uint stride_down;
    uint padding_down;
    uint padding_across;
    uint dilation_down;
    uint dilation_across;
    view from_small;
    view from_large;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias small_tile = CoopMat<ELEMENT, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixA>;
typealias large_tile = CoopMat<ELEMENT, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixB>;
typealias sum_tile = CoopMat<SUM, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixAccumulator>;
typealias result_tile = CoopMat<float, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixAccumulator>;

StructuredBuffer<ELEMENT> small;
StructuredBuffer<ELEMENT> large;
RWStructuredBuffer<float> result;

static const uint tile = SIDE * SIDE;
static const uint pack = 8u;
static const uint packs = SIDE / pack;
static const uint taps = rows * columns;

groupshared ELEMENT small_box[subgroups * outputs * tile];
groupshared ELEMENT large_box[taps * inputs * tile];

static const uint threads = lanes * subgroups;
static const uint small_jobs = subgroups * outputs * SIDE * packs;
static const uint of_a_run = inputs * SIDE * packs;

void load_small(uint job, uint first_channel, uint picture, uint row, uint first_column, bool inside, out ELEMENT found[pack]) {
    const uint width = pushed.small.width;
    const uint channel = min(first_channel + job / packs, pushed.small.channels - 1u);
    const uint column = first_column + job % packs * pack;
    const uint line = picture * pushed.from_small.picture + channel * pushed.from_small.channel + row * pushed.from_small.row;
    const uint at = pushed.from_small.offset + line;
    [ForceUnroll]
    for (uint i = 0u; i < pack; i++) {
        if (inside) {
            found[i] = small[at + column + i];
        } else {
            const ELEMENT read = small[at + min(column + i, width - 1u)];
            found[i] = column + i < width ? read : ELEMENT(0);
        }
    }
}

void load_large(uint job, uint first_channel, uint picture, uint row, uint first_column, uint shift, bool inside, out ELEMENT found[pack]) {
    const uint run = job / of_a_run;
    const uint channel = min(first_channel + job % of_a_run / packs, pushed.large.channels - 1u);
    const uint position = first_column + job % packs * pack;
    const uint from_row = row + run / columns * pushed.dilation_down;
    const uint from_column = position * stride_across + shift + run % columns * pushed.dilation_across;
    const uint held_row = min(from_row, pushed.large.height - 1u);
    const uint line = picture * pushed.from_large.picture + channel * pushed.from_large.channel + held_row * pushed.from_large.row;
    const uint at = pushed.from_large.offset + line;
    [ForceUnroll]
    for (uint i = 0u; i < pack; i++) {
        const uint column = from_column + i * stride_across;
        if (inside) {
            const ELEMENT read = large[at + column];
            found[i] = from_row == held_row ? read : ELEMENT(0);
        } else {
            const uint held_column = min(column, pushed.large.width - 1u);
            const bool has_both = from_row == held_row && column == held_column && position + i < pushed.small.width;
            const ELEMENT read = large[at + held_column];
            found[i] = has_both ? read : ELEMENT(0);
        }
    }
}

void store_large(uint job, uint turn, const ELEMENT found[pack]) {
    const uint slot = (turn + job / of_a_run / columns) % rows * columns + job / of_a_run % columns;
    [ForceUnroll]
    for (uint i = 0u; i < pack; i++) {
        large_box[(slot * of_a_run + job % of_a_run) * pack + i] = found[i];
    }
}

static const uint new_jobs = new_rows * columns * of_a_run;
static const uint small_turns = (small_jobs - 1u) / threads + 1u;
static const uint large_turns = (new_jobs - 1u) / threads + 1u;

void fill(uint thread, uint first_output, uint first_input, uint picture, uint row, uint from_row, uint column, uint shift, uint turn, bool inside) {
    ELEMENT smalls[small_turns][pack];
    ELEMENT larges[large_turns][pack];
    [unroll]
    for (uint i = 0u; i < small_turns; i++) {
        const uint job = min(i * threads + thread, small_jobs - 1u);
        load_small(job, first_output, picture, row, column, inside, smalls[i]);
    }
    [unroll]
    for (uint i = 0u; i < large_turns; i++) {
        const uint job = min(i * threads + thread, new_jobs - 1u);
        load_large(job, first_input, picture, from_row, column, shift, inside, larges[i]);
    }
    [unroll]
    for (uint i = 0u; i < small_turns; i++) {
        const uint job = i * threads + thread;
        if (job < small_jobs) {
            [ForceUnroll]
            for (uint j = 0u; j < pack; j++) {
                small_box[job * pack + j] = smalls[i][j];
            }
        }
    }
    [unroll]
    for (uint i = 0u; i < large_turns; i++) {
        const uint job = i * threads + thread;
        if (job < new_jobs) {
            store_large(job, turn + rows - new_rows, larges[i]);
        }
    }
}

[shader("compute")]
[numthreads(lanes, subgroups, 1)]
void correlate_tiles(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    const uint strips = (pushed.small.width - 1u) / SIDE + 1u;
    const uint pieces = (pushed.small.height - 1u) / pushed.lines + 1u;
    const uint order = group.y * pushed.row + group.x;
    const uint chunk = order % pushed.chunks;
    const uint share = order / pushed.chunks;
    const uint band_across = share % pushed.bands_across;
    const uint band_down = share / pushed.bands_across % pushed.bands_down;
    const uint first_input = share / pushed.bands_across / pushed.bands_down % pushed.parts_in * inputs;
    const uint first_part = share / pushed.bands_across / pushed.bands_down / pushed.parts_in * subgroups;
    if (first_part >= pushed.parts_out) {
        return;
    }

    const uint wave = WaveGetWaveIndex();
    const uint shift = band_across * columns * pushed.dilation_across - pushed.padding_across;
    sum_tile sums[outputs * inputs * taps];
    [unroll]
    for (uint i = 0u; i < outputs * inputs * taps; i++) {
        sums[i] = sum_tile(SUM(0));
    }

    const uint before = band_down * rows * pushed.dilation_down - pushed.padding_down;
    uint walk = chunk;
    uint line = 0u;
    uint turn = 0u;
    while (walk < pushed.walks) {
        const uint picture = walk / strips / pieces;
        const uint column = walk % strips * SIDE;
        const uint row = walk / strips % pieces * pushed.lines + line;
        const uint from_row = row * pushed.stride_down + before;
        turn = (turn + new_rows) % rows;
        if (line == 0u) {
            for (uint job = thread; job < (rows - new_rows) * columns * of_a_run; job += threads) {
                ELEMENT found[pack];
                load_large(job, first_input * SIDE, picture, from_row, column, shift, false, found);
                store_large(job, turn, found);
            }
        }

        const uint new_row = from_row + (rows - new_rows) * pushed.dilation_down;
        const uint low = column * stride_across + shift;
        const uint high = (column + SIDE - 1u) * stride_across + shift + (columns - 1u) * pushed.dilation_across;
        if (column + SIDE <= pushed.small.width && low < pushed.large.width && high < pushed.large.width) {
            fill(thread, first_part * outputs * SIDE, first_input * SIDE, picture, row, new_row, column, shift, turn, true);
        } else {
            fill(thread, first_part * outputs * SIDE, first_input * SIDE, picture, row, new_row, column, shift, turn, false);
        }
        GroupMemoryBarrierWithGroupSync();

        small_tile lefts[outputs];
        [unroll]
        for (uint k = 0u; k < outputs; k++) {
            lefts[k] = small_tile.Load<CoopMatMatrixLayout.RowMajor>(small_box, (wave * outputs + k) * tile, SIDE);
        }
        [unroll]
        for (uint i = 0u; i < taps * inputs; i++) {
            const uint slot = (turn + i / inputs / columns) % rows * columns + i / inputs % columns;
            const large_tile right = large_tile.Load<CoopMatMatrixLayout.ColumnMajor>(large_box, (slot * inputs + i % inputs) * tile, SIDE);
            [unroll]
            for (uint k = 0u; k < outputs; k++) {
                sums[i * outputs + k] = coopMatMulAdd<SUM, false>(lefts[k], right, sums[i * outputs + k]);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        const bool ends = line + 1u == pushed.lines || row + 1u == pushed.small.height;
        walk += ends ? pushed.chunks : 0u;
        line = ends ? 0u : line + 1u;
    }
    if (first_part + wave >= pushed.parts_out) {
        return;
    }

    const uint channels_out = pushed.parts_out * outputs * SIDE;
    const uint channels_in = pushed.parts_in * inputs * SIDE;
    const uint first_row = (chunk * pushed.bands_down + band_down) * rows;
    const uint first_tap = band_across * columns;
    [unroll]
    for (uint i = 0u; i < taps * inputs; i++) {
        const uint tap = (first_row + i / inputs / columns) * pushed.bands_across * columns + first_tap + i / inputs % columns;
        const uint start = (tap * channels_in + (first_input + i % inputs) * SIDE) * channels_out;
        [unroll]
        for (uint k = 0u; k < outputs; k++) {
            const uint at = start + ((first_part + wave) * outputs + k) * SIDE;
            result_tile(sums[i * outputs + k]).Store<CoopMatMatrixLayout.ColumnMajor>(result, at, channels_out);
        }
    }
}
