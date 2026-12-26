import rei.ml.backend.gpu.kernels.pictures;

using namespace linalg;

[vk::constant_id(0)] const uint lanes = 32u;
[vk::constant_id(1)] const uint subgroups = 1u;
[vk::constant_id(2)] const uint tiles = 2u;
[vk::constant_id(3)] const bool transposed = false;
[vk::constant_id(4)] const bool biased = false;
[vk::constant_id(5)] const bool filled_up = true;
[vk::constant_id(6)] const bool straight = false;
[vk::constant_id(7)] const uint steps = 1u;
[vk::constant_id(8)] const uint rounds = 1u;
[vk::constant_id(9)] const uint rows = 1u;
[vk::constant_id(10)] const uint columns = 1u;
[vk::constant_id(11)] const uint stride_down = 1u;
[vk::constant_id(12)] const uint stride_across = 1u;
[vk::constant_id(13)] const uint dilation_down = 1u;
[vk::constant_id(14)] const uint dilation_across = 1u;
[vk::constant_id(15)] const uint apart_down = 1u;
[vk::constant_id(16)] const uint apart_across = 1u;
[vk::constant_id(17)] const uint band_down = 1u;
[vk::constant_id(18)] const uint band_across = 1u;
[vk::constant_id(19)] const bool joined_down = true;
[vk::constant_id(20)] const bool joined_across = true;
[vk::constant_id(21)] const uint box_height = 1u;
[vk::constant_id(22)] const uint box_width = 1u;
[vk::constant_id(23)] const bool gathered = true;
[vk::constant_id(24)] const uint burst = 1u;
[vk::constant_id(25)] const bool scaled = false;
[vk::constant_id(26)] const uint top = 0u;
[vk::constant_id(27)] const bool hides_nan = false;
[vk::constant_id(28)] const bool has_factor = false;
[vk::constant_id(29)] const bool has_addend = false;
[vk::constant_id(30)] const uint function = 0u;

struct extents {
    uint channels;
    uint height;
    uint width;
}

struct sizes {
    uint row;
    uint pictures;
    extents from;
    extents to;
    uint padding_down;
    uint padding_across;
    uint low_down;
    uint low_across;
    operand value;
    uint bias;
    uint bias_stride;
    uint factor;
    uint factor_stride;
    operand addend;
    float leak;
    uint stores_tiles;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias value_tile = CoopMat<ELEMENT, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixA>;
typealias weight_tile = CoopMat<ELEMENT, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixB>;
typealias sum_tile = CoopMat<SUM, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixAccumulator>;
typealias total_tile = CoopMat<TOTAL, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixAccumulator>;
typealias result_tile = CoopMat<RESULT, MemoryScope.Subgroup, SIDE, SIDE, CoopMatMatrixUse.MatrixAccumulator>;

StructuredBuffer<ELEMENT> value;
StructuredBuffer<ELEMENT> weight;
StructuredBuffer<uint> value_exponent;
StructuredBuffer<uint> weight_exponent;
StructuredBuffer<RESULT> bias;
StructuredBuffer<RESULT> factor;
StructuredBuffer<RESULT> addend;
RWStructuredBuffer<RESULT> result;

#if defined(NEAREST_BFLOAT16)
typealias number = float;
#else
typealias number = RESULT;
#endif

static const uint tile = SIDE * SIDE;
static const uint pack = 8u;
static const uint most_tiles = 2u;
static const uint channels_of_a_unit = tiles * SIDE;
static const uint of_no_number = 255u;
static const uint relu = 1u;
static const uint leaky_relu = 2u;
static const bool has_tail = has_factor || has_addend || function != 0u;

groupshared ELEMENT box[steps * box_height * box_width * SIDE];
groupshared RESULT staged[subgroups * LINES * tile];
groupshared TOTAL biases[subgroups * channels_of_a_unit];

struct axis {
    uint taps;
    uint gap;
    uint step;
    uint run;
    uint grain;
    uint next_pixel;
    uint next_tap;
}

axis axis_of(uint kernel, uint stride, uint dilation, uint apart, uint band, bool joined, uint cells) {
    axis made;
    made.taps = (kernel - 1u) / apart + 1u;
    made.gap = transposed ? dilation * apart / stride : dilation;
    made.step = transposed ? 1u : stride;
    made.run = joined ? cells : cells / band;
    made.grain = joined ? 1u : made.step;
    made.next_pixel = joined ? made.step : 1u;
    made.next_tap = joined ? made.gap : made.run;
    return made;
}

uint first_cell(uint phase, uint tap, uint padding, uint stride, uint dilation, const axis along) {
    return (phase + padding) / stride - tap * dilation / stride - (along.taps - 1u) * along.gap;
}

float power_of_two(int exponent) {
    return asfloat(uint(exponent + 127) << 23u);
}

float nearest_bfloat16(float value) {
    const uint bits = asuint(value);
    const uint rounded = (bits + 0x7FFFu + ((bits >> 16u) & 1u)) & 0xFFFF0000u;
    return asfloat((bits & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC00000u : rounded);
}

number as_stored(number value) {
#if defined(NEAREST_BFLOAT16)
    return nearest_bfloat16(value);
#else
    return value;
#endif
}

number finished(number sum, number scale, number more) {
    number value = sum;
    if (has_factor) {
        precise const number product = value * scale;
        value = as_stored(product);
    }
    if (has_addend) {
        precise const number total = value + more;
        value = as_stored(total);
    }
    if (function == relu) {
        value = value < number(0) ? number(0) : value;
    } else if (function == leaky_relu) {
        precise const number leaked = value * number(pushed.leak);
        value = value > number(0) ? value : as_stored(leaked);
    }
    return value;
}

void fill_box(uint thread, uint picture, uint row, uint column, uint first, uint count, const axis down, const axis across) {
    const uint cells = box_height * box_width;
    for (uint job = thread; job < count * cells; job += lanes * subgroups) {
        const uint cell_row = job / box_width % box_height;
        const uint cell_column = job % box_width;
        const uint from_row = row + cell_row / down.run * down.gap + cell_row % down.run * down.grain;
        const uint from_column = column + cell_column / across.run * across.gap + cell_column % across.run * across.grain;
        const uint held_row = min(from_row, pushed.from.height - 1u);
        const uint held_column = min(from_column, pushed.from.width - 1u);
        const bool inside = from_row == held_row && from_column == held_column;
        const uint channel = (first + job / cells) * SIDE;
        const uint pixel = picture * pushed.value.batch + held_row * pushed.value.row + held_column * pushed.value.column;
        const uint at = pushed.value.offset + pixel + channel * pushed.value.channel;
        ELEMENT found[SIDE];
        [ForceUnroll]
        for (uint i = 0u; i < SIDE; i++) {
            const bool present = filled_up || channel + i < pushed.from.channels;
            const ELEMENT read = value[at + (present ? i * pushed.value.channel : 0u)];
            found[i] = inside && present ? read : ELEMENT(0);
        }
        [ForceUnroll]
        for (uint i = 0u; i < SIDE; i++) {
            box[job * SIDE + i] = found[i];
        }
    }
}

void fill_biases(uint thread, uint first, uint parts) {
    for (uint job = thread; job < subgroups * channels_of_a_unit; job += lanes * subgroups) {
        const uint channel = (first + job / channels_of_a_unit) % parts * channels_of_a_unit + job % channels_of_a_unit;
        const uint held = min(channel, pushed.to.channels - 1u);
        biases[job] = TOTAL(bias[pushed.bias + held * pushed.bias_stride]);
    }
}

void copy_out(uint picture, uint channel, uint row, uint column, uint next_row, uint next_column, uint region) {
    for (uint piece = WaveGetLaneIndex(); piece < LINES * tile / pack; piece += lanes) {
        const uint plane = channel + piece * pack % tile / SIDE;
        const uint to_row = row + piece * pack / tile * next_row;
        const uint to_column = column + piece * pack % SIDE * next_column;
        if (plane >= pushed.to.channels || to_row >= pushed.to.height) {
            continue;
        }

        const uint line = (picture * pushed.to.channels + plane) * pushed.to.height + to_row;
        const uint start = line * pushed.to.width + to_column;
        RESULT values[pack];
        [ForceUnroll]
        for (uint i = 0u; i < pack; i++) {
            values[i] = staged[region + piece * pack + i];
        }
        if (has_tail) {
            const number scale = has_factor ? number(factor[pushed.factor + plane * pushed.factor_stride]) : number(1);
            const uint first = pushed.addend.offset + picture * pushed.addend.batch + plane * pushed.addend.channel + to_row * pushed.addend.row;
            [unroll]
            for (uint i = 0u; i < pack; i++) {
                const uint held_column = min(to_column + i * next_column, pushed.to.width - 1u);
                const number more = has_addend ? number(addend[first + held_column * pushed.addend.column]) : number(0);
                values[i] = RESULT(finished(number(values[i]), scale, more));
            }
        }
        if (to_column + (pack - 1u) * next_column < pushed.to.width) {
            [ForceUnroll]
            for (uint i = 0u; i < pack; i++) {
                result[start + i * next_column] = values[i];
            }
        } else {
            [ForceUnroll]
            for (uint i = 0u; i < pack; i++) {
                if (to_column + i * next_column < pushed.to.width) {
                    result[start + i * next_column] = values[i];
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(lanes, subgroups, 1)]
void convolve_tiles(uint3 group : SV_GroupID, uint thread : SV_GroupIndex) {
    const axis down = axis_of(rows, stride_down, dilation_down, apart_down, band_down, joined_down, box_height);
    const axis across = axis_of(columns, stride_across, dilation_across, apart_across, band_across, joined_across, box_width);
    const uint next_row = transposed ? stride_down : 1u;
    const uint next_column = transposed ? stride_across : 1u;
    const uint blocks_down = (pushed.to.height - 1u) / (LINES * next_row) + 1u;
    const uint blocks_across = (pushed.to.width - 1u) / (SIDE * next_column) + 1u;
    const uint blocks = pushed.pictures * blocks_down * blocks_across;
    const uint phases_down = min(next_row, pushed.to.height);
    const uint phases_across = min(next_column, pushed.to.width);
    const uint parts = (pushed.to.channels - 1u) / channels_of_a_unit + 1u;
    const uint units = phases_down * phases_across * parts;
    const uint channel_steps = rounds == 1u ? steps : (pushed.from.channels - 1u) / SIDE + 1u;

    const uint order = group.y * pushed.row + group.x;
    const uint block = order % blocks;
    const uint turn = order / blocks;
    const uint units_of_a_share = gathered ? units : parts;
    const uint turns_of_a_share = (units_of_a_share - 1u) / subgroups + 1u;
    const uint share = turn / turns_of_a_share;
    const uint first_unit = share * units_of_a_share + turn % turns_of_a_share * subgroups;
    const uint end = (share + 1u) * units_of_a_share;
    if (first_unit >= units) {
        return;
    }

    const uint picture = block / blocks_across / blocks_down;
    const uint y = block / blocks_across % blocks_down * LINES;
    const uint x = block % blocks_across * SIDE;
    const uint wave = WaveGetWaveIndex();
    const uint unit = first_unit + wave;
    const uint phase_down = unit / parts / phases_across;
    const uint phase_across = unit / parts % phases_across;
    const uint first_channel = unit % parts * channels_of_a_unit;

    uint tap_down = 0u;
    uint tap_across = 0u;
    uint shift = 0u;
    uint low_down = pushed.low_down;
    uint low_across = pushed.low_across;
    if (transposed) {
        tap_down = first_tap(phase_down, pushed.padding_down, stride_down, dilation_down, apart_down, rows);
        tap_across = first_tap(phase_across, pushed.padding_across, stride_across, dilation_across, apart_across, columns);
        if (gathered) {
            const uint cell_down = first_cell(phase_down, tap_down, pushed.padding_down, stride_down, dilation_down, down);
            const uint cell_across = first_cell(phase_across, tap_across, pushed.padding_across, stride_across, dilation_across, across);
            shift = (cell_down - low_down) * box_width + cell_across - low_across;
        } else {
            const uint group_down = share / phases_across;
            const uint group_across = share % phases_across;
            const uint from_down = first_tap(group_down, pushed.padding_down, stride_down, dilation_down, apart_down, rows);
            const uint from_across = first_tap(group_across, pushed.padding_across, stride_across, dilation_across, apart_across, columns);
            low_down = first_cell(group_down, from_down, pushed.padding_down, stride_down, dilation_down, down);
            low_across = first_cell(group_across, from_across, pushed.padding_across, stride_across, dilation_across, across);
        }
    }
    const bool always_down = down.taps % band_down == 0u && (!transposed || (rows % apart_down == 0u && apart_down == stride_down));
    const bool always_across = across.taps % band_across == 0u && (!transposed || (columns % apart_across == 0u && apart_across == stride_across));

    if (biased) {
        fill_biases(thread, first_unit, parts);
    }

    sum_tile sums[most_tiles][LINES];
    [ForceUnroll]
    for (uint k = 0u; k < most_tiles; k++) {
        [ForceUnroll]
        for (uint l = 0u; l < LINES; l++) {
            sums[k][l] = sum_tile(SUM(0));
        }
    }

    for (uint band_top = 0u; band_top < down.taps; band_top += band_down) {
        for (uint band_left = 0u; band_left < across.taps; band_left += band_across) {
            for (uint round = 0u; round < rounds; round++) {
                const uint first_step = round * steps;
                const uint count = min(steps, channel_steps - first_step);
                const uint from_row = y * down.step + low_down + band_top * down.gap;
                const uint from_column = x * across.step + low_across + band_left * across.gap;
                fill_box(thread, picture, from_row, from_column, first_step, count, down, across);
                GroupMemoryBarrierWithGroupSync();

#if defined(IN_PARTS)
                sum_tile parts[most_tiles][LINES];
                [ForceUnroll]
                for (uint k = 0u; k < most_tiles; k++) {
                    [ForceUnroll]
                    for (uint l = 0u; l < LINES; l++) {
                        parts[k][l] = sum_tile(SUM(0));
                    }
                }
#endif

                for (uint step = 0u; step < count && unit < end; step++) {
                    for (uint first = 0u; first < band_across; first += burst) {
                        [unroll]
                        for (uint j = 0u; j < burst; j++) {
                            const uint place_across = transposed ? across.taps - 1u - band_left - first - j : band_left + first + j;
                            const uint tap_column = tap_across + place_across * apart_across;
                            const bool has_column = always_across || (place_across < across.taps && tap_column < columns);
                            [unroll]
                            for (uint i = 0u; i < band_down; i++) {
                                const uint place_down = transposed ? down.taps - 1u - band_top - i : band_top + i;
                                const uint tap_row = tap_down + place_down * apart_down;
                                const bool has_row = always_down || (place_down < down.taps && tap_row < rows);
                                if (!has_row || !has_column) {
                                    continue;
                                }

                                value_tile values[LINES];
                                [ForceUnroll]
                                for (uint l = 0u; l < LINES; l++) {
                                    const uint cell_row = l * down.next_pixel + i * down.next_tap;
                                    const uint cell = (step * box_height + cell_row) * box_width + (first + j) * across.next_tap + shift;
                                    values[l] = value_tile.Load<CoopMatMatrixLayout.RowMajor>(box, cell * SIDE, across.next_pixel * SIDE);
                                }
                                [ForceUnroll]
                                for (uint k = 0u; k < most_tiles; k++) {
                                    if (k >= tiles) {
                                        continue;
                                    }

                                    const uint start = (first_channel / SIDE + k) * channel_steps + first_step + step;
                                    const uint at = ((start * rows + tap_row) * columns + tap_column) * tile;
                                    const weight_tile factors = weight_tile.Load<CoopMatMatrixLayout.ColumnMajor>(weight, at, SIDE);
                                    [ForceUnroll]
                                    for (uint l = 0u; l < LINES; l++) {
#if defined(IN_PARTS)
                                        parts[k][l] = coopMatMulAdd<SUM, false>(values[l], factors, parts[k][l]);
#else
                                        sums[k][l] = coopMatMulAdd<SUM, false>(values[l], factors, sums[k][l]);
#endif
                                    }
                                }
                            }
                        }
                    }
                }

#if defined(IN_PARTS)
                [ForceUnroll]
                for (uint k = 0u; k < most_tiles; k++) {
                    [ForceUnroll]
                    for (uint l = 0u; l < LINES; l++) {
                        sums[k][l] = sums[k][l] + parts[k][l];
                    }
                }
#endif

                const bool last = round + 1u == rounds && band_left + band_across >= across.taps && band_top + band_down >= down.taps;
                if (!last) {
                    GroupMemoryBarrierWithGroupSync();
                }
            }
        }
    }
    const bool is_idle = unit >= end;

    float first_factor = 1.0f;
    float second_factor = 1.0f;
    if (scaled) {
        const int exponent = max(int(value_exponent[0] + weight_exponent[0]) - 2 * int(top), -252);
        const bool is_lost = hides_nan && max(value_exponent[0], weight_exponent[0]) == of_no_number;
        first_factor = is_lost ? asfloat(0x7FC00000u) : power_of_two(exponent >> 1);
        second_factor = power_of_two(exponent - (exponent >> 1));
    }

    const uint row = y * next_row + phase_down;
    const uint column = x * next_column + phase_across;
    const uint region = wave * LINES * tile;
    [ForceUnroll]
    for (uint k = 0u; k < most_tiles; k++) {
        if (k >= tiles) {
            continue;
        }

        const uint channel = first_channel + k * SIDE;
        total_tile added = total_tile(TOTAL(0));
        if (biased) {
            added = total_tile.Load<CoopMatMatrixLayout.RowMajor>(biases, wave * channels_of_a_unit + k * SIDE, 0u);
        }
        total_tile totals[LINES];
        [ForceUnroll]
        for (uint l = 0u; l < LINES; l++) {
            totals[l] = total_tile(sums[k][l]);
            if (scaled) {
                totals[l] = totals[l] * TOTAL(first_factor) * TOTAL(second_factor);
            }
            if (biased) {
                totals[l] = totals[l] + added;
            }
#if defined(NEAREST_BFLOAT16)
            for (uint element = 0u; element < total_tile.GetLength(); element++) {
                totals[l][element] = nearest_bfloat16(totals[l][element]);
            }
#endif
        }

        const bool whole = channel + SIDE <= pushed.to.channels && row + LINES <= pushed.to.height && column + SIDE <= pushed.to.width;
        // RADV (Mesa 26.3.2) merges a sum with its rounding to float16, NoContraction or not, once the sum has a single use.
        if (straight && whole && (!has_tail || pushed.stores_tiles != 0u)) {
            const uint plane = (picture * pushed.to.channels + channel) * pushed.to.height;
            [ForceUnroll]
            for (uint l = 0u; l < LINES; l++) {
                if (is_idle) {
                    continue;
                }

                const uint at = (plane + row + l) * pushed.to.width + column;
                result_tile(totals[l]).Store<CoopMatMatrixLayout.ColumnMajor>(result, at, pushed.to.height * pushed.to.width);
            }
        } else {
            [ForceUnroll]
            for (uint l = 0u; l < LINES; l++) {
                result_tile(totals[l]).Store<CoopMatMatrixLayout.ColumnMajor>(staged, region + l * tile, SIDE);
            }
            GroupMemoryBarrierWithWaveSync();
            if (!is_idle) {
                copy_out(picture, channel, row, column, next_row, next_column, region);
            }
            GroupMemoryBarrierWithWaveSync();
        }
    }
}
