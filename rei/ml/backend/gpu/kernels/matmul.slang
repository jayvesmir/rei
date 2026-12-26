import rei.ml.backend.gpu.kernels.element;

enum dense : uint {
    in_neither,
    in_columns,
    in_rows,
}

[vk::constant_id(0)] const uint rank = 0u;
[vk::constant_id(1)] const uint lanes = 64u;
[vk::constant_id(2)] const uint width = 64u;
[vk::constant_id(3)] const bool pinned = false;
[vk::constant_id(4)] const uint split = 1u;
[vk::constant_id(5)] const bool packs = false;
[vk::constant_id(6)] const uint block_rows = 1u;
[vk::constant_id(7)] const uint lane_columns = 1u;
[vk::constant_id(8)] const uint left_dense = 0u;
[vk::constant_id(9)] const uint right_dense = 0u;
[vk::constant_id(10)] const bool adds_in_parts = false;
[vk::constant_id(11)] const uint line = 32u;

struct operand {
    uint offset;
    uint row;
    uint column;
}

struct sizes {
    uint rows;
    uint inner;
    uint columns;
    uint row;
    uint across;
    operand left;
    operand right;
    uint blocks;
    uint layers;
    uint extents[max_rank];
    placement left_layers;
    placement right_layers;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> left;
StructuredBuffer<kind.stored> right;
RWStructuredBuffer<kind.stored> result;

static const uint burst = 8u;
static const uint quad = 4u;
static const uint subgroups = width / lanes;
static const uint tall = subgroups / split;
static const uint cells = block_rows * lane_columns;
static const uint block_columns = lane_columns * lanes;
static const uint threads_of_a_part = tall * lanes;
static const uint reads = block_columns * line / quad / threads_of_a_part;
static const uint packed_factors = packs ? split * line * block_columns : 1u;
static const uint partial_sums = split > 1u ? width * cells : 1u;

groupshared kind.value held[packed_factors > partial_sums ? packed_factors : partial_sums];

kind.value left_factor(uint first, uint row, uint turn) {
    const uint row_step = dense(left_dense) == dense.in_columns ? 1u : pushed.left.row;
    const uint turn_step = dense(left_dense) == dense.in_rows ? 1u : pushed.left.column;
    return kind.widen(left[first + row * row_step + turn * turn_step]);
}

kind.value right_factor(uint first, uint turn, uint column) {
    const uint turn_step = dense(right_dense) == dense.in_columns ? 1u : pushed.right.row;
    const uint column_step = dense(right_dense) == dense.in_rows ? 1u : pushed.right.column;
    return kind.widen(right[first + turn * turn_step + column * column_step]);
}

void pack(uint first, uint column, uint thread, uint part, uint base, uint count) {
    const bool is_down = dense(right_dense) == dense.in_columns;
    const uint down = is_down ? 1u : 0u;
    const uint across = 1u - down;
    kind.value taken[reads][quad];
    [unroll]
    for (uint n = 0u; n < reads; n++) {
        const uint number = n * threads_of_a_part + thread;
        const uint turn = is_down ? number / block_columns * quad : number / (block_columns / quad);
        const uint start = column + (is_down ? number % block_columns : number % (block_columns / quad) * quad);
        const uint last = quad - 1u;
        const bool is_whole = turn + last * down < count && start + last * across < pushed.columns;
        [unroll]
        for (uint u = 0u; u < quad; u++) {
            taken[n][u] = kind.value(0);
        }
        if (is_whole) {
            [unroll]
            for (uint u = 0u; u < quad; u++) {
                taken[n][u] = right_factor(first, base + turn + u * down, start + u * across);
            }
        } else {
            [unroll]
            for (uint u = 0u; u < last; u++) {
                if (turn + u * down < count && start + u * across < pushed.columns) {
                    taken[n][u] = right_factor(first, base + turn + u * down, start + u * across);
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint n = 0u; n < reads; n++) {
        const uint number = n * threads_of_a_part + thread;
        const uint turn = is_down ? number / block_columns * quad : number / (block_columns / quad);
        const uint start = is_down ? number % block_columns : number % (block_columns / quad) * quad;
        [unroll]
        for (uint u = 0u; u < quad; u++) {
            held[(part * line + turn + u * down) * block_columns + start + u * across] = taken[n][u];
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(width, 1, 1)]
[require(spirv_1_6, spvGroupNonUniform)]
void matmul(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    const uint number = group.y * pushed.row + group.x;
    const uint layer = rank > 0u ? number / pushed.blocks : 0u;
    const uint order = number - layer * pushed.blocks;
    if (order >= pushed.blocks || (rank > 0u && layer >= pushed.layers)) {
        return;
    }

    const uint subgroup = pinned ? WaveGetWaveIndex() : thread.x / lanes;
    const uint lane = pinned ? WaveGetLaneIndex() : thread.x % lanes;
    const uint part = subgroup / tall;
    const uint strip = subgroup % tall;
    const uint top = (order / pushed.across * tall + strip) * block_rows;
    const uint column = order % pushed.across * block_columns;
    const uint start = column + lane * lane_columns;
    const uint first_row = min(top, pushed.rows - block_rows);
    const uint first_column = packs ? start : min(start, pushed.columns - lane_columns);

    pair from = { pushed.left.offset, pushed.right.offset };
    if (rank > 0u) {
        from = place(layer, rank, pushed.extents, pushed.left_layers, pushed.right_layers);
    }
    const uint left_at = from.first + first_row * pushed.left.row;
    const uint right_at = from.second + first_column * pushed.right.column;

    const uint lines = (pushed.inner - 1u) / (split * line) + 1u;
    const uint first = split > 1u ? min(part * lines * line, pushed.inner) : 0u;
    const uint count = split > 1u ? min(lines * line, pushed.inner - first) : pushed.inner;
    const uint rounds = packs ? lines : 1u;

    kind.value sums[block_rows][lane_columns];
    [unroll]
    for (uint i = 0u; i < block_rows; i++) {
        [unroll]
        for (uint j = 0u; j < lane_columns; j++) {
            sums[i][j] = kind.value(0);
        }
    }

    for (uint round = 0u; round < rounds; round++) {
        const uint done = packs ? min(round * line, count) : 0u;
        const uint base = first + done;
        const uint length = packs ? min(count - done, line) : count;
        if (packs) {
            pack(from.second, column, strip * lanes + lane, part, base, length);
        }

        uint turn = 0u;
        for (; turn + burst <= length; turn += burst) {
            kind.value lefts[burst][block_rows];
            kind.value rights[burst][lane_columns];
            [unroll]
            for (uint u = 0u; u < burst; u++) {
                [unroll]
                for (uint j = 0u; j < lane_columns; j++) {
                    if (packs) {
                        rights[u][j] = held[(part * line + turn + u) * block_columns + lane * lane_columns + j];
                    } else {
                        rights[u][j] = right_factor(right_at, base + turn + u, j);
                    }
                }
                [unroll]
                for (uint i = 0u; i < block_rows; i++) {
                    lefts[u][i] = left_factor(left_at, i, base + turn + u);
                }
            }
            if (adds_in_parts) {
                [unroll]
                for (uint i = 0u; i < block_rows; i++) {
                    [unroll]
                    for (uint j = 0u; j < lane_columns; j++) {
                        kind.value part = lefts[0][i] * rights[0][j];
                        [unroll]
                        for (uint u = 1u; u < burst; u++) {
                            part += lefts[u][i] * rights[u][j];
                        }
                        sums[i][j] = sum_as_written(sums[i][j], part);
                    }
                }
            } else {
                [unroll]
                for (uint u = 0u; u < burst; u++) {
                    [unroll]
                    for (uint i = 0u; i < block_rows; i++) {
                        [unroll]
                        for (uint j = 0u; j < lane_columns; j++) {
                            sums[i][j] += lefts[u][i] * rights[u][j];
                        }
                    }
                }
            }
        }
        for (; turn < length; turn++) {
            [unroll]
            for (uint i = 0u; i < block_rows; i++) {
                const kind.value factor = left_factor(left_at, i, base + turn);
                [unroll]
                for (uint j = 0u; j < lane_columns; j++) {
                    if (packs) {
                        sums[i][j] += factor * held[(part * line + turn) * block_columns + lane * lane_columns + j];
                    } else {
                        sums[i][j] += factor * right_factor(right_at, base + turn, j);
                    }
                }
            }
        }
    }

    if (split > 1u) {
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint n = 0u; n < cells; n++) {
            held[(subgroup * cells + n) * lanes + lane] = sums[n / lane_columns][n % lane_columns];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint onto = layer * pushed.rows * pushed.columns + first_row * pushed.columns + first_column;
    [unroll]
    for (uint n = part; n < cells; n += split) {
        const uint i = n / lane_columns;
        const uint j = n % lane_columns;
        kind.value total = sums[i][j];
        if (split > 1u) {
            total = kind.value(0);
            [unroll]
            for (uint other = 0u; other < split; other++) {
                total += held[((other * tall + strip) * cells + n) * lanes + lane];
            }
        }
        const bool is_inside = top < pushed.rows && first_column + j < pushed.columns;
        if (is_inside && first_row + i >= top && first_column + j >= start) {
            result[onto + i * pushed.columns + j] = kind.narrow(total);
        }
    }
}
