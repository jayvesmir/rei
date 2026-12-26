using namespace linalg;

[vk::constant_id(0)] const uint lanes = 32u;
[vk::constant_id(1)] const uint width = 32u;
[vk::constant_id(2)] const uint band = 1u;
[vk::constant_id(3)] const bool left_by_columns = false;
[vk::constant_id(4)] const bool right_by_columns = false;
[vk::constant_id(5)] const bool stacked = false;

struct sizes {
    uint inner;
    uint columns;
    uint row;
    uint across;
    uint down;
    uint layers;
    uint left_step;
    uint right_step;
    uint result_step;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias left_tile = CoopMat<ELEMENT, MemoryScope.Subgroup, TILE_ROWS, TILE_INNER, CoopMatMatrixUse.MatrixA>;
typealias right_tile = CoopMat<ELEMENT, MemoryScope.Subgroup, TILE_INNER, TILE_COLUMNS, CoopMatMatrixUse.MatrixB>;
typealias sum_tile = CoopMat<SUM, MemoryScope.Subgroup, TILE_ROWS, TILE_COLUMNS, CoopMatMatrixUse.MatrixAccumulator>;
typealias result_tile = CoopMat<RESULT, MemoryScope.Subgroup, TILE_ROWS, TILE_COLUMNS, CoopMatMatrixUse.MatrixAccumulator>;

StructuredBuffer<ELEMENT> left;
StructuredBuffer<ELEMENT> right;
RWStructuredBuffer<RESULT> result;

#if defined(SPLITS)
static const uint split = width / lanes;
static const uint tiles = ROWS * COLUMNS;
static const uint tile = TILE_ROWS * TILE_COLUMNS;

groupshared SUM held[split > 1u ? split * tiles * tile : 1u];
#endif

[ForceInline]
uint begin_of(uint part) {
#if defined(SPLITS)
    const uint of_a_turn = UNROLL * TILE_INNER;
    return part * ((pushed.inner / of_a_turn - 1u) / split + 1u) * of_a_turn;
#else
    return 0u;
#endif
}

[ForceInline]
uint end_of(uint part) {
#if defined(SPLITS)
    return min(begin_of(part + 1u), pushed.inner);
#else
    return pushed.inner;
#endif
}

float nearest_bfloat16(float value) {
    const uint bits = asuint(value);
    const uint rounded = (bits + 0x7FFFu + ((bits >> 16u) & 1u)) & 0xFFFF0000u;
    return asfloat((bits & 0x7FFFFFFFu) > 0x7F800000u ? 0x7FC00000u : rounded);
}

[shader("compute")]
[numthreads(width, 1, 1)]
void matmul(uint3 group : SV_GroupID) {
    const uint number = group.y * pushed.row + group.x;
    const uint blocks = pushed.down * pushed.across;
    if (number >= (stacked ? blocks * pushed.layers : blocks)) {
        return;
    }

    const uint layer = stacked ? number / blocks : 0u;
    const uint left_first = layer * pushed.left_step;
    const uint right_first = layer * pushed.right_step;
    const uint result_first = layer * pushed.result_step;

    const uint order = number - layer * blocks;
    const uint first = order / (band * pushed.across) * band;
    const uint height = min(band, pushed.down - first);
    const uint within = order - first * pushed.across;
    const uint subgroups = width / lanes;
    const uint top = (first + within % height) * ROWS * TILE_ROWS;
#if defined(SPLITS)
    const uint start = within / height * COLUMNS * TILE_COLUMNS;
    const uint part = split > 1u ? WaveGetWaveIndex() : 0u;
#else
    const uint start = (within / height * subgroups + WaveGetWaveIndex()) * COLUMNS * TILE_COLUMNS;
    const uint part = 0u;
#endif

    sum_tile sums[ROWS][COLUMNS];
    [ForceUnroll]
    for (uint i = 0u; i < ROWS; i++) {
        [ForceUnroll]
        for (uint j = 0u; j < COLUMNS; j++) {
            sums[i][j] = sum_tile(SUM(0));
        }
    }

    for (uint k = begin_of(part); k < end_of(part); k += UNROLL * TILE_INNER) {
        left_tile lefts[UNROLL][ROWS];
        [ForceUnroll]
        for (uint i = 0u; i < ROWS; i++) {
            [ForceUnroll]
            for (uint u = 0u; u < UNROLL; u++) {
                if (left_by_columns) {
                    const uint rows = pushed.down * ROWS * TILE_ROWS;
                    const uint at = left_first + (k + u * TILE_INNER) * rows + top + i * TILE_ROWS;
                    lefts[u][i] = left_tile.Load<CoopMatMatrixLayout.ColumnMajor>(left, at, rows);
                } else {
                    const uint at = left_first + (top + i * TILE_ROWS) * pushed.inner + k + u * TILE_INNER;
                    lefts[u][i] = left_tile.Load<CoopMatMatrixLayout.RowMajor>(left, at, pushed.inner);
                }
            }
        }

        right_tile rights[UNROLL][COLUMNS];
        [ForceUnroll]
        for (uint j = 0u; j < COLUMNS; j++) {
            [ForceUnroll]
            for (uint u = 0u; u < UNROLL; u++) {
                rights[u][j] = right_tile(ELEMENT(0));
                if (right_by_columns) {
                    const uint at = right_first + (start + j * TILE_COLUMNS) * pushed.inner + k + u * TILE_INNER;
                    rights[u][j] = right_tile.Load<CoopMatMatrixLayout.ColumnMajor>(right, at, pushed.inner);
                }
            }
        }

#if defined(IN_PARTS)
        sum_tile pairs[ROWS][COLUMNS];
#endif
        [ForceUnroll]
        for (uint u = 0u; u < UNROLL; u++) {
            if (!right_by_columns) {
                [ForceUnroll]
                for (uint j = 0u; j < COLUMNS; j++) {
                    const uint at = right_first + (k + u * TILE_INNER) * pushed.columns + start + j * TILE_COLUMNS;
                    rights[u][j] = right_tile.Load<CoopMatMatrixLayout.RowMajor>(right, at, pushed.columns);
                }
            }

            [ForceUnroll]
            for (uint i = 0u; i < ROWS; i++) {
                [ForceUnroll]
                for (uint j = 0u; j < COLUMNS; j++) {
#if defined(IN_PARTS)
                    const sum_tile eight = coopMatMulAdd<SUM, false>(lefts[u][i], rights[u][j], sum_tile(SUM(0)));
                    if (u % 2u == 0u) {
                        pairs[i][j] = eight;
                    } else {
                        sums[i][j] = sums[i][j] + (pairs[i][j] + eight);
                    }
#else
                    sums[i][j] = coopMatMulAdd<SUM, false>(lefts[u][i], rights[u][j], sums[i][j]);
#endif
                }
            }
        }
    }

#if defined(SPLITS)
    if (split > 1u) {
        [ForceUnroll]
        for (uint n = 0u; n < tiles; n++) {
            sums[n / COLUMNS][n % COLUMNS].Store<CoopMatMatrixLayout.RowMajor>(held, (part * tiles + n) * tile, TILE_COLUMNS);
        }
        GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint n = 0u; n < tiles; n++) {
            if (n % split != part) {
                continue;
            }

            sum_tile total = sum_tile(SUM(0));
            [unroll]
            for (uint other = 0u; other < split; other++) {
                total = total + sum_tile.Load<CoopMatMatrixLayout.RowMajor>(held, (other * tiles + n) * tile, TILE_COLUMNS);
            }
            sums[n / COLUMNS][n % COLUMNS] = total;
        }
    }
#endif

    [ForceUnroll]
    for (uint i = 0u; i < ROWS; i++) {
        [ForceUnroll]
        for (uint j = 0u; j < COLUMNS; j++) {
#if defined(SPLITS)
            if ((i * COLUMNS + j) % split != part) {
                continue;
            }

#endif
#if defined(NEAREST_BFLOAT16)
            for (uint element = 0u; element < sum_tile.GetLength(); element++) {
                sums[i][j][element] = nearest_bfloat16(sums[i][j][element]);
            }
#endif
            const uint at = result_first + (top + i * TILE_ROWS) * pushed.columns + start + j * TILE_COLUMNS;
            result_tile(sums[i][j]).Store<CoopMatMatrixLayout.RowMajor>(result, at, pushed.columns);
        }
    }
}
