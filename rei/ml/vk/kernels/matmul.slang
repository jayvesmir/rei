import rei.ml.vk.kernels.element;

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
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> left;
StructuredBuffer<kind.stored> right;
RWStructuredBuffer<kind.stored> result;

static const uint side = 8u;
static const uint block = 4u;

[shader("compute")]
[numthreads(side, side, 1)]
void matmul(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) {
    const uint order = group.y * pushed.row + group.x;
    const uint top = (order / pushed.across * side + thread.y) * block;
    const uint start = (order % pushed.across * side + thread.x) * block;
    if (top >= pushed.rows || start >= pushed.columns) {
        return;
    }

    kind.value sums[block][block];
    [ForceUnroll]
    for (uint i = 0u; i < block; i++) {
        [ForceUnroll]
        for (uint j = 0u; j < block; j++) {
            sums[i][j] = kind.value(0);
        }
    }

    for (uint k = 0u; k < pushed.inner; k++) {
        kind.value lefts[block];
        kind.value rights[block];
        [ForceUnroll]
        for (uint i = 0u; i < block; i++) {
            const uint row = min(top + i, pushed.rows - 1u);
            lefts[i] = kind.widen(left[pushed.left.offset + row * pushed.left.row + k * pushed.left.column]);
        }
        [ForceUnroll]
        for (uint j = 0u; j < block; j++) {
            const uint column = min(start + j, pushed.columns - 1u);
            rights[j] = kind.widen(right[pushed.right.offset + k * pushed.right.row + column * pushed.right.column]);
        }

        [ForceUnroll]
        for (uint i = 0u; i < block; i++) {
            [ForceUnroll]
            for (uint j = 0u; j < block; j++) {
                sums[i][j] += lefts[i] * rights[j];
            }
        }
    }

    [ForceUnroll]
    for (uint i = 0u; i < block; i++) {
        [ForceUnroll]
        for (uint j = 0u; j < block; j++) {
            if (top + i < pushed.rows && start + j < pushed.columns) {
                result[(top + i) * pushed.columns + start + j] = kind.narrow(sums[i][j]);
            }
        }
    }
}
