import rei.ml.vk.kernels.element;

enum operation : uint {
    add,
    subtract,
    multiply,
    divide,
    maximum,
    minimum,
}

[vk::constant_id(0)] const uint chosen = 0u;
[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const bool left_in_place = false;
[vk::constant_id(3)] const bool right_in_place = false;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement left;
    placement right;
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> left;
StructuredBuffer<kind.stored> right;
RWStructuredBuffer<kind.stored> result;

T apply<T : __BuiltinArithmeticType>(T a, T b) {
    switch (operation(chosen)) {
    case operation.add:
        return a + b;
    case operation.subtract:
        return a - b;
    case operation.multiply:
        return a * b;
    case operation.divide:
        return a / b;
    case operation.maximum:
        return max(a, b);
    default:
        return min(a, b);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void binary(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.left, pushed.right);
    const kind.value a = kind.widen(left_in_place ? result[index] : left[at.first]);
    const kind.value b = kind.widen(right_in_place ? result[index] : right[at.second]);
    result[index] = kind.narrow(apply<kind.value>(a, b));
}
