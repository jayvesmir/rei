import rei.ml.backend.gpu.kernels.element;

enum step_kind : uint {
    unary,
    binary,
    comparison,
    select,
}

enum fold_kind : uint {
    none,
    sum,
    max,
}

static const uint most_inputs = 8u;
static const uint most_steps = 16u;
static const uint most_axes = 4u;
static const uint most_operands = 3u;
static const uint most_at_once = 8u;

[vk::constant_id(0)] const uint rank = 1u;
[vk::constant_id(1)] const uint inputs = 1u;
[vk::constant_id(2)] const uint steps = 1u;
[vk::constant_id(3)] const uint in_place = 0u;
[vk::constant_id(4)] const uint fold = 0u;
[vk::constant_id(5)] const uint folded_axis = 0u;
[vk::constant_id(6)] const uint most_joined = 128u;
[vk::constant_id(7)] const uint step_0 = 0u;
[vk::constant_id(8)] const uint step_1 = 0u;
[vk::constant_id(9)] const uint step_2 = 0u;
[vk::constant_id(10)] const uint step_3 = 0u;
[vk::constant_id(11)] const uint step_4 = 0u;
[vk::constant_id(12)] const uint step_5 = 0u;
[vk::constant_id(13)] const uint step_6 = 0u;
[vk::constant_id(14)] const uint step_7 = 0u;
[vk::constant_id(15)] const uint step_8 = 0u;
[vk::constant_id(16)] const uint step_9 = 0u;
[vk::constant_id(17)] const uint step_10 = 0u;
[vk::constant_id(18)] const uint step_11 = 0u;
[vk::constant_id(19)] const uint step_12 = 0u;
[vk::constant_id(20)] const uint step_13 = 0u;
[vk::constant_id(21)] const uint step_14 = 0u;
[vk::constant_id(22)] const uint step_15 = 0u;

struct source {
    uint offset;
    uint strides[most_axes];
}

struct sizes {
    uint count;
    uint row;
    uint zeros[most_operands];
    uint folded;
    uint pieces;
    uint extents[most_axes];
    source sources[most_inputs];
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

StructuredBuffer<float> input_0;
StructuredBuffer<float> input_1;
StructuredBuffer<float> input_2;
StructuredBuffer<float> input_3;
StructuredBuffer<float> input_4;
StructuredBuffer<float> input_5;
StructuredBuffer<float> input_6;
StructuredBuffer<float> input_7;
RWStructuredBuffer<float> result;

uint word_of(uint step) {
    switch (step) {
    case 0u:
        return step_0;
    case 1u:
        return step_1;
    case 2u:
        return step_2;
    case 3u:
        return step_3;
    case 4u:
        return step_4;
    case 5u:
        return step_5;
    case 6u:
        return step_6;
    case 7u:
        return step_7;
    case 8u:
        return step_8;
    case 9u:
        return step_9;
    case 10u:
        return step_10;
    case 11u:
        return step_11;
    case 12u:
        return step_12;
    case 13u:
        return step_13;
    case 14u:
        return step_14;
    default:
        return step_15;
    }
}

float load(uint input, uint at) {
    switch (input) {
    case 0u:
        return input_0[at];
    case 1u:
        return input_1[at];
    case 2u:
        return input_2[at];
    case 3u:
        return input_3[at];
    case 4u:
        return input_4[at];
    case 5u:
        return input_5[at];
    case 6u:
        return input_6[at];
    default:
        return input_7[at];
    }
}

float as_if_loaded(float value, uint operand) {
    return asfloat(asuint(value) + pushed.zeros[operand]);
}

float compute(uint index, uint at[most_inputs]) {
    float values[most_inputs + most_steps];
    [unroll]
    for (uint i = 0u; i < inputs; i++) {
        values[i] = ((in_place >> i) & 1u) != 0u ? result[index] : load(i, at[i]);
    }

    [unroll]
    for (uint i = 0u; i < steps; i++) {
        const uint word = word_of(i);
        const uint operation = (word >> 4u) & 0xFu;
        const float first = as_if_loaded(values[(word >> 8u) & 0xFFu], 0u);
        const float second = as_if_loaded(values[(word >> 16u) & 0xFFu], 1u);
        const float third = as_if_loaded(values[word >> 24u], 2u);
        float made;
        switch (step_kind(word & 0xFu)) {
        case step_kind.unary:
            made = apply<float>(unary_operation(operation), first, 0.0);
            break;
        case step_kind.binary:
            made = apply<float>(binary_operation(operation), first, second);
            break;
        case step_kind.comparison:
            made = holds<float>(comparison_operation(operation), first, second) ? 1.0 : 0.0;
            break;
        default:
            made = first != 0.0 ? second : third;
            break;
        }
        values[most_inputs + i] = made;
    }
    return as_if_loaded(values[most_inputs + steps - 1u], 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void chain(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    uint place[most_axes];
    uint rest = index;
    [unroll]
    for (uint axis = rank - 1u; axis > 0u; axis--) {
        const uint outer = rest / pushed.extents[axis];
        place[axis] = rest - outer * pushed.extents[axis];
        rest = outer;
    }
    place[0] = rest;

    uint at[most_inputs];
    uint strides[most_inputs];
    [unroll]
    for (uint i = 0u; i < inputs; i++) {
        at[i] = pushed.sources[i].offset;
        [unroll]
        for (uint axis = 0u; axis < rank; axis++) {
            at[i] += place[axis] * pushed.sources[i].strides[axis];
        }
        strides[i] = pushed.pieces * pushed.sources[i].strides[folded_axis];
    }

    const bool folds = fold_kind(fold) != fold_kind.none;
    const uint burst = folds ? most_at_once : 1u;
    const uint joins = folds ? min((pushed.folded - 1u - place[folded_axis]) / pushed.pieces, most_joined - 1u) : 0u;
    float total = 0.0;
    for (uint first = 0u; first <= joins; first += burst) {
        float found[most_at_once];
        [unroll]
        for (uint k = 0u; k < burst; k++) {
            uint there[most_inputs];
            [unroll]
            for (uint i = 0u; i < inputs; i++) {
                there[i] = at[i] + min(first + k, joins) * strides[i];
            }
            found[k] = compute(index, there);
        }
        [unroll]
        for (uint k = 0u; k < burst; k++) {
            if (first + k == 0u) {
                total = found[k];
            } else if (first + k <= joins) {
                total = fold_kind(fold) == fold_kind.sum ? total + found[k] : max(total, found[k]);
            }
        }
    }
    result[index] = total;
}
