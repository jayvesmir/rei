import rei.ml.vk.kernels.element;

enum operation : uint {
    exp,
    log,
    sqrt,
    reciprocal,
    tanh,
    sigmoid,
    relu,
    leaky_relu,
    absolute,
}

[vk::constant_id(0)] const uint chosen = 0u;
[vk::constant_id(1)] const uint rank = 1u;
[vk::constant_id(2)] const bool in_place = false;

struct sizes {
    uint count;
    uint row;
    uint extents[max_rank];
    placement source;
    uint slope[2];
}

[[vk::push_constant]] ConstantBuffer<sizes> pushed;

typealias kind = ELEMENT;

StructuredBuffer<kind.stored> source;
RWStructuredBuffer<kind.stored> result;

#if !defined(NO_FUNCTIONS)
T logistic<T : __BuiltinFloatingPointType>(T x) {
    const T decay = exp(-abs(x));
    return (x < T(0) ? decay : T(1)) / (T(1) + decay);
}

T hyperbolic_tangent<T : __BuiltinFloatingPointType>(T x) {
    const T square = x * x;
    T series = T(62.0 / 2835.0);
    series = T(17.0 / 315.0) - square * series;
    series = T(2.0 / 15.0) - square * series;
    series = T(1.0 / 3.0) - square * series;
    return abs(x) < T(0.25) ? x - x * square * series : tanh(x);
}
#endif

T apply<T : __BuiltinFloatingPointType>(T x, T slope) {
    switch (operation(chosen)) {
#if !defined(NO_FUNCTIONS)
    case operation.exp:
        return exp(x);
    case operation.log:
        return log(x);
    case operation.tanh:
        return hyperbolic_tangent(x);
    case operation.sigmoid:
        return logistic(x);
#endif
    case operation.sqrt:
        return sqrt(x);
    case operation.reciprocal:
        return T(1) / x;
    case operation.relu:
        return x < T(0) ? T(0) : x;
    case operation.leaky_relu:
        return x > T(0) ? x : x * slope;
    case operation.absolute:
        return abs(x);
    default:
        return x;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void unary(uint3 thread : SV_DispatchThreadID) {
    const uint index = thread.y * pushed.row + thread.x;
    if (index >= pushed.count) {
        return;
    }

    const pair at = place(index, rank, pushed.extents, pushed.source, pushed.source);
#if defined(NO_FUNCTIONS)
    const double slope = asdouble(pushed.slope[0], pushed.slope[1]);
#else
    const float slope = float64_bits.widen(uint2(pushed.slope[0], pushed.slope[1]));
#endif
    const kind.stored taken = in_place ? result[index] : source[at.first];
    result[index] = kind.narrow(apply<kind.value>(kind.widen(taken), kind.value(slope)));
}
