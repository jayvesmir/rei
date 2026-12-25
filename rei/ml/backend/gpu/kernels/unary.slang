import rei.ml.backend.gpu.kernels.element;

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
    result[index] = kind.narrow(apply<kind.value>(unary_operation(chosen), kind.widen(taken), kind.value(slope)));
}
