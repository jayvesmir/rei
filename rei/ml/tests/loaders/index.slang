import rei.ml.vk.tensor;

[[vk::push_constant]] ConstantBuffer<tensor> source;

StructuredBuffer<uint4> indices;
RWStructuredBuffer<uint4> positions;
RWStructuredBuffer<uint> counts;

[shader("compute")]
[numthreads(64, 1, 1)]
void index(uint3 thread : SV_DispatchThreadID) {
    if (thread.x == 0u) {
        counts[0] = elements(source);
    }
    if (thread.x >= elements(source)) {
        return;
    }

    const uint4 at = indices[thread.x];
    const uint axes[tensor_max_rank] = { at.x, at.y, at.z, at.w, 0u, 0u, 0u, 0u };
    positions[thread.x] = uint4(flat(source, at.xy), flat(source, at.xyz), flat(source, at), flat(source, axes));
}
