RWStructuredBuffer<uint> numbers;

void declare_layers() {
    spirv_asm {
        OpCapability ShaderViewportIndexLayerEXT;
        OpExtension "SPV_EXT_shader_viewport_index_layer";
    };
}

[shader("compute")]
[numthreads(1, 1, 1)]
void layered(uint3 thread : SV_DispatchThreadID) {
    declare_layers();
    numbers[thread.x] = 1u;
}
