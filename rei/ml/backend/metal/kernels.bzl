"""The kernels in Metal's language: those of //rei/ml:backend/gpu/kernels.bzl whose types Metal has."""

load("//rei/ml:backend/gpu/kernels.bzl", "KERNELS")

_MATRICES_OF = ["BFloat16", "float", "float16_t", "half"]

def _has_types_of(defines):
    side = defines.get("SIDE", defines.get("TILE_ROWS"))
    has_matrices = side == None or (side == "8" and defines["ELEMENT"] in _MATRICES_OF)

    return has_matrices and defines.get("ELEMENT") != "plain<double>" and "WHOLE" not in defines

METAL_MODULES = {
    "%s/%d" % (kernel, number): ":" + "_".join([kernel, variant, "spirv"])
    for kernel, variants in KERNELS.items()
    for number, (variant, defines) in enumerate(variants.items())
    if _has_types_of(defines)
}
