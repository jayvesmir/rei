load("@rules_cc//cc:cc_library.bzl", "cc_library")

cc_library(
    name = "spirv_cross",
    include_prefix = "spirv_cross",

    srcs = [
        "spirv_cfg.cpp",
        "spirv_cross.cpp",
        "spirv_cross_parsed_ir.cpp",
        "spirv_glsl.cpp",
        "spirv_msl.cpp",
        "spirv_parser.cpp",
    ],

    hdrs = [
        "GLSL.std.450.h",
        "NonSemanticShaderDebugInfo100.h",
        "spirv.hpp",
        "spirv_cfg.hpp",
        "spirv_common.hpp",
        "spirv_cross.hpp",
        "spirv_cross_containers.hpp",
        "spirv_cross_error_handling.hpp",
        "spirv_cross_parsed_ir.hpp",
        "spirv_glsl.hpp",
        "spirv_msl.hpp",
        "spirv_parser.hpp",
    ],

    copts = ["-w"],

    visibility = ["//visibility:public"],
)
