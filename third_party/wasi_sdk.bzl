package(default_visibility = ["//visibility:public"])

exports_files(glob(["bin/*"]))

filegroup(
    name = "clang",
    srcs = [
        "bin/clang",
        "bin/clang++",
        "bin/clang-cpp",
    ] + glob(
        [
            "bin/clang-2*",
            "lib/*.dylib",
            "lib/*.so*",
        ],
        allow_empty = True,
    ),
)

filegroup(
    name = "ld",
    srcs = [
        "bin/ld.lld",
        "bin/lld",
        "bin/wasm-ld",
    ],
)

filegroup(
    name = "ar",
    srcs = ["bin/llvm-ar"],
)

filegroup(
    name = "as",
    srcs = ["bin/clang"],
)

filegroup(
    name = "dwp",
    srcs = ["bin/llvm-dwp"],
)

filegroup(
    name = "objcopy",
    srcs = ["bin/llvm-objcopy"],
)

filegroup(
    name = "strip",
    srcs = ["bin/llvm-strip"],
)

filegroup(
    name = "extra_config_site",
    srcs = [],
)

filegroup(
    name = "cxx_builtin_include",
    srcs = ["lib/clang/23/include"],
)

filegroup(
    name = "include",
    srcs = glob(["lib/clang/23/include/**"]),
)

filegroup(
    name = "lib",
    srcs = glob(["lib/clang/23/lib/**"]),
)

alias(
    name = "lib_legacy",
    actual = ":lib",
)

[
    filegroup(
        name = absent,
        srcs = [],
    )
    for absent in [
        "bin/clangd",
        "bin/llvm-cov",
        "bin/llvm-libtool-darwin",
        "bin/llvm-profdata",
        "lib/libomp.so",
    ]
]
