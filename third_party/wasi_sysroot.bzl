filegroup(
    name = "sysroot",
    srcs = glob([
        "include/c++/**",
        "include/wasm32-wasip1/**",
        "lib/wasm32-wasip1/**",
    ]),
    visibility = ["//visibility:public"],
)

exports_files(
    glob(["lib/wasm32-wasip1/**/*.a"]),
    visibility = ["//visibility:public"],
)
