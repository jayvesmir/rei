package(default_visibility = ["//visibility:public"])

filegroup(
    name = "slangc",
    srcs = glob(
        [
            "bin/slangc",
            "bin/slangc.exe",
        ],
        allow_empty = True,
    ),
)

filegroup(
    name = "libraries",
    srcs = glob(
        [
            "bin/*.dll",
            "lib/*.dylib",
            "lib/*.so*",
        ],
        allow_empty = True,
    ),
)
