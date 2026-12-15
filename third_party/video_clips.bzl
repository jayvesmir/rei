filegroup(
    name = "clips",
    srcs = glob([
        "*.config",
        "*.framemd5",
        "*.headers",
        "*.mkv",
        "*.mp4",
        "*.packets",
        "*.webm",
    ]),
    visibility = ["//visibility:public"],
)

exports_files(["av1_8bit.mp4"])
