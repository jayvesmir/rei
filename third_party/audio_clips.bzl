filegroup(
    name = "clips",
    srcs = glob([
        "*.aac",
        "*.flac",
        "*.m4a",
        "*.mkv",
        "*.mov",
        "*.mp3",
        "*.mp4",
        "*.s16",
    ]),
    visibility = ["//visibility:public"],
)

exports_files(["flac_stereo16.flac"])
