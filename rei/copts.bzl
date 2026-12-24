CXXOPTS = select({
    "@platforms//os:windows": [
        "/std:c++23preview",
        "/utf-8",
    ],
    "//conditions:default": ["-std=c++23"],
})

SHADER_COMPILER = select({
    "//rei:linux_arm64": ["@platforms//:incompatible"],
    "//conditions:default": [],
})
