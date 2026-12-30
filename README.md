<img src="https://pbs.twimg.com/media/HUgZ9p9WwAAItax?format=jpg&name=4096x4096" width=33% align="left" alt="@ayanamiplushhh on X"/>

# Rei

This is meant to be a [boost](https://www.boost.org)-like monolithic library. I'm adapting stuff into it from my private libraries with nicer packaging via bazel.

## Using Rei

Until Rei is at a point where it would be actually useful in a Bzlmod registry, you can pull it into your project via a [git_override](https://bazel.build/rules/lib/globals/module#git_override) in your `MODULE.bazel`.

```starlark
bazel_dep(name = "rei")
bazel_dep(name = "platforms", version = "1.1.0")

git_override(
    module_name = "rei",
    remote = "https://github.com/jayvesmir/rei.git",
    commit = "<full hash>",
)
```

You can then link Rei's targets as `@rei//<target>`.  

If you want to link all parts of Rei at once, you can use the `@rei//rei:rei` target, or refer to it via just the package name `@rei//rei`.  

For a complete list of packages please look inside the [rei](rei/) directory.

### Build requirements
GCC 15, Clang 22 with libstdc++15 or clang 23, or MSVC 14.52.

#### C++23

Rei requires C++23 to build and link properly and in Bazel that still requires setting custom `cxxopts` in your target, you can do it with the options predefined in Rei, which work with Clang, GCC, and MSVC out of the box.

```starlark
load("@rei//rei:copts.bzl", "CXXOPTS")
...
cc_binary(
    ...
    deps = ["@rei//rei/core"],
    cxxopts = CXXOPTS
)
```

#### MacOS

Rei requires MacOS 26, you can tell Bazel to build for it with `--macos_minimum_os=26.0`.

## Dependencies
- [magic_enum](https://github.com/Neargye/magic_enum)
- [zmij](https://github.com/vitaut/zmij)
- [volk](https://github.com/zeux/volk)
- [SPIRV-Reflect](https://github.com/KhronosGroup/SPIRV-Reflect)
- [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools)
- [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers)
- [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross)
- [Slang](https://github.com/shader-slang/slang)
- [VulkanMemoryAllocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator)
- [aws-lc](https://github.com/aws/aws-lc)
- [highway](https://github.com/google/highway)
- [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)
- [libpng](https://github.com/pnggroup/libpng)
- [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo)
- [libavif](https://github.com/AOMediaCodec/libavif)
- [opus](https://github.com/xiph/opus)
- [brotli](https://github.com/google/brotli)
- [zlib](https://github.com/madler/zlib)
- [zstd](https://github.com/meta/zstd)
- [Native Shell](https://github.com/longbridge/nsh)

## Documentation

I don't enjoy writing documentation. The code tries its best to explain itself, and has comments where needed.  

You can use [bcc](https://github.com/kiron1/bazel-compile-commands) or any other tool to generate a compilation database for your LSP.

## AI disclosure

A large portion of the code in this repository is generated using coding agents (mainly using the [Claude Code](https://claude.com/product/claude-code) harness) pulling it from my private projects and structuring it into this repository.  

I still look at and test the code written by the agents to verify it's functionality ***and merit***.
