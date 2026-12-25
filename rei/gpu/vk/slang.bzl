"""Downloads Slang's API headers for //rei/gpu:vk, which loads the Slang library itself at run time.

MODULE.bazel pins the Slang version and the hash of every header.
"""

_HEADERS = [
    "slang.h",
    "slang-com-helper.h",
    "slang-com-ptr.h",
    "slang-deprecated.h",
    "slang-image-format-defs.h",
]

_BUILD = """\
load("@rules_cc//cc:cc_library.bzl", "cc_library")

cc_library(
    name = "slang_headers",
    include_prefix = "slang",

    hdrs = {headers},

    visibility = ["//visibility:public"],
)
"""

def _slang_headers_impl(rctx):
    for header in _HEADERS:
        if header not in rctx.attr.sha256:
            fail("slang_headers needs a sha256 for " + header)

        rctx.download(
            url = [
                "https://raw.githubusercontent.com/shader-slang/slang/v%s/include/%s" % (rctx.attr.version, header),
                "https://cdn.jsdelivr.net/gh/shader-slang/slang@v%s/include/%s" % (rctx.attr.version, header),
            ],
            output = header,
            sha256 = rctx.attr.sha256[header],
        )

    rctx.file("BUILD.bazel", _BUILD.format(headers = repr(_HEADERS)))

slang_headers = repository_rule(
    implementation = _slang_headers_impl,
    attrs = {
        "version": attr.string(mandatory = True),
        "sha256": attr.string_dict(mandatory = True),
    },
    doc = "Downloads pinned Slang API headers for //rei/gpu:vk.",
)
