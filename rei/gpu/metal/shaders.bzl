load("@rules_cc//cc:cc_library.bzl", "cc_library")

def _metal_text_impl(ctx):
    arguments = ctx.actions.args()
    arguments.add("--namespace", ctx.attr.namespace)
    arguments.add("--output", ctx.outputs.out)

    modules = []
    for name, target in ctx.attr.modules.items():
        files = target[DefaultInfo].files.to_list()
        if len(files) != 1:
            fail("'%s' is %s with %d files, and a shader is one SPIR-V module" % (name, target.label, len(files)))

        arguments.add(name)
        arguments.add(files[0])
        modules.append(files[0])

    ctx.actions.run(
        executable = ctx.executable._tool,
        arguments = [arguments],
        inputs = modules,
        outputs = [ctx.outputs.out],
        mnemonic = "MetalText",
        progress_message = "Converting SPIR-V to Metal's language for %{output}",
    )

    return [DefaultInfo(files = depset([ctx.outputs.out]))]

_metal_text = rule(
    implementation = _metal_text_impl,
    attrs = {
        "modules": attr.string_keyed_label_dict(allow_files = True, mandatory = True),
        "namespace": attr.string(mandatory = True),
        "out": attr.output(mandatory = True),
        "_tool": attr.label(default = "//rei/gpu:metal_text", executable = True, cfg = "exec"),
    },
)

def metal_shaders(name, modules, namespace = None, out = None, **kwargs):
    """Generates a C++ header with compute shaders in Metal's language, converted from their SPIR-V.

    The header holds `texts`, an array of rei::gpu::metal::shader_text in the order of modules, whose
    specialization constants stay open: metal::specialized() fills them in for a pipeline. Pushed constants are
    buffer 0, and binding b of set 0 is buffer b + 1. A module that Metal can't hold (64-bit floats, cooperative
    matrices other than 8x8 of 16 or 32-bit floats) stops the build. The target is a cc_library to depend on; the
    header is included by its path from the workspace root.

    Args:
        name: the cc_library's name.
        modules: for each shader's name a SPIR-V module with one compute shader, such as a slang_spirv target.
        namespace: the header's namespace, "shaders::<name>" by default.
        out: the header's path in the package, "<name>.hpp" by default.
        **kwargs: passed to both targets, for visibility, tags and testonly.
    """
    header = out or name + ".hpp"

    _metal_text(
        name = name + "_header",
        modules = modules,
        namespace = namespace or "shaders::" + name,
        out = header,
        target_compatible_with = ["@platforms//os:macos"],
        **kwargs
    )

    cc_library(
        name = name,
        hdrs = [header],
        deps = [Label("//rei/gpu:metal")],
        target_compatible_with = ["@platforms//os:macos"],
        **kwargs
    )
