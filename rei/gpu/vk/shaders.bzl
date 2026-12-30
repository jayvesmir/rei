load("@rules_cc//cc:cc_library.bzl", "cc_library")

def _include_root(file):
    parts = [part for part in [file.root.path, file.owner.workspace_root] if part]
    return "/".join(parts) or "."

def _slang_spirv_impl(ctx):
    arguments = ctx.actions.args()
    arguments.add(ctx.file.src)
    arguments.add("-target", "spirv")
    arguments.add("-fvk-use-entrypoint-name")
    arguments.add("-matrix-layout-column-major")
    arguments.add_all(ctx.files.deps, map_each = _include_root, before_each = "-I", uniquify = True)
    arguments.add_all(["-D%s=%s" % (name, value) for name, value in ctx.attr.defines.items()])
    arguments.add_all(ctx.attr.opts)
    arguments.add("-o", ctx.outputs.out)

    ctx.actions.run(
        executable = ctx.executable._slangc,
        arguments = [arguments],
        inputs = [ctx.file.src] + ctx.files.deps,
        tools = ctx.files._libraries,
        outputs = [ctx.outputs.out],
        mnemonic = "SlangSpirv",
        progress_message = "Compiling %{input} to SPIR-V",
    )

    return [DefaultInfo(files = depset([ctx.outputs.out]))]

slang_spirv = rule(
    implementation = _slang_spirv_impl,
    doc = """Compiles a Slang module to SPIR-V, for vk_shaders to take as one of its srcs or variants.

    Every entry point keeps its own name, and matrices are column-major. The compiler is Slang's release
    for the machine that runs the build, fetched when the first such target is built. The modules in deps
    are imported by their path from their repository's root: //rei/ml:vk_slang is `import rei.ml.vk.tensor;`.
    defines are macros: {"TILE": "16"} compiles as if the source began with `#define TILE 16`. opts are
    further options for slangc, after rei's own: ["-g"] keeps the source and its names for RenderDoc.""",
    attrs = {
        "src": attr.label(allow_single_file = [".slang"], mandatory = True),
        "out": attr.output(mandatory = True),
        "deps": attr.label_list(allow_files = [".slang"]),
        "defines": attr.string_dict(),
        "opts": attr.string_list(),
        "_slangc": attr.label(
            default = "//rei/gpu:slangc",
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_libraries": attr.label(default = "//rei/gpu:slang_libraries", allow_files = True, cfg = "exec"),
    },
)

def _module_of(variant, target):
    files = target[DefaultInfo].files.to_list()
    if len(files) != 1:
        fail("variant '%s' is %s with %d files, and a variant is one SPIR-V module" %
             (variant, target.label, len(files)))

    return files[0]

def _vk_interface_impl(ctx):
    arguments = ctx.actions.args()
    arguments.add("--namespace", ctx.attr.namespace)
    arguments.add("--output", ctx.outputs.out)
    if ctx.attr.words:
        arguments.add("--words", ctx.attr.words)
        arguments.add("--include", ctx.attr.include)
    arguments.add_all(ctx.attr.entry_points, before_each = "--entry")
    arguments.add_all(ctx.files.srcs)

    modules = list(ctx.files.srcs)
    for variant, target in ctx.attr.variants.items():
        module = _module_of(variant, target)
        arguments.add("--variant", variant)
        arguments.add(module)
        modules.append(module)

    ctx.actions.run(
        executable = ctx.executable._tool,
        arguments = [arguments],
        inputs = modules,
        outputs = [ctx.outputs.out],
        mnemonic = "VkInterface",
        progress_message = "Generating the shader interface %{output}",
    )

    return [DefaultInfo(files = depset([ctx.outputs.out]))]

_vk_interface = rule(
    implementation = _vk_interface_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = True),
        "variants": attr.string_keyed_label_dict(allow_files = True),
        "entry_points": attr.string_list(),
        "namespace": attr.string(mandatory = True),
        "words": attr.string(),
        "include": attr.string(),
        "out": attr.output(mandatory = True),
        "_tool": attr.label(default = "//rei/gpu:vk_interface", executable = True, cfg = "exec"),
    },
)

def _spirv_table_impl(ctx):
    arguments = ctx.actions.args()
    arguments.add("--namespace", ctx.attr.namespace)
    arguments.add("--include", ctx.attr.include)
    arguments.add("--output", ctx.outputs.out)

    modules = []
    kernels = {}
    for name, target in ctx.attr.modules.items():
        kernel, variant = name.split("/")
        if kernel not in kernels:
            kernels[kernel] = True
            arguments.add("--kernel", kernel)

        module = _module_of(name, target)
        arguments.add("--variant", variant)
        arguments.add(module)
        modules.append(module)

    ctx.actions.run(
        executable = ctx.executable._tool,
        arguments = [arguments],
        inputs = modules,
        outputs = [ctx.outputs.out],
        mnemonic = "SpirvTable",
        progress_message = "Generating the table of modules %{output}",
    )

    return [DefaultInfo(files = depset([ctx.outputs.out]))]

spirv_table = rule(
    implementation = _spirv_table_impl,
    doc = """Generates a C++ source with the SPIR-V of many kernels, the counterpart of kernel_interface.

    It defines modules_of(kernel) in the given namespace, which gives the kernel's modules in the order of its
    variants, and nothing for a name it does not hold. The header `include` declares that function. modules
    names each module "kernel/variant", the variants of one kernel in a row.""",
    attrs = {
        "modules": attr.string_keyed_label_dict(allow_files = True, mandatory = True),
        "namespace": attr.string(mandatory = True),
        "include": attr.string(mandatory = True),
        "out": attr.output(mandatory = True),
        "_tool": attr.label(default = "//rei/gpu:vk_interface", executable = True, cfg = "exec"),
    },
)

def kernel_interface(name, variants, namespace, words, include, out, **kwargs):
    """Generates a C++ header with the interface of one compute shader, for code that no graphics API is part of.

    What vk_shaders writes, without the SPIR-V and without rei::gpu::vk: the enum class variant, local_size, the
    push constants and the specialization constants as structs, and a struct arrays with a member per storage
    buffer, listed() in the order of the bindings. Their types come from the caller.

    Args:
        name: the target's name. It holds the header, to be listed in a cc_library.
        variants: a SPIR-V module for each name, as vk_shaders takes them.
        namespace: the header's namespace.
        words: the namespace of the types threads, constant and bound_memory.
        include: the header that declares them.
        out: the header's path in the package.
        **kwargs: passed to the target, for visibility, tags and target_compatible_with.
    """
    _vk_interface(
        name = name,
        variants = variants,
        namespace = namespace,
        words = words,
        include = include,
        out = out,
        **kwargs
    )

def vk_shaders(name, srcs = [], variants = {}, entry_points = [], namespace = None, out = None, **kwargs):
    """Generates a C++ header with one pipeline's shaders and their typed interface.

    The header holds the SPIR-V, a function per stage that makes its vk::shader, a struct per descriptor
    set, the push constants and the specialization constants as structs, a checked vertex_input() and a
    compute shader's local_size. The target is a cc_library to depend on; the header is included by its path
    from the workspace root.

    Args:
        name: the cc_library's name.
        srcs: SPIR-V modules. Together they hold at most one entry point per stage.
        variants: in place of srcs, a SPIR-V module for each name: one source, compiled with other defines. The
            header holds their one interface and an enum class variant with the names in this order, and the
            function of a stage takes a variant. Modules whose interfaces differ stop the build.
        entry_points: the entry points to use where a module has more than the pipeline's.
        namespace: the header's namespace, "shaders::<name>" by default.
        out: the header's path in the package, "<name>.hpp" by default.
        **kwargs: passed to both targets, for visibility, tags and target_compatible_with.
    """
    if bool(srcs) == bool(variants):
        fail("vk_shaders '%s' takes either srcs or variants" % name)

    header = out or name + ".hpp"

    _vk_interface(
        name = name + "_interface",
        srcs = srcs,
        variants = variants,
        entry_points = entry_points,
        namespace = namespace or "shaders::" + name,
        out = header,
        **kwargs
    )

    cc_library(
        name = name,
        hdrs = [header],
        deps = [Label("//rei/gpu:vk")],
        **kwargs
    )
