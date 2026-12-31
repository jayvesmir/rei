load("@rules_rust//rust:defs.bzl", "rust_shared_library")

def _page_impl(ctx):
    placed = []
    for path, source in [
        ("index.html", ctx.file.page),
        ("nsh.js", ctx.file.script),
        ("app.wasm", ctx.file.module),
    ]:
        output = ctx.actions.declare_file(ctx.label.name + "/" + path)
        ctx.actions.symlink(output = output, target_file = source)
        placed.append(output)

    return [DefaultInfo(files = depset(placed))]

_page = rule(
    implementation = _page_impl,
    attrs = {
        "module": attr.label(allow_single_file = [".wasm"], mandatory = True),
        "page": attr.label(allow_single_file = [".html"], default = Label("//rei/nsh/web:index.html")),
        "script": attr.label(
            allow_single_file = [".js"],
            default = Label("@rei_nsh_crates//:nsh-platform-web-page-script"),
        ),
    },
)

def rei_nsh_web_app(name, deps, **kwargs):
    rust_shared_library(
        name = name + "_module",
        crate_name = name.replace("-", "_"),
        srcs = [Label("//rei/nsh/web:module.rs")],
        crate_root = Label("//rei/nsh/web:module.rs"),
        edition = "2024",
        rustc_flags = ["-Clink-arg=-zstack-size=8388608"],
        deps = [Label("//rei/nsh:bridge_web")],
        link_deps = deps + [
            Label("//rei/nsh:main"),
            Label("//rei/nsh/web:runtime"),
        ],
        target_compatible_with = [Label("@platforms//cpu:wasm32")],
        **kwargs
    )

    _page(
        name = name,
        module = ":" + name + "_module",
        target_compatible_with = [Label("@platforms//cpu:wasm32")],
        **kwargs
    )
