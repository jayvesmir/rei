#include "rei/gpu/slang/compiler.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "slang/slang-com-ptr.h"
#include "slang/slang.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"

namespace rei::gpu::slang {
    namespace {
#if defined(_WIN32)
        constexpr auto library_name = std::string_view{"slang-compiler.dll"};
#elif defined(__APPLE__)
        constexpr auto library_name = std::string_view{"libslang-compiler.dylib"};
#else
        constexpr auto library_name = std::string_view{"libslang-compiler.so"};
#endif

        struct slang_library {
            decltype(&slang_createGlobalSession2) create;
            decltype(&spGetBuildTagString) tag;
            decltype(&spReflectionFunction_GetName) function_name;
            decltype(&spReflection_GetParameterCount) global_count;
            decltype(&spReflection_GetParameterByIndex) global;
            decltype(&spReflection_getEntryPointByIndex) entry_point;
            decltype(&spReflectionEntryPoint_getComputeThreadGroupSize) group_size;
            decltype(&spReflectionEntryPoint_getVarLayout) entry_block;
            decltype(&spReflectionEntryPoint_getParameterCount) argument_count;
            decltype(&spReflectionEntryPoint_getParameterByIndex) argument;
            decltype(&spReflectionVariableLayout_GetVariable) variable;
            decltype(&spReflectionVariable_GetName) variable_name;
            decltype(&spReflectionVariableLayout_GetTypeLayout) type_layout;
            decltype(&spReflectionTypeLayout_GetParameterCategory) category;
            decltype(&spReflectionTypeLayout_GetSize) size;
            decltype(&spReflectionVariableLayout_GetOffset) offset;
            decltype(&spReflectionVariableLayout_GetSpace) space;
            std::filesystem::path directory;
        };

        struct linked_program {
            Slang::ComPtr<::slang::ISession> session;
            Slang::ComPtr<::slang::IComponentType> program;
        };

        auto library_path(const std::filesystem::path& library) -> std::filesystem::path {
            if (library.empty()) {
                return library_name;
            }

            auto failure = std::error_code{};
            auto path = std::filesystem::absolute(library, failure);
            if (failure) {
                path = library;
            }

            return std::filesystem::is_directory(path, failure) ? path / library_name : path;
        }

        auto open_library(const std::filesystem::path& path) -> std::expected<slang_library, std::string> {
#if defined(_WIN32)
            auto* const handle =
                path.is_absolute()
                    ? LoadLibraryExW(path.c_str(), nullptr,
                                     LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
                    : LoadLibraryW(path.c_str());
            if (handle == nullptr) {
                return std::unexpected(
                    std::format("{}: {}", core::detail::path_text(path),
                                std::system_category().message(static_cast<int>(GetLastError()))));
            }
#else
            auto* const handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                const auto* const reason = dlerror();
                return std::unexpected(reason != nullptr ? std::string{reason}
                                                         : core::detail::path_text(path) + ": not loaded");
            }
#endif

            auto missing = std::vector<std::string_view>{};
            const auto find = [&]<typename FunctionType>(FunctionType& function, const char* name) -> void {
#if defined(_WIN32)
                function = reinterpret_cast<FunctionType>(GetProcAddress(handle, name));
#else
                function = reinterpret_cast<FunctionType>(dlsym(handle, name));
#endif
                if (function == nullptr) {
                    missing.emplace_back(name);
                }
            };

            auto library = slang_library{};
            find(library.create, "slang_createGlobalSession2");
            find(library.tag, "spGetBuildTagString");
            find(library.function_name, "spReflectionFunction_GetName");
            find(library.global_count, "spReflection_GetParameterCount");
            find(library.global, "spReflection_GetParameterByIndex");
            find(library.entry_point, "spReflection_getEntryPointByIndex");
            find(library.group_size, "spReflectionEntryPoint_getComputeThreadGroupSize");
            find(library.entry_block, "spReflectionEntryPoint_getVarLayout");
            find(library.argument_count, "spReflectionEntryPoint_getParameterCount");
            find(library.argument, "spReflectionEntryPoint_getParameterByIndex");
            find(library.variable, "spReflectionVariableLayout_GetVariable");
            find(library.variable_name, "spReflectionVariable_GetName");
            find(library.type_layout, "spReflectionVariableLayout_GetTypeLayout");
            find(library.category, "spReflectionTypeLayout_GetParameterCategory");
            find(library.size, "spReflectionTypeLayout_GetSize");
            find(library.offset, "spReflectionVariableLayout_GetOffset");
            find(library.space, "spReflectionVariableLayout_GetSpace");
            if (!missing.empty()) {
                return std::unexpected(std::format("{}: no {}, so not a Slang library",
                                                   core::detail::path_text(path),
                                                   missing | std::views::join_with(std::string_view{", "}) |
                                                       std::ranges::to<std::string>()));
            }
            library.directory = path.parent_path();

            return library;
        }

        auto defined_names(::slang::IModule& module, const slang_library& library) -> std::string {
            auto names = std::vector<std::string>{};
            for (auto i = std::int32_t{0}; i < module.getDefinedEntryPointCount(); i++) {
                auto entry = Slang::ComPtr<::slang::IEntryPoint>{};
                if (SLANG_SUCCEEDED(module.getDefinedEntryPoint(i, entry.writeRef()))) {
                    auto* const function = entry->getFunctionReflection();
                    const auto* const name =
                        function != nullptr
                            ? library.function_name(reinterpret_cast<SlangReflectionFunction*>(function))
                            : nullptr;
                    names.emplace_back(name != nullptr ? name : "");
                }
            }

            return names | std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();
        }
    } // namespace

    struct compiler::state {
        slang::compiler_options options;
        std::mutex mutex;
        std::optional<slang_library> library;
        Slang::ComPtr<::slang::IGlobalSession> global;

        [[nodiscard]] auto compile_error(const Slang::ComPtr<::slang::IBlob>& diagnostics,
                                         std::string_view fallback) const -> rei::error;
        auto open() -> std::expected<void, rei::error>;
        auto link(slang::format format, const slang::shader_source& source)
            -> std::expected<linked_program, rei::error>;
        [[nodiscard]] auto code_of(::slang::IComponentType& program) const
            -> std::expected<std::string, rei::error>;
        [[nodiscard]] auto parameters_of(SlangReflection& layout) const -> std::vector<slang::parameter>;
    };

    auto compiler::state::compile_error(const Slang::ComPtr<::slang::IBlob>& diagnostics,
                                        std::string_view fallback) const -> rei::error {
        auto text = diagnostics ? std::string{static_cast<const char*>(diagnostics->getBufferPointer()),
                                              diagnostics->getBufferSize()}
                                : std::string{};
        text.erase(text.find_last_not_of(std::string_view{" \n\r\t\0", 5}) + 1);

        return rei::error{options.codes.failed, text.empty() ? std::string{fallback} : text};
    }

    auto compiler::state::open() -> std::expected<void, rei::error> {
        if (library) {
            return {};
        }

        auto loaded = open_library(library_path(options.library));
        if (!loaded) {
            return std::unexpected(
                rei::error{options.codes.not_found, "Slang couldn't be loaded: " + loaded.error()});
        }
        library = std::move(*loaded);

        return {};
    }

    auto compiler::state::link(slang::format format, const slang::shader_source& source)
        -> std::expected<linked_program, rei::error> {
        if (const auto opened = open(); !opened) {
            return std::unexpected(opened.error());
        }
        if (!global) {
            auto description = SlangGlobalSessionDesc{};
            if (SLANG_FAILED(library->create(&description, global.writeRef()))) {
                return std::unexpected(rei::error{
                    options.codes.not_found,
                    "Slang was loaded but couldn't create its global session",
                });
            }

            if (!library->directory.empty()) {
                global->setDownstreamCompilerPath(SLANG_PASS_THROUGH_SPIRV_OPT,
                                                  core::detail::path_text(library->directory).c_str());
            }
        }

        const auto to_metal = format == slang::format::metal;
        const auto target = ::slang::TargetDesc{
            .format = to_metal ? SLANG_METAL : SLANG_SPIRV,
            .profile = to_metal ? SLANG_PROFILE_UNKNOWN : global->findProfile("spirv_1_5"),
        };
        const auto lines = static_cast<std::int32_t>(format == slang::format::spirv_with_lines
                                                         ? SLANG_DEBUG_INFO_LEVEL_MINIMAL
                                                         : SLANG_DEBUG_INFO_LEVEL_NONE);
        const auto settings = std::to_array<::slang::CompilerOptionEntry>({
            {.name = ::slang::CompilerOptionName::VulkanUseEntryPointName, .value = {.intValue0 = 1}},
            {.name = ::slang::CompilerOptionName::MatrixLayoutColumn, .value = {.intValue0 = 1}},
            {.name = ::slang::CompilerOptionName::DebugInformation, .value = {.intValue0 = lines}},
        });
        const auto directories = options.search_paths |
                                 std::views::transform([](const std::filesystem::path& path) -> std::string {
                                     return core::detail::path_text(path);
                                 }) |
                                 std::ranges::to<std::vector>();
        const auto directory_names = directories |
                                     std::views::transform([](const std::string& directory) -> const char* {
                                         return directory.c_str();
                                     }) |
                                     std::ranges::to<std::vector>();
        const auto description = ::slang::SessionDesc{
            .targets = &target,
            .targetCount = 1,
            .defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR,
            .searchPaths = directory_names.data(),
            .searchPathCount = static_cast<SlangInt>(directory_names.size()),
            .compilerOptionEntries = settings.data(),
            .compilerOptionEntryCount = static_cast<std::uint32_t>(settings.size()),
        };

        auto session = Slang::ComPtr<::slang::ISession>{};
        if (SLANG_FAILED(global->createSession(description, session.writeRef()))) {
            return std::unexpected(rei::error{options.codes.failed, "Slang couldn't create a session"});
        }

        const auto text =
            source.text |
            std::views::transform([](std::byte byte) -> char { return static_cast<char>(byte); }) |
            std::ranges::to<std::string>();
        const auto name =
            source.file.empty() ? std::string{"source"} : core::detail::path_text(source.file.stem());
        const auto path = source.file.empty() ? std::string{"source"} : core::detail::path_text(source.file);

        auto diagnostics = Slang::ComPtr<::slang::IBlob>{};
        auto* const loaded = session->loadModuleFromSourceString(name.c_str(), path.c_str(), text.c_str(),
                                                                 diagnostics.writeRef());
        if (loaded == nullptr) {
            return std::unexpected(compile_error(diagnostics, "Slang couldn't load the module"));
        }
        auto& module = *loaded;

        auto chosen = std::vector<Slang::ComPtr<::slang::IEntryPoint>>{};
        if (source.entry_points.empty()) {
            for (auto i = std::int32_t{0}; i < module.getDefinedEntryPointCount(); i++) {
                if (SLANG_FAILED(module.getDefinedEntryPoint(i, chosen.emplace_back().writeRef()))) {
                    return std::unexpected(
                        rei::error{options.codes.failed, "Slang couldn't list the module's entry points"});
                }
            }
        }
        for (auto i = 0uz; i < source.entry_points.size(); i++) {
            const auto entry_point = source.entry_points[i];
            if (std::ranges::contains(source.entry_points.first(i), entry_point)) {
                continue;
            }

            if (SLANG_FAILED(module.findEntryPointByName(std::string{entry_point}.c_str(),
                                                         chosen.emplace_back().writeRef()))) {
                const auto defined = defined_names(module, *library);
                return std::unexpected(rei::error{
                    options.codes.invalid_argument,
                    std::format("the module has no entry point '{}', {}", entry_point,
                                defined.empty() ? "and none is marked with [shader(\"...\")]"
                                                : "it has " + defined),
                });
            }
        }
        if (chosen.empty()) {
            return std::unexpected(rei::error{
                options.codes.invalid_argument,
                "the module has no entry point, mark one with [shader(\"...\")]",
            });
        }

        if (chosen.size() > 1 && format != slang::format::spirv) {
            return std::unexpected(rei::error{
                options.codes.invalid_argument,
                std::format("the module has {} entry points ({}), name one", chosen.size(),
                            defined_names(module, *library)),
            });
        }

        auto components = std::vector<::slang::IComponentType*>{&module};
        for (const auto& entry : chosen) {
            components.push_back(entry.get());
        }

        auto composite = Slang::ComPtr<::slang::IComponentType>{};
        if (SLANG_FAILED(session->createCompositeComponentType(
                components.data(), static_cast<SlangInt>(components.size()), composite.writeRef(),
                diagnostics.writeRef()))) {
            return std::unexpected(compile_error(diagnostics, "Slang couldn't compose the entry points"));
        }

        auto linked = linked_program{.session = std::move(session), .program = {}};
        if (SLANG_FAILED(composite->link(linked.program.writeRef(), diagnostics.writeRef()))) {
            return std::unexpected(compile_error(diagnostics, "Slang couldn't link the module"));
        }

        return linked;
    }

    auto compiler::state::code_of(::slang::IComponentType& program) const
        -> std::expected<std::string, rei::error> {
        auto code = Slang::ComPtr<::slang::IBlob>{};
        auto diagnostics = Slang::ComPtr<::slang::IBlob>{};
        if (SLANG_FAILED(program.getTargetCode(0, code.writeRef(), diagnostics.writeRef()))) {
            return std::unexpected(compile_error(diagnostics, "Slang couldn't generate code"));
        }

        return std::string{static_cast<const char*>(code->getBufferPointer()), code->getBufferSize()};
    }

    auto compiler::state::parameters_of(SlangReflection& layout) const -> std::vector<slang::parameter> {
        auto* const entry_point = library->entry_point(&layout, 0);
        auto* const arguments = library->entry_block(entry_point);

        auto parameters = std::vector<slang::parameter>{};
        const auto add = [&](SlangReflectionVariableLayout* parameter, bool is_argument) -> void {
            auto* const type = library->type_layout(parameter);
            auto category = library->category(type);
            if (category == SLANG_PARAMETER_CATEGORY_NONE ||
                category == SLANG_PARAMETER_CATEGORY_VARYING_INPUT ||
                category == SLANG_PARAMETER_CATEGORY_SPECIALIZATION_CONSTANT) {
                return;
            }

            auto kind = slang::parameter_kind::other;
            auto index = library->offset(parameter, category);
            auto space = library->space(parameter, category);
            if (category == SLANG_PARAMETER_CATEGORY_DESCRIPTOR_TABLE_SLOT ||
                category == SLANG_PARAMETER_CATEGORY_METAL_BUFFER) {
                kind = slang::parameter_kind::binding;
            } else if (category == SLANG_PARAMETER_CATEGORY_PUSH_CONSTANT_BUFFER) {
                kind = slang::parameter_kind::push_constants;
            } else if (category == SLANG_PARAMETER_CATEGORY_UNIFORM && is_argument) {
                kind = slang::parameter_kind::push_constants;
                category = SLANG_PARAMETER_CATEGORY_METAL_BUFFER;
                index = 0;
            }
            if (is_argument) {
                index += library->offset(arguments, category);
                space += library->space(arguments, category);
            }

            const auto* const name = library->variable_name(library->variable(parameter));
            parameters.push_back({
                .name = name != nullptr ? name : "",
                .kind = kind,
                .space = static_cast<std::uint32_t>(space),
                .index = static_cast<std::uint32_t>(index),
                .count = static_cast<std::uint32_t>(library->size(type, category)),
            });
        };
        for (auto i = 0U; i < library->global_count(&layout); i++) {
            add(library->global(&layout, i), false);
        }
        for (auto i = 0U; i < library->argument_count(entry_point); i++) {
            add(library->argument(entry_point, i), true);
        }

        return parameters;
    }

    compiler::compiler(slang::compiler_options options) : m_state(std::make_shared<compiler::state>()) {
        m_state->options = std::move(options);
    }

    auto compiler::version() const -> std::expected<std::string, rei::error> {
        const auto lock = std::scoped_lock{m_state->mutex};

        return m_state->open().transform([&] -> std::string {
            const auto* const tag = m_state->library->tag();
            return tag != nullptr ? tag : "";
        });
    }

    auto compiler::compile(slang::format format, const slang::shader_source& source) const
        -> std::expected<std::string, rei::error> {
        const auto lock = std::scoped_lock{m_state->mutex};
        const auto linked = m_state->link(format, source);
        if (!linked) {
            return std::unexpected(linked.error());
        }

        return m_state->code_of(*linked->program);
    }

    auto compiler::translate(slang::format format, const slang::shader_source& source) const
        -> std::expected<slang::translation, rei::error> {
        const auto lock = std::scoped_lock{m_state->mutex};
        const auto linked = m_state->link(format, source);
        if (!linked) {
            return std::unexpected(linked.error());
        }
        auto code = m_state->code_of(*linked->program);
        if (!code) {
            return std::unexpected(std::move(code).error());
        }

        const auto& library = *m_state->library;
        auto& layout = *reinterpret_cast<SlangReflection*>(linked->program->getLayout());
        auto threads = std::array<SlangUInt, 3>{};
        library.group_size(library.entry_point(&layout, 0), threads.size(), threads.data());

        return slang::translation{
            .code = std::move(*code),
            .parameters = m_state->parameters_of(layout),
            .threads =
                {
                    static_cast<std::uint32_t>(threads[0]),
                    static_cast<std::uint32_t>(threads[1]),
                    static_cast<std::uint32_t>(threads[2]),
                },
        };
    }
} // namespace rei::gpu::slang
