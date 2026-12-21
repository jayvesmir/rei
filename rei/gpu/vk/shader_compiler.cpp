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

#include "rei/core/error.hpp"
#include "rei/gpu/vk/detail/spirv.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/shader.hpp"

namespace rei::gpu::vk {
    namespace {
        using create_function = decltype(&slang_createGlobalSession2);
        using name_function = decltype(&spReflectionFunction_GetName);
        using tag_function = decltype(&spGetBuildTagString);

#if defined(_WIN32)
        constexpr auto library_name = std::string_view{"slang-compiler.dll"};
#elif defined(__APPLE__)
        constexpr auto library_name = std::string_view{"libslang-compiler.dylib"};
#else
        constexpr auto library_name = std::string_view{"libslang-compiler.so"};
#endif

        struct slang_library {
            create_function create;
            name_function name_of;
            tag_function tag;
            std::filesystem::path directory;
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
                    std::format("{}: {}", path.string(),
                                std::system_category().message(static_cast<int>(GetLastError()))));
            }

            auto* const create = GetProcAddress(handle, "slang_createGlobalSession2");
            auto* const name_of = GetProcAddress(handle, "spReflectionFunction_GetName");
            auto* const tag = GetProcAddress(handle, "spGetBuildTagString");
#else
            auto* const handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                const auto* const reason = dlerror();
                return std::unexpected(reason != nullptr ? std::string{reason}
                                                         : path.string() + ": not loaded");
            }

            auto* const create = dlsym(handle, "slang_createGlobalSession2");
            auto* const name_of = dlsym(handle, "spReflectionFunction_GetName");
            auto* const tag = dlsym(handle, "spGetBuildTagString");
#endif
            if (create == nullptr || name_of == nullptr || tag == nullptr) {
                return std::unexpected(std::format("{}: no slang_createGlobalSession2, "
                                                   "spReflectionFunction_GetName or spGetBuildTagString, so "
                                                   "not a Slang library",
                                                   path.string()));
            }

            return slang_library{
                .create = reinterpret_cast<create_function>(create),
                .name_of = reinterpret_cast<name_function>(name_of),
                .tag = reinterpret_cast<tag_function>(tag),
                .directory = path.parent_path(),
            };
        }

        auto open_slang(const std::filesystem::path& library) -> std::expected<slang_library, rei::error> {
            return open_library(library_path(library))
                .transform_error([](const std::string& reason) -> rei::error {
                    return rei::error{vk::error_code::compiler_not_found,
                                      "Slang couldn't be loaded: " + reason};
                });
        }

        auto compile_error(const Slang::ComPtr<slang::IBlob>& diagnostics, std::string_view fallback)
            -> rei::error {
            auto text = diagnostics ? std::string{static_cast<const char*>(diagnostics->getBufferPointer()),
                                                  diagnostics->getBufferSize()}
                                    : std::string{};
            text.erase(text.find_last_not_of(std::string_view{" \n\r\t\0", 5}) + 1);

            return rei::error{vk::error_code::compile_failed, text.empty() ? std::string{fallback} : text};
        }

        auto defined_names(slang::IModule& module, name_function name_of) -> std::string {
            auto names = std::vector<std::string>{};
            for (auto i = std::int32_t{0}; i < module.getDefinedEntryPointCount(); i++) {
                auto entry = Slang::ComPtr<slang::IEntryPoint>{};
                if (SLANG_SUCCEEDED(module.getDefinedEntryPoint(i, entry.writeRef()))) {
                    auto* const function = entry->getFunctionReflection();
                    const auto* const name =
                        function != nullptr ? name_of(reinterpret_cast<SlangReflectionFunction*>(function))
                                            : nullptr;
                    names.emplace_back(name != nullptr ? name : "");
                }
            }

            return names | std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();
        }

        auto compile_source(slang::IGlobalSession& global, name_function name_of,
                            std::span<const std::filesystem::path> search_paths,
                            std::span<const std::byte> data, const std::filesystem::path& file,
                            std::span<const std::string_view> entry_points)
            -> std::expected<std::vector<std::uint32_t>, rei::error> {
            const auto target = slang::TargetDesc{
                .format = SLANG_SPIRV,
                .profile = global.findProfile("spirv_1_5"),
            };
            const auto options = std::to_array<slang::CompilerOptionEntry>({
                {.name = slang::CompilerOptionName::VulkanUseEntryPointName, .value = {.intValue0 = 1}},
                {.name = slang::CompilerOptionName::MatrixLayoutColumn, .value = {.intValue0 = 1}},
            });
            const auto directories =
                search_paths | std::views::transform([](const std::filesystem::path& path) -> std::string {
                    return path.string();
                }) |
                std::ranges::to<std::vector>();
            const auto directory_names =
                directories | std::views::transform([](const std::string& directory) -> const char* {
                    return directory.c_str();
                }) |
                std::ranges::to<std::vector>();
            const auto description = slang::SessionDesc{
                .targets = &target,
                .targetCount = 1,
                .defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR,
                .searchPaths = directory_names.data(),
                .searchPathCount = static_cast<SlangInt>(directory_names.size()),
                .compilerOptionEntries = options.data(),
                .compilerOptionEntryCount = static_cast<std::uint32_t>(options.size()),
            };

            auto session = Slang::ComPtr<slang::ISession>{};
            if (SLANG_FAILED(global.createSession(description, session.writeRef()))) {
                return std::unexpected(
                    rei::error{vk::error_code::compile_failed, "Slang couldn't create a session"});
            }

            const auto source =
                data | std::views::transform([](std::byte byte) -> char { return static_cast<char>(byte); }) |
                std::ranges::to<std::string>();
            const auto name = file.empty() ? std::string{"source"} : file.stem().string();
            const auto path = file.empty() ? std::string{"source"} : file.string();

            auto diagnostics = Slang::ComPtr<slang::IBlob>{};
            auto* const loaded = session->loadModuleFromSourceString(name.c_str(), path.c_str(),
                                                                     source.c_str(), diagnostics.writeRef());
            if (loaded == nullptr) {
                return std::unexpected(compile_error(diagnostics, "Slang couldn't load the module"));
            }
            auto& module = *loaded;

            auto chosen = std::vector<Slang::ComPtr<slang::IEntryPoint>>{};
            if (entry_points.empty()) {
                for (auto i = std::int32_t{0}; i < module.getDefinedEntryPointCount(); i++) {
                    if (SLANG_FAILED(module.getDefinedEntryPoint(i, chosen.emplace_back().writeRef()))) {
                        return std::unexpected(rei::error{vk::error_code::compile_failed,
                                                          "Slang couldn't list the module's entry points"});
                    }
                }
            }
            for (auto i = 0uz; i < entry_points.size(); i++) {
                if (std::ranges::contains(entry_points.first(i), entry_points[i])) {
                    continue;
                }

                if (SLANG_FAILED(module.findEntryPointByName(std::string{entry_points[i]}.c_str(),
                                                             chosen.emplace_back().writeRef()))) {
                    const auto defined = defined_names(module, name_of);
                    return std::unexpected(rei::error{
                        vk::error_code::invalid_argument,
                        std::format("the module has no entry point '{}', {}", entry_points[i],
                                    defined.empty() ? "and none is marked with [shader(\"...\")]"
                                                    : "it has " + defined),
                    });
                }
            }
            if (chosen.empty()) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_argument,
                    "the module has no entry point, mark one with [shader(\"...\")]",
                });
            }

            auto components = std::vector<slang::IComponentType*>{&module};
            for (const auto& entry : chosen) {
                components.push_back(entry.get());
            }

            auto composite = Slang::ComPtr<slang::IComponentType>{};
            if (SLANG_FAILED(session->createCompositeComponentType(
                    components.data(), static_cast<SlangInt>(components.size()), composite.writeRef(),
                    diagnostics.writeRef()))) {
                return std::unexpected(compile_error(diagnostics, "Slang couldn't compose the entry points"));
            }

            auto linked = Slang::ComPtr<slang::IComponentType>{};
            if (SLANG_FAILED(composite->link(linked.writeRef(), diagnostics.writeRef()))) {
                return std::unexpected(compile_error(diagnostics, "Slang couldn't link the module"));
            }

            auto code = Slang::ComPtr<slang::IBlob>{};
            if (SLANG_FAILED(linked->getTargetCode(0, code.writeRef(), diagnostics.writeRef()))) {
                return std::unexpected(compile_error(diagnostics, "Slang couldn't generate SPIR-V"));
            }

            return detail::spirv_words(
                std::span{static_cast<const std::byte*>(code->getBufferPointer()), code->getBufferSize()});
        }

        auto named(const std::string_view& entry_point) -> std::span<const std::string_view> {
            return std::span{&entry_point, entry_point.empty() ? 0uz : 1uz};
        }

        auto in_file(const std::filesystem::path& file) -> auto {
            return [&file](const rei::error& error) -> rei::error {
                return rei::error{error.code(), std::format("{}: {}", file.string(), error.detail()),
                                  error.location()};
            };
        }
    } // namespace

    struct shader_compiler::state {
        vk::shader_compiler_options options;
        std::mutex mutex;
        std::optional<slang_library> functions;
        Slang::ComPtr<slang::IGlobalSession> global;

        auto opened() -> std::expected<slang_library, rei::error>;
        auto compile(std::span<const std::byte> data, const std::filesystem::path& file,
                     std::span<const std::string_view> entry_points)
            -> std::expected<std::vector<std::uint32_t>, rei::error>;
        auto load(std::span<const std::byte> data, const std::filesystem::path& file,
                  std::span<const std::string_view> entry_points)
            -> std::expected<std::vector<vk::shader>, rei::error>;
    };

    auto shader_compiler::state::opened() -> std::expected<slang_library, rei::error> {
        if (!functions) {
            auto loaded = open_slang(options.library);
            if (!loaded) {
                return std::unexpected(std::move(loaded.error()));
            }

            functions = *loaded;
        }

        return *functions;
    }

    auto shader_compiler::state::compile(std::span<const std::byte> data, const std::filesystem::path& file,
                                         std::span<const std::string_view> entry_points)
        -> std::expected<std::vector<std::uint32_t>, rei::error> {
        switch (detail::content_of(data)) {
        case detail::shader_content::spirv:
            return detail::spirv_words(data);
        case detail::shader_content::neither:
            return std::unexpected(rei::error{
                vk::error_code::invalid_spirv,
                data.empty()
                    ? "the data is empty, so neither SPIR-V nor Slang source"
                    : "neither SPIR-V nor Slang source: it doesn't start with SPIR-V's magic number, "
                      "and it holds zero bytes, which text doesn't",
            });
        case detail::shader_content::source:
            break;
        }

        const auto lock = std::scoped_lock{mutex};
        const auto loaded = opened();
        if (!loaded) {
            return std::unexpected(loaded.error());
        }

        if (!global) {
            auto description = SlangGlobalSessionDesc{};
            if (SLANG_FAILED(loaded->create(&description, global.writeRef()))) {
                return std::unexpected(rei::error{
                    vk::error_code::compiler_not_found,
                    "Slang was loaded but couldn't create its global session",
                });
            }

            if (!loaded->directory.empty()) {
                global->setDownstreamCompilerPath(SLANG_PASS_THROUGH_SPIRV_OPT,
                                                  loaded->directory.string().c_str());
            }
        }

        return compile_source(*global, loaded->name_of, options.search_paths, data, file, entry_points);
    }

    auto shader_compiler::state::load(std::span<const std::byte> data, const std::filesystem::path& file,
                                      std::span<const std::string_view> entry_points)
        -> std::expected<std::vector<vk::shader>, rei::error> {
        return compile(data, file, entry_points)
            .and_then([&](const std::vector<std::uint32_t>& spirv)
                          -> std::expected<std::vector<vk::shader>, rei::error> {
                const auto names = entry_points.empty()
                                       ? detail::entry_points(spirv)
                                       : entry_points | std::ranges::to<std::vector<std::string>>();
                if (!names) {
                    return std::unexpected(names.error());
                }

                auto shaders = std::vector<vk::shader>{};
                for (const auto& name : *names) {
                    auto shader = vk::shader::make(spirv, name);
                    if (!shader) {
                        return std::unexpected(shader.error());
                    }

                    shaders.push_back(std::move(*shader));
                }

                return shaders;
            });
    }

    shader_compiler::shader_compiler(std::filesystem::path library)
        : shader_compiler(vk::shader_compiler_options{.library = std::move(library)}) {}

    shader_compiler::shader_compiler(vk::shader_compiler_options options)
        : m_state(std::make_shared<shader_compiler::state>()) {
        m_state->options = std::move(options);
    }

    auto shader_compiler::version() const -> std::expected<std::string, rei::error> {
        const auto lock = std::scoped_lock{m_state->mutex};

        return m_state->opened().transform([](const slang_library& functions) -> std::string {
            const auto* const tag = functions.tag();
            return tag != nullptr ? tag : "";
        });
    }

    auto shader_compiler::compile(const std::filesystem::path& file, std::string_view entry_point) const
        -> std::expected<std::vector<std::uint32_t>, rei::error> {
        return detail::read_file(file).and_then(
            [&](const std::vector<std::byte>& data) -> std::expected<std::vector<std::uint32_t>, rei::error> {
                return m_state->compile(data, file, named(entry_point)).transform_error(in_file(file));
            });
    }

    auto shader_compiler::compile(std::span<const std::byte> data, std::string_view entry_point) const
        -> std::expected<std::vector<std::uint32_t>, rei::error> {
        return m_state->compile(data, {}, named(entry_point));
    }

    auto shader_compiler::load(const std::filesystem::path& file, std::string_view entry_point) const
        -> std::expected<vk::shader, rei::error> {
        return detail::read_file(file).and_then(
            [&](const std::vector<std::byte>& data) -> std::expected<vk::shader, rei::error> {
                return m_state->compile(data, file, named(entry_point))
                    .and_then([&](const std::vector<std::uint32_t>& spirv)
                                  -> std::expected<vk::shader, rei::error> {
                        return vk::shader::make(spirv, entry_point);
                    })
                    .transform_error(in_file(file));
            });
    }

    auto shader_compiler::load(std::span<const std::byte> data, std::string_view entry_point) const
        -> std::expected<vk::shader, rei::error> {
        return m_state->compile(data, {}, named(entry_point))
            .and_then([&](const std::vector<std::uint32_t>& spirv) -> std::expected<vk::shader, rei::error> {
                return vk::shader::make(spirv, entry_point);
            });
    }

    auto shader_compiler::load_all(const std::filesystem::path& file) const
        -> std::expected<std::vector<vk::shader>, rei::error> {
        return _load(file, {});
    }

    auto shader_compiler::load_all(std::span<const std::byte> data) const
        -> std::expected<std::vector<vk::shader>, rei::error> {
        return _load(data, {});
    }

    auto shader_compiler::_load(const std::filesystem::path& file,
                                std::span<const std::string_view> entry_points) const
        -> std::expected<std::vector<vk::shader>, rei::error> {
        return detail::read_file(file).and_then(
            [&](const std::vector<std::byte>& data) -> std::expected<std::vector<vk::shader>, rei::error> {
                return m_state->load(data, file, entry_points).transform_error(in_file(file));
            });
    }

    auto shader_compiler::_load(std::span<const std::byte> data,
                                std::span<const std::string_view> entry_points) const
        -> std::expected<std::vector<vk::shader>, rei::error> {
        return m_state->load(data, {}, entry_points);
    }
} // namespace rei::gpu::vk
