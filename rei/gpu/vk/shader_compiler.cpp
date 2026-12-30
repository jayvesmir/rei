#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/gpu/slang/compiler.hpp"
#include "rei/gpu/vk/detail/spirv.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/shader.hpp"

namespace rei::gpu::vk {
    namespace {
        auto named(const std::string_view& entry_point) -> std::span<const std::string_view> {
            return std::span{&entry_point, entry_point.empty() ? 0uz : 1uz};
        }

        auto in_file(const std::filesystem::path& file) -> auto {
            return [&file](const rei::error& error) -> rei::error {
                return rei::error{error.code(),
                                  std::format("{}: {}", core::detail::path_text(file), error.detail()),
                                  error.location()};
            };
        }
    } // namespace

    struct shader_compiler::state {
        gpu::slang::compiler slang;

        [[nodiscard]] auto compile(std::span<const std::byte> data, const std::filesystem::path& file,
                                   std::span<const std::string_view> entry_points) const
            -> std::expected<std::vector<std::uint32_t>, rei::error>;
        [[nodiscard]] auto load(std::span<const std::byte> data, const std::filesystem::path& file,
                                std::span<const std::string_view> entry_points) const
            -> std::expected<std::vector<vk::shader>, rei::error>;
    };

    auto shader_compiler::state::compile(std::span<const std::byte> data, const std::filesystem::path& file,
                                         std::span<const std::string_view> entry_points) const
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

        return slang
            .compile(gpu::slang::format::spirv, {.text = data, .file = file, .entry_points = entry_points})
            .and_then([](const std::string& code) -> std::expected<std::vector<std::uint32_t>, rei::error> {
                return detail::spirv_words(std::as_bytes(std::span{code}));
            });
    }

    auto shader_compiler::state::load(std::span<const std::byte> data, const std::filesystem::path& file,
                                      std::span<const std::string_view> entry_points) const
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
        : m_state(std::make_shared<shader_compiler::state>(shader_compiler::state{
              .slang = gpu::slang::compiler{gpu::slang::compiler_options{
                  .library = std::move(options.library),
                  .search_paths = std::move(options.search_paths),
                  .codes =
                      {
                          .not_found = vk::error_code::compiler_not_found,
                          .failed = vk::error_code::compile_failed,
                          .invalid_argument = vk::error_code::invalid_argument,
                      },
              }},
          })) {}

    auto shader_compiler::version() const -> std::expected<std::string, rei::error> {
        return m_state->slang.version();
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
