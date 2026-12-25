#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/gpu/slang/compiler.hpp"

namespace rei::gpu::metal {
    namespace {
        struct source_line {
            std::string file;
            std::uint32_t line{};

            auto operator==(const source_line& other) const noexcept -> bool = default;
        };

        auto file_name(std::string_view path) -> std::string {
            return std::string{path.substr(path.rfind('/') + 1)};
        }

        auto loops_to_unroll(std::string_view spirv) -> std::vector<source_line> {
            constexpr auto header_words = 5uz;
            constexpr auto string = 7U;
            constexpr auto line = 8U;
            constexpr auto loop_merge = 246U;
            constexpr auto unroll = 1U;

            auto words = std::vector<std::uint32_t>(spirv.size() / sizeof(std::uint32_t));
            std::memcpy(words.data(), spirv.data(), words.size() * sizeof(std::uint32_t));

            auto files = std::unordered_map<std::uint32_t, std::string>{};
            auto here = source_line{};
            auto loops = std::vector<source_line>{};
            for (auto i = header_words; i < words.size(); i += words[i] >> 16U) {
                const auto given = std::span{words}.subspan(i, words[i] >> 16U);
                switch (given[0] & 0xFFFFU) {
                case string:
                    files[given[1]] = file_name(reinterpret_cast<const char*>(given.subspan(2).data()));
                    break;
                case line:
                    here = {.file = files[given[1]], .line = given[2]};
                    break;
                case loop_merge:
                    if ((given[3] & unroll) != 0) {
                        loops.push_back(here);
                    }
                    break;
                default:
                    break;
                }
            }

            return loops;
        }

        auto with_hints(std::string_view text, std::span<const source_line> loops) -> std::string {
            constexpr auto directive = std::string_view{"#line "};

            auto hinted = std::string{};
            auto here = source_line{};
            for (const auto part : text | std::views::split('\n')) {
                const auto line = std::string_view{part};
                const auto code = line.substr(std::min(line.find_first_not_of(' '), line.size()));
                if (code.starts_with(directive)) {
                    std::from_chars(code.data() + directive.size(), code.data() + code.size(), here.line);
                    if (const auto quote = code.find('"'); quote != std::string_view::npos) {
                        here.file = file_name(code.substr(quote + 1, code.rfind('"') - quote - 1));
                    }
                } else {
                    if (code == "for(;;)" && std::ranges::contains(loops, here)) {
                        hinted += "_Pragma(\"clang loop unroll(full)\") ";
                    }
                    here.line++;
                }
                hinted += line;
                hinted += '\n';
            }

            return hinted;
        }
    } // namespace

    shader_compiler::shader_compiler(metal::shader_compiler_options options)
        : m_slang(std::make_shared<const gpu::slang::compiler>(gpu::slang::compiler_options{
              .library = std::move(options.library),
              .search_paths = std::move(options.search_paths),
              .codes =
                  {
                      .not_found = metal::error_code::compiler_not_found,
                      .failed = metal::error_code::compile_failed,
                      .invalid_argument = metal::error_code::invalid_argument,
                  },
          })) {}

    auto shader_compiler::compile(std::string_view source, std::string_view entry_point) const
        -> std::expected<metal::compiled_shader, rei::error> {
        const auto given = gpu::slang::shader_source{
            .text = std::as_bytes(std::span{source}),
            .entry_points = std::span{&entry_point, entry_point.empty() ? 0uz : 1uz},
        };

        const auto text = m_slang->translate(gpu::slang::format::metal, given);
        if (!text) {
            return std::unexpected(text.error());
        }
        const auto spirv = m_slang->translate(gpu::slang::format::spirv_with_lines, given);
        if (!spirv) {
            return std::unexpected(rei::error{
                spirv.error().code(),
                std::format("as SPIR-V, which tells its bindings: {}", spirv.error().detail()),
            });
        }

        auto compiled = metal::compiled_shader{
            .text = with_hints(text->code, loops_to_unroll(spirv->code)),
            .threads = text->threads,
            .arrays = {},
            .push_constants = {},
        };
        for (const auto& [declared, placed] : std::views::zip(spirv->parameters, text->parameters)) {
            if (declared.kind == gpu::slang::parameter_kind::push_constants) {
                compiled.push_constants = placed.index;
                continue;
            }
            if (declared.kind != gpu::slang::parameter_kind::binding ||
                placed.kind != gpu::slang::parameter_kind::binding || placed.count != 1) {
                return std::unexpected(rei::error{
                    metal::error_code::invalid_argument,
                    std::format(
                        "'{}' is neither one buffer nor push constants, and nothing else reaches a shader",
                        declared.name),
                });
            }

            compiled.arrays.push_back({
                .name = declared.name,
                .set = declared.space,
                .binding = declared.index,
                .buffer = placed.index,
            });
        }

        return compiled;
    }
} // namespace rei::gpu::metal
