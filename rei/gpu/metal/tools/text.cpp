#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <format>
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "spirv_cross/spirv_msl.hpp"

namespace {
    struct group_axis {
        std::uint32_t threads{};
        std::optional<std::uint32_t> constant;
    };

    struct shader {
        std::string name;
        std::string text;
        std::string function;
        std::array<group_axis, 3> group{};
    };

    class converter : public spirv_cross::CompilerMSL {
      private:
        auto emit_block_hints(const spirv_cross::SPIRBlock& block) -> void override {
            if (block.hint == spirv_cross::SPIRBlock::HintUnroll) {
                statement("_Pragma(\"clang loop unroll(full)\")");
            }
        }

      public:
        using CompilerMSL::CompilerMSL;

        auto keep_open(spirv_cross::ConstantID constant) -> void { ir.mark_used_as_array_length(constant); }
    };

    auto without_indent(std::string_view line) -> std::string_view {
        return line.substr(std::min(line.find_first_not_of(' '), line.size()));
    }

    // Metal does not unroll a loop whose body ends in 'continue;', and SPIRV-Cross ends the bodies of its
    // loops so.
    auto without_last_continue(std::string_view text) -> std::string {
        auto lines = std::vector<std::string_view>{};
        auto in_loop = std::vector<bool>{};
        for (const auto part : text | std::views::split('\n')) {
            const auto line = std::string_view{part};
            const auto code = without_indent(line);
            const auto before = lines.empty() ? std::string_view{} : without_indent(lines.back());
            if (code == "{") {
                in_loop.push_back(before.starts_with("for (") || before.starts_with("while (") ||
                                  before == "do");
            } else if (code.starts_with('}') && !in_loop.empty()) {
                if (in_loop.back() && before == "continue;") {
                    lines.pop_back();
                }
                in_loop.pop_back();
            }
            lines.push_back(line);
        }

        return lines | std::views::join_with('\n') | std::ranges::to<std::string>();
    }

    auto converted(std::string name, std::vector<std::uint32_t> words) -> std::expected<shader, std::string> {
        try {
            auto made = converter{std::move(words)};
            auto options = made.get_msl_options();
            options.set_msl_version(3, 2);
            made.set_msl_options(options);

            const auto entries = made.get_entry_points_and_stages();
            if (entries.size() != 1 || entries.front().execution_model != spv::ExecutionModelGLCompute) {
                return std::unexpected("it is not one compute shader");
            }

            const auto resources = made.get_shader_resources();
            const auto others = std::array{
                resources.uniform_buffers.size(),   resources.storage_images.size(),
                resources.sampled_images.size(),    resources.separate_images.size(),
                resources.separate_samplers.size(), resources.acceleration_structures.size(),
            };
            if (std::ranges::any_of(others, [](std::size_t count) -> bool { return count > 0; })) {
                return std::unexpected("it uses more than storage buffers and push constants");
            }

            made.add_msl_resource_binding({
                .stage = spv::ExecutionModelGLCompute,
                .desc_set = spirv_cross::kPushConstDescSet,
                .binding = spirv_cross::kPushConstBinding,
                .msl_buffer = 0,
            });
            for (const auto& buffer : resources.storage_buffers) {
                const auto set = made.get_decoration(buffer.id, spv::DecorationDescriptorSet);
                const auto binding = made.get_decoration(buffer.id, spv::DecorationBinding);
                if (set != 0) {
                    return std::unexpected(std::format(
                        "'{}' is in set {}, and only set 0 has buffers in Metal", buffer.name, set));
                }

                made.add_msl_resource_binding({
                    .stage = spv::ExecutionModelGLCompute,
                    .desc_set = set,
                    .binding = binding,
                    .msl_buffer = binding + 1,
                });
            }

            auto result = shader{.name = std::move(name), .text = {}, .function = {}};
            for (const auto& constant : made.get_specialization_constants()) {
                const auto number = constant.constant_id;
                const auto& value = made.get_constant(constant.id);
                const auto type = made.get_type(value.constant_type).basetype;
                const auto is_float = type == spirv_cross::SPIRType::Float;
                if (!is_float && type != spirv_cross::SPIRType::Boolean &&
                    type != spirv_cross::SPIRType::Int && type != spirv_cross::SPIRType::UInt) {
                    return std::unexpected(
                        std::format("specialization constant {} is not a bool or a 32-bit number", number));
                }

                made.keep_open(constant.id);
                result.text +=
                    std::format("#ifndef REI_{0}\n#define REI_{0} {1}u\n#endif\n", number, value.scalar());
                result.text +=
                    is_float
                        ? std::format("#define SPIRV_CROSS_CONSTANT_ID_{0} as_type<float>(REI_{0})\n", number)
                        : std::format("#define SPIRV_CROSS_CONSTANT_ID_{0} REI_{0}\n", number);
            }

            const auto text = without_last_continue(made.compile());
            if (made.needs_buffer_size_buffer()) {
                return std::unexpected("it asks for the length of a buffer, which Metal does not know");
            }
            if (text.contains("bfloat16_t")) {
                // SPIRV-Cross writes constants of the type bfloat with the name of the type in GLSL.
                result.text += "#define bfloat16_t bfloat\n";
            }
            result.text += text;

            auto axes = std::array<spirv_cross::SpecializationConstant, 3>{};
            made.get_work_group_size_specialization_constants(axes[0], axes[1], axes[2]);
            for (const auto& [index, axis, constant] :
                 std::views::zip(std::views::iota(0U), result.group, axes)) {
                axis.threads = made.get_execution_mode_argument(spv::ExecutionModeLocalSize, index);
                if (constant.id != spirv_cross::ConstantID{0}) {
                    axis.constant = constant.constant_id;
                }
            }
            result.function =
                made.get_cleansed_entry_point_name(entries.front().name, spv::ExecutionModelGLCompute);

            return result;
        } catch (const spirv_cross::CompilerError& problem) {
            return std::unexpected(problem.what());
        }
    }

    auto header_of(std::span<const shader> shaders, std::string_view name_space) -> std::string {
        auto header = std::string{};
        const auto line = [&]<typename... ValueTypes>(std::format_string<ValueTypes...> text,
                                                      ValueTypes&&... values) -> void {
            std::format_to(std::back_inserter(header), text, std::forward<ValueTypes>(values)...);
            header += '\n';
        };

        line("#pragma once\n");
        line("#include <array>\n");
        line("#include \"rei/gpu/metal/shader.hpp\"\n");
        line("namespace {} {{", name_space);
        line("    inline constexpr auto texts = std::to_array<rei::gpu::metal::shader_text>({{");
        for (const auto& [name, text, function, group] : shaders) {
            line("        {{");
            line("            .name = \"{}\",", name);
            line("            .text = R\"metal({})metal\",", text);
            line("            .function = \"{}\",", function);
            line("            .group = {{{{");
            for (const auto& [threads, constant] : group) {
                line("                {{.threads = {}{}}},", threads,
                     constant ? std::format(", .constant = {}", *constant) : "");
            }
            line("            }}}},");
            line("        }},");
        }
        line("    }});");
        line("}} // namespace {}", name_space);

        return header;
    }
} // namespace

auto main(int argc, char** argv) -> int {
    const auto arguments = std::span{argv, static_cast<std::size_t>(argc)}.subspan(1) |
                           std::ranges::to<std::vector<std::string>>();
    if (arguments.size() < 6 || arguments.size() % 2 != 0 || arguments[0] != "--namespace" ||
        arguments[2] != "--output") {
        std::println(stderr, "usage: text --namespace NAME --output HEADER (NAME MODULE.spv)...");
        return 1;
    }

    auto shaders = std::vector<shader>{};
    for (auto i = 4uz; i < arguments.size(); i += 2) {
        auto source = std::ifstream{arguments[i + 1], std::ios::binary};
        const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{source}, {}};
        auto words = std::vector<std::uint32_t>(bytes.size() / sizeof(std::uint32_t));
        std::memcpy(words.data(), bytes.data(), words.size() * sizeof(std::uint32_t));

        auto made = converted(arguments[i], std::move(words));
        if (!made) {
            std::println(stderr, "error: {}: {}", arguments[i], made.error());
            return 1;
        }
        shaders.push_back(std::move(*made));
    }

    auto header = std::ofstream{arguments[3], std::ios::binary};
    header << header_of(shaders, arguments[1]);
    header.close();
    if (header.fail()) {
        std::println(stderr, "error: can't write {}", arguments[3]);
        return 1;
    }

    return 0;
}
