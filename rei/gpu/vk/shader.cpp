#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include "spirv-tools/libspirv.hpp"
#include "spirv_reflect/spirv_reflect.h"

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/gpu/vk/detail/local_size.hpp"
#include "rei/gpu/vk/detail/spirv.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/shader.hpp"

namespace rei::gpu::vk {
    namespace {
        constexpr auto reflect_results = std::to_array<std::string_view>({
            "success",
            "not ready",
            "parse failed",
            "allocation failed",
            "range exceeded",
            "null pointer",
            "internal error",
            "count mismatch",
            "element not found",
            "invalid code size",
            "invalid magic number",
            "unexpected end of file",
            "invalid ID reference",
            "set number overflow",
            "invalid storage class",
            "recursion",
            "invalid instruction",
            "unexpected block data",
            "invalid block member reference",
            "invalid entry point",
            "invalid execution mode",
            "maximum recursion exceeded",
        });

        auto validate(std::span<const std::uint32_t> spirv) -> std::expected<void, rei::error> {
            auto problem = std::string{};
            auto validator = spvtools::SpirvTools{SPV_ENV_VULKAN_1_4};
            validator.SetMessageConsumer([&](spv_message_level_t level, [[maybe_unused]] const char* source,
                                             [[maybe_unused]] const spv_position_t& position,
                                             const char* message) -> void {
                if (level <= SPV_MSG_ERROR && problem.empty()) {
                    const auto text = std::string_view{message};
                    problem = text.substr(0, text.find('\n'));
                }
            });

            auto rules = spvtools::ValidatorOptions{};
            rules.SetScalarBlockLayout(true);
            rules.SetWorkgroupScalarBlockLayout(true);
            rules.SetAllowLocalSizeId(true);
            rules.SetAllowOffsetTextureOperand(true);
            rules.SetAllowVulkan32BitBitwise(true);
            if (!validator.Validate(spirv.data(), spirv.size(), rules)) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_spirv,
                    std::format("the module is not valid SPIR-V: {}", problem),
                });
            }

            return {};
        }

        auto reflect_error(SpvReflectResult result) -> rei::error {
            const auto index = static_cast<std::size_t>(result);

            return rei::error{
                vk::error_code::invalid_spirv,
                std::format("SPIRV-Reflect refused the module: {}",
                            index < reflect_results.size() ? reflect_results[index] : "unknown result"),
            };
        }

        auto name_of(const SpvReflectEntryPoint& entry) -> std::string_view {
            return entry.name != nullptr ? entry.name : "";
        }

        auto shared_memory_of(const SpvReflectShaderModule& module, const SpvReflectEntryPoint& entry)
            -> std::uint64_t {
            constexpr auto header_words = std::size_t{5};
            constexpr auto first_with_whole_interfaces = 0x00010400U;

            const auto words =
                std::span{spvReflectGetCode(&module), spvReflectGetCodeSize(&module) / sizeof(std::uint32_t)};
            const auto shares_all = words[1] < first_with_whole_interfaces && module.entry_point_count == 1;

            auto known = std::unordered_map<std::uint32_t, std::uint64_t>{};
            auto listed = std::span<const std::uint32_t>{};
            auto total = std::uint64_t{};
            for (auto i = header_words; i < words.size(); i += words[i] >> 16U) {
                const auto given = words.subspan(i, words[i] >> 16U);
                switch (words[i] & 0xFFFFU) {
                case SpvOpCapability:
                    if (given[1] == SpvCapabilityWorkgroupMemoryExplicitLayoutKHR) {
                        return 0;
                    }
                    break;
                case SpvOpEntryPoint:
                    if (given[2] == entry.id) {
                        listed = given.subspan(4 + (std::strlen(entry.name) / sizeof(std::uint32_t)));
                    }
                    break;
                case SpvOpTypeBool:
                    known[given[1]] = 4;
                    break;
                case SpvOpTypeInt:
                case SpvOpTypeFloat:
                    known[given[1]] = given[2] / 8;
                    break;
                case SpvOpTypeVector:
                case SpvOpTypeMatrix:
                    known[given[1]] = known[given[2]] * given[3];
                    break;
                case SpvOpTypeArray:
                    known[given[1]] = known[given[2]] * known[given[3]];
                    break;
                case SpvOpTypeStruct:
                    for (const auto member : given | std::views::drop(2)) {
                        known[given[1]] += known[member];
                    }
                    break;
                case SpvOpTypePointer:
                    known[given[1]] = given[2] == SpvStorageClassPhysicalStorageBuffer ? 8 : known[given[3]];
                    break;
                case SpvOpConstant:
                case SpvOpSpecConstant:
                    known[given[2]] = given[3];
                    break;
                case SpvOpVariable:
                    if (given[3] == SpvStorageClassWorkgroup &&
                        (shares_all || std::ranges::contains(listed, given[2]))) {
                        total += known[given[1]];
                    }
                    break;
                case SpvOpFunction:
                    return total;
                default:
                    break;
                }
            }

            return total;
        }
    } // namespace

    shader::shader(std::shared_ptr<const shader::state> state) noexcept : m_state(std::move(state)) {}

    auto shader::make(std::span<const std::uint32_t> spirv, std::string_view entry_point)
        -> std::expected<vk::shader, rei::error> {
        if (const auto valid = validate(spirv); !valid) {
            return std::unexpected(valid.error());
        }

        auto state = std::make_shared<shader::state>();
        state->spirv.assign_range(spirv);

        auto reflected = SpvReflectShaderModule{};
        const auto result = spvReflectCreateShaderModule2(SPV_REFLECT_MODULE_FLAG_NO_COPY, spirv.size_bytes(),
                                                          state->spirv.data(), &reflected);
        const auto module = std::unique_ptr<SpvReflectShaderModule, decltype(&spvReflectDestroyShaderModule)>{
            &reflected, spvReflectDestroyShaderModule};
        if (result != SPV_REFLECT_RESULT_SUCCESS) {
            return std::unexpected(reflect_error(result));
        }

        const auto entry_points = std::span{reflected.entry_points, reflected.entry_point_count};
        const auto names = entry_points | std::views::transform(name_of) |
                           std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>();

        if (entry_points.empty()) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_spirv,
                "the module has no entry point",
            });
        }
        if (entry_point.empty() && entry_points.size() > 1) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("the module has {} entry points ({}), name one", entry_points.size(), names),
            });
        }

        const auto entry = entry_point.empty() ? entry_points.begin()
                                               : std::ranges::find(entry_points, entry_point, name_of);
        if (entry == entry_points.end()) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("the module has no entry point '{}', it has {}", entry_point, names),
            });
        }

        state->stage = static_cast<vk::shader_stage>(entry->shader_stage);
        state->entry_point = name_of(*entry);
        if (state->stage != vk::shader_stage::vertex && state->stage != vk::shader_stage::fragment &&
            state->stage != vk::shader_stage::compute) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_argument,
                std::format("entry point '{}' is neither a vertex, a fragment nor a compute shader",
                            state->entry_point),
            });
        }
        if (state->stage == vk::shader_stage::compute) {
            const auto size = detail::local_size_of(reflected, *entry);
            state->local_size = {.width = size[0], .height = size[1], .depth = size[2]};
            state->shared_memory = shared_memory_of(reflected, *entry);
        }

        const auto used_bindings = std::span{entry->used_uniforms, entry->used_uniform_count};
        for (const auto& binding :
             std::span{reflected.descriptor_bindings, reflected.descriptor_binding_count}) {
            if (!std::ranges::contains(used_bindings, binding.spirv_id)) {
                continue;
            }

            const auto type =
                static_cast<vk::descriptor_type>(std::bit_cast<std::uint32_t>(binding.descriptor_type));
            const auto name = std::string_view{binding.name != nullptr ? binding.name : ""};
            const auto block =
                binding.type_description != nullptr && binding.type_description->type_name != nullptr
                    ? std::string_view{binding.type_description->type_name}
                    : std::string_view{};
            const auto storage =
                type == vk::descriptor_type::storage_buffer || type == vk::descriptor_type::storage_image;
            const auto writable =
                storage && (binding.decoration_flags & SPV_REFLECT_DECORATION_NON_WRITABLE) == 0;
            state->bindings.push_back({
                .set = binding.set,
                .binding = binding.binding,
                .type = type,
                .count = binding.count,
                .writable = writable,
                .name = std::string{name.empty() ? block : name},
            });
            state->writes = state->writes || writable;
        }

        if (state->stage == vk::shader_stage::vertex) {
            for (const SpvReflectInterfaceVariable* variable :
                 std::span{entry->input_variables, entry->input_variable_count}) {
                const auto& input = *variable;
                if ((input.decoration_flags & SPV_REFLECT_DECORATION_BUILT_IN) == 0) {
                    state->inputs.push_back({
                        .location = input.location,
                        .format = static_cast<vk::format>(std::bit_cast<std::int32_t>(input.format)),
                        .name = input.name != nullptr ? input.name : "",
                    });
                }
            }
        }

        state->constants = std::span{reflected.spec_constants, reflected.spec_constant_count} |
                           std::views::transform(&SpvReflectSpecializationConstant::constant_id) |
                           std::ranges::to<std::vector>();

        const auto used_blocks = std::span{entry->used_push_constants, entry->used_push_constant_count};
        for (const auto& block :
             std::span{reflected.push_constant_blocks, reflected.push_constant_block_count}) {
            if (std::ranges::contains(used_blocks, block.spirv_id)) {
                state->push_constant_size = std::max(state->push_constant_size, block.size);
            }
        }

        state->capabilities =
            std::span{reflected.capabilities, reflected.capability_count} |
            std::views::transform([](const SpvReflectCapability& capability) -> std::uint32_t {
                return std::bit_cast<std::uint32_t>(capability.value);
            }) |
            std::ranges::to<std::vector>();
        state->writes = state->writes ||
                        std::ranges::contains(state->capabilities,
                                              std::uint32_t{SpvCapabilityPhysicalStorageBufferAddresses});

        return vk::shader{std::move(state)};
    }

    auto shader::load(const std::filesystem::path& file, std::string_view entry_point)
        -> std::expected<vk::shader, rei::error> {
        return detail::read_file(file).and_then([&](const std::vector<std::byte>& data)
                                                    -> std::expected<vk::shader, rei::error> {
            if (detail::content_of(data) == detail::shader_content::source) {
                return std::unexpected(rei::error{
                    vk::error_code::invalid_spirv,
                    std::format("{} is Slang source, load it through a vk::shader_compiler",
                                core::detail::path_text(file)),
                });
            }

            return detail::spirv_words(data)
                .and_then(
                    [&](const std::vector<std::uint32_t>& words) -> std::expected<vk::shader, rei::error> {
                        return shader::make(words, entry_point);
                    })
                .transform_error([&](const rei::error& error) -> rei::error {
                    return rei::error{error.code(),
                                      std::format("{}: {}", core::detail::path_text(file), error.detail()),
                                      error.location()};
                });
        });
    }

    auto shader::stage() const noexcept -> vk::shader_stage {
        return m_state->stage;
    }

    auto shader::entry_point() const noexcept -> std::string_view {
        return m_state->entry_point;
    }

    auto shader::local_size() const noexcept -> vk::extent {
        return m_state->local_size;
    }

    auto shader::shared_memory() const noexcept -> std::uint64_t {
        return m_state->shared_memory;
    }

    auto shader::bindings() const noexcept -> std::span<const vk::shader_binding> {
        return m_state->bindings;
    }

    auto shader::spirv() const noexcept -> std::span<const std::uint32_t> {
        return m_state->spirv;
    }

    auto detail::read_file(const std::filesystem::path& file)
        -> std::expected<std::vector<std::byte>, rei::error> {
        if (auto status = std::error_code{}; std::filesystem::is_directory(file, status)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::is_a_directory),
                "failed to read " + core::detail::path_text(file),
            });
        }

        errno = 0;
        auto source = std::ifstream{file, std::ios::binary};
        auto bytes = std::vector<std::byte>{};
        auto piece = std::array<char, 16uz * 1024>{};
        while (source.read(piece.data(), static_cast<std::streamsize>(piece.size())) || source.gcount() > 0) {
            bytes.append_range(
                std::as_bytes(std::span{piece}.first(static_cast<std::size_t>(source.gcount()))));
        }

        if (!source.is_open() || source.bad()) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                "failed to read " + core::detail::path_text(file),
            });
        }

        return bytes;
    }

    auto detail::content_of(std::span<const std::byte> data) noexcept -> detail::shader_content {
        auto first = std::uint32_t{};
        if (data.size() >= sizeof(first)) {
            std::memcpy(&first, data.data(), sizeof(first));
        }

        if (first == SpvMagicNumber) {
            return detail::shader_content::spirv;
        }
        if (!data.empty() && !std::ranges::contains(data, std::byte{0})) {
            return detail::shader_content::source;
        }

        return detail::shader_content::neither;
    }

    auto detail::spirv_words(std::span<const std::byte> data)
        -> std::expected<std::vector<std::uint32_t>, rei::error> {
        if (data.size() % sizeof(std::uint32_t) != 0) {
            return std::unexpected(rei::error{
                vk::error_code::invalid_spirv,
                std::format("{} bytes isn't a whole number of SPIR-V words", data.size()),
            });
        }

        auto words = std::vector<std::uint32_t>(data.size() / sizeof(std::uint32_t));
        std::memcpy(words.data(), data.data(), data.size());

        return words;
    }

    auto detail::entry_points(std::span<const std::uint32_t> spirv)
        -> std::expected<std::vector<std::string>, rei::error> {
        if (const auto valid = validate(spirv); !valid) {
            return std::unexpected(valid.error());
        }

        auto reflected = SpvReflectShaderModule{};
        const auto result = spvReflectCreateShaderModule2(SPV_REFLECT_MODULE_FLAG_NO_COPY, spirv.size_bytes(),
                                                          spirv.data(), &reflected);
        const auto module = std::unique_ptr<SpvReflectShaderModule, decltype(&spvReflectDestroyShaderModule)>{
            &reflected, spvReflectDestroyShaderModule};
        if (result != SPV_REFLECT_RESULT_SUCCESS) {
            return std::unexpected(reflect_error(result));
        }

        return std::span{reflected.entry_points, reflected.entry_point_count} |
               std::views::transform(name_of) | std::ranges::to<std::vector<std::string>>();
    }
} // namespace rei::gpu::vk
