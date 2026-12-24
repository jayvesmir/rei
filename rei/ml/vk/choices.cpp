#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/winograd.hpp"
#include "rei/ml/vk/kernels/convolve.hpp"
#include "rei/ml/vk/kernels/convolve_tiles.hpp"
#include "rei/ml/vk/kernels/correlate.hpp"
#include "rei/ml/vk/kernels/correlate_tiles.hpp"
#include "rei/ml/vk/kernels/matmul.hpp"
#include "rei/ml/vk/kernels/matrices.hpp"
#include "rei/ml/vk/kernels/winograd_apart.hpp"
#include "rei/ml/vk/kernels/winograd_together.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    namespace {
        using ml::detail::operation;

        constexpr auto names_of_roles = std::to_array<std::string_view>({
            "convolve",
            "convolve_transposed",
            "convolve_weight_slope",
        });
        constexpr auto names_of_preferences = std::to_array<std::string_view>({
            "speed",
            "accuracy",
            "matrices",
            "plain compute",
        });

        auto shader_of(std::string_view kernel, std::uint32_t variant)
            -> std::expected<gpu::vk::shader, rei::error> {
            if (kernel == "matmul") {
                return compute(static_cast<kernels::matmul::variant>(variant));
            }
            if (kernel == "matrices") {
                return compute(static_cast<kernels::matrices::variant>(variant));
            }
            if (kernel == "convolve") {
                return compute(static_cast<kernels::convolve::variant>(variant));
            }
            if (kernel == "convolve_tiles") {
                return compute(static_cast<kernels::convolve_tiles::variant>(variant));
            }
            if (kernel == "correlate") {
                return compute(static_cast<kernels::correlate::variant>(variant));
            }
            if (kernel == "correlate_tiles") {
                return compute(static_cast<kernels::correlate_tiles::variant>(variant));
            }

            return std::unexpected(
                rei::error{ml::error_code::no_kernel, std::format("there is no kernel {}", kernel)});
        }

        auto hash_of_shaders(std::string_view kernel, std::uint32_t variant)
            -> std::expected<std::uint64_t, rei::error> {
            if (kernel == "winograd" && detail::is_a_tile_of_winograd(variant)) {
                return detail::hash_of(
                    kernels::matmul::float32_spirv,
                    detail::hash_of(kernels::winograd_together::float32_spirv,
                                    detail::hash_of(kernels::winograd_apart::float32_spirv)));
            }

            return shader_of(kernel, variant).transform([](const gpu::vk::shader& shader) -> std::uint64_t {
                return detail::hash_of(shader.spirv());
            });
        }

        auto runs(const detail::facts& facts, const vk::tuned_operation& entry) -> bool {
            static constexpr auto on_matrices =
                std::to_array<std::string_view>({"matrices", "convolve_tiles", "correlate_tiles"});
            if (!std::ranges::contains(on_matrices, entry.kernel)) {
                return !entry.lanes;
            }

            return std::ranges::contains(facts.features, gpu::vk::feature::cooperative_matrix_khr) &&
                   entry.lanes && std::has_single_bit(*entry.lanes) && *entry.lanes >= facts.subgroups.min &&
                   *entry.lanes <= facts.subgroups.max;
        }

        auto lanes_of(const detail::choice& choice) -> std::optional<std::uint32_t> {
            return choice.path == ml::path::hardware ? std::optional{choice.constants.front().bits}
                                                     : std::nullopt;
        }
    } // namespace

    auto operands_of(const ml::array& array) -> std::vector<ml::shape> {
        const auto& source = operation::of(array);
        const auto is_product = std::holds_alternative<nodes::matmul>(source.node());

        return source.inputs() | std::views::transform([&](const ml::array& operand) -> ml::shape {
                   const auto extents = operand.shape().extents();
                   return is_product && detail::is_one_matrix(operand)
                              ? ml::shape{extents[extents.size() - 2], extents.back()}
                              : operand.shape();
               }) |
               std::ranges::to<std::vector>();
    }

    auto operation_of(const ml::array& array) -> std::string {
        const auto& source = operation::of(array);
        const auto inputs = source.inputs();
        const auto operands = detail::operands_of(array);
        const auto* const convolved = std::get_if<nodes::convolve>(&source.node());

        auto text = std::format(
            "{} of {} {} and {} {} to {}",
            convolved == nullptr ? "matmul" : names_of_roles[std::to_underlying(convolved->target)],
            inputs[0].dtype(), operands[0], inputs[1].dtype(), operands[1], array.shape());
        if (convolved != nullptr) {
            const auto& [stride, padding, dilation, groups, multiply_in] = convolved->options;
            std::format_to(std::back_inserter(text), ", stride {}, padding {}, dilation {}, groups {}",
                           stride, padding, dilation, groups);
            if (multiply_in) {
                std::format_to(std::back_inserter(text), ", multiply_in {}", *multiply_in);
            }
        }

        return text;
    }

    auto candidates(const detail::facts& facts, const ml::array& array) -> std::vector<detail::candidate> {
        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> std::vector<detail::candidate> {
                if constexpr (std::same_as<NodeType, nodes::matmul> ||
                              std::same_as<NodeType, nodes::convolve>) {
                    return detail::choose(facts, node, array)
                        .transform([&](const detail::choice&) -> std::vector<detail::candidate> {
                            return detail::candidates(facts, node, array);
                        })
                        .value_or(std::vector<detail::candidate>{});
                } else {
                    return {};
                }
            },
            operation::of(array).node());
    }

    // FNV-1a in 64 bits, by Glenn Fowler, Landon Curt Noll and Kiem-Phong Vo
    // (RFC 9923, https://www.rfc-editor.org/rfc/rfc9923).
    auto hash_of(std::span<const std::uint32_t> words, std::uint64_t before) noexcept -> std::uint64_t {
        auto hash = before;
        for (const auto byte : std::as_bytes(words)) {
            hash = (hash ^ std::to_integer<std::uint64_t>(byte)) * 0x100000001B3;
        }

        return hash;
    }

    auto entry_of(const ml::array& array, const detail::candidate& candidate)
        -> std::expected<vk::tuned_operation, rei::error> {
        return hash_of_shaders(candidate.kernel, candidate.choice.variant)
            .transform([&](std::uint64_t hash) -> vk::tuned_operation {
                return {
                    .operation = detail::operation_of(array),
                    .kernel = std::string{candidate.kernel},
                    .variant = candidate.choice.variant,
                    .lanes = lanes_of(candidate.choice),
                    .shader = hash,
                };
            });
    }

    auto table_of(const detail::facts& facts, const vk::tuning& tuning, std::string_view device)
        -> detail::table {
        auto table = detail::table{};
        const auto count = tuning.operations.size();
        if (count > 0 && tuning.device != device) {
            table.unused.push_back(std::format("all {} operations: they were measured on {}, this is {}",
                                               count, tuning.device, device));
            return table;
        }
        if (count > 0 && facts.prefer != vk::preference::speed) {
            table.unused.push_back(std::format("all {} operations: the engine prefers {}, whatever is faster",
                                               count,
                                               names_of_preferences[std::to_underlying(facts.prefer)]));
            return table;
        }

        for (const auto& entry : tuning.operations) {
            const auto hash = hash_of_shaders(entry.kernel, entry.variant);
            if (!hash) {
                table.unused.push_back(std::format("{}: {}", entry.operation, hash.error().detail()));
            } else if (*hash != entry.shader) {
                table.unused.push_back(std::format("{}: the shader of {} has changed since it was measured",
                                                   entry.operation, entry.kernel));
            } else if (!runs(facts, entry)) {
                table.unused.push_back(std::format("{}: this device does not run {} in {}", entry.operation,
                                                   entry.kernel,
                                                   entry.lanes ? std::format("{} lanes", *entry.lanes)
                                                               : "a number of lanes that is not given"));
            } else if (!table.choices.emplace(entry.operation, entry).second) {
                table.unused.push_back(std::format("{}: the table has it twice", entry.operation));
            }
        }

        return table;
    }

    auto pick(const detail::facts& facts, const ml::array& array,
              std::span<const detail::candidate> candidates) -> detail::choice {
        const auto first_that = [&](const auto& fits) -> detail::choice {
            const auto found = std::ranges::find_if(candidates, fits);
            return found == candidates.end() ? candidates.front().choice : found->choice;
        };

        const auto takes_matrices = facts.prefer == vk::preference::matrices;
        if (takes_matrices || facts.prefer == vk::preference::plain) {
            return first_that([&](const detail::candidate& each) -> bool {
                return (each.choice.path == ml::path::hardware) == takes_matrices;
            });
        }
        if (facts.tuned.empty()) {
            return candidates.front().choice;
        }

        const auto tuned = facts.tuned.find(detail::operation_of(array));
        if (tuned == facts.tuned.end()) {
            return candidates.front().choice;
        }

        const auto& [operation, kernel, variant, lanes, shader] = tuned->second;
        return first_that([&](const detail::candidate& each) -> bool {
            return each.kernel == kernel && each.choice.variant == variant && lanes_of(each.choice) == lanes;
        });
    }
} // namespace rei::ml::vk::detail
