#include "rei/ml/vk/detail/choices.hpp"

#include <algorithm>
#include <array>
#include <concepts>
#include <format>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    namespace {
        using ml::detail::operation;

        constexpr auto names_of_roles = std::to_array<std::string_view>({
            "convolve",
            "convolve_transposed",
            "convolve_weight_slope",
        });

        static_assert(names_of_roles.size() == std::to_underlying(nodes::role::second) + 1uz);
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

        const auto& [kernel, variant, lanes] = tuned->second;
        return first_that([&](const detail::candidate& each) -> bool {
            return each.choice.kernel == kernel && each.choice.variant == variant &&
                   each.choice.lanes == lanes;
        });
    }
} // namespace rei::ml::vk::detail
