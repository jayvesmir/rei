#include "rei/ml/backend/gpu/choices.hpp"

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
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::backend {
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
                   return is_product && backend::is_one_matrix(operand)
                              ? ml::shape{extents[extents.size() - 2], extents.back()}
                              : operand.shape();
               }) |
               std::ranges::to<std::vector>();
    }

    auto operation_of(const ml::array& array) -> std::string {
        const auto& source = operation::of(array);
        const auto inputs = source.inputs();
        const auto operands = backend::operands_of(array);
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

    auto candidates(const backend::facts& facts, const ml::array& array) -> std::vector<backend::candidate> {
        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> std::vector<backend::candidate> {
                if constexpr (std::same_as<NodeType, nodes::matmul> ||
                              std::same_as<NodeType, nodes::convolve>) {
                    return backend::choose(facts, node, array)
                        .transform([&](const backend::choice&) -> std::vector<backend::candidate> {
                            return backend::candidates(facts, node, array);
                        })
                        .value_or(std::vector<backend::candidate>{});
                } else {
                    return {};
                }
            },
            operation::of(array).node());
    }

    auto choose([[maybe_unused]] const backend::facts& facts, [[maybe_unused]] const nodes::kernel& node,
                [[maybe_unused]] const ml::array& array) -> backend::chosen {
        return backend::choice{};
    }

    auto pick(const backend::facts& facts, const ml::array& array,
              std::span<const backend::candidate> candidates) -> backend::choice {
        const auto first_that = [&](const auto& fits) -> backend::choice {
            const auto found = std::ranges::find_if(candidates, fits);
            return found == candidates.end() ? candidates.front().choice : found->choice;
        };

        if (facts.matrix_units != ml::matrix_units::where_faster) {
            const auto takes_matrices = facts.matrix_units == ml::matrix_units::wherever_possible;
            return first_that([&](const backend::candidate& each) -> bool {
                return (each.choice.path == ml::path::hardware) == takes_matrices;
            });
        }
        if (facts.tuned.empty()) {
            return candidates.front().choice;
        }

        const auto tuned = facts.tuned.find(backend::operation_of(array));
        if (tuned == facts.tuned.end()) {
            return candidates.front().choice;
        }

        const auto& [kernel, variant, lanes] = tuned->second;
        return first_that([&](const backend::candidate& each) -> bool {
            return each.choice.kernel == kernel && each.choice.variant == variant &&
                   each.choice.lanes == lanes;
        });
    }
} // namespace rei::ml::backend
