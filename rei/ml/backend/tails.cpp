#include "rei/ml/backend/tails.hpp"

#include <cstddef>
#include <optional>
#include <ranges>
#include <utility>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    namespace {
        using ml::detail::operation;

        auto is_convolution(const ml::array& array) -> bool {
            const auto* const node = std::get_if<nodes::convolve>(&operation::of(array).node());

            return node != nullptr && node->target != nodes::role::second;
        }

        auto is_binary(const ml::array& array, nodes::binary wanted) -> bool {
            const auto* const node = std::get_if<nodes::binary>(&operation::of(array).node());

            return node != nullptr && *node == wanted;
        }

        auto is_one_number_per_channel(const ml::array& factor) -> bool {
            const auto& source = operation::of(factor);
            if (std::holds_alternative<nodes::full>(source.node())) {
                return true;
            }
            if (!std::holds_alternative<nodes::broadcast>(source.node()) || factor.evaluated()) {
                return false;
            }

            const auto& given = source.inputs().front().shape();
            const auto rank = given.extents().size();
            const auto channels = rank < 3 ? 1 : given.extents()[rank - 3];

            return given.elements() == channels;
        }

        auto up_to_the_factor(const ml::array& last, const backend::is_private& is_private)
            -> std::optional<backend::tail_steps> {
            if (is_convolution(last)) {
                return backend::tail_steps{};
            }
            if (!is_binary(last, nodes::binary::multiply)) {
                return std::nullopt;
            }

            const auto inputs = operation::of(last).inputs();
            for (const auto side : {0uz, 1uz}) {
                const auto& before = inputs[side];
                const auto& factor = inputs[1 - side];
                if (is_convolution(before) && is_private(before) && is_one_number_per_channel(factor)) {
                    return backend::tail_steps{.replaced = {before}, .factor = factor};
                }
            }

            return std::nullopt;
        }

        auto up_to_the_addend(const ml::array& last, const backend::is_private& is_private)
            -> std::optional<backend::tail_steps> {
            if (!is_binary(last, nodes::binary::add)) {
                return up_to_the_factor(last, is_private);
            }

            const auto inputs = operation::of(last).inputs();
            for (const auto side : {0uz, 1uz}) {
                const auto& before = inputs[side];
                if (!is_private(before)) {
                    continue;
                }
                if (auto found = up_to_the_factor(before, is_private)) {
                    found->replaced.push_back(before);
                    found->addend = inputs[1 - side];

                    return found;
                }
            }

            return std::nullopt;
        }
    } // namespace

    auto tail_ending_in(const ml::array& last, const backend::is_private& is_private)
        -> std::optional<backend::tail_steps> {
        if (is_convolution(last)) {
            return std::nullopt;
        }

        const auto& source = operation::of(last);
        const auto* const unary = std::get_if<nodes::unary>(&source.node());
        if (unary == nullptr) {
            return up_to_the_addend(last, is_private);
        }

        const auto& input = source.inputs().front();
        const auto is_rectifier =
            unary->function == nodes::function::relu || unary->function == nodes::function::leaky_relu;
        if (!is_rectifier || !is_private(input)) {
            return std::nullopt;
        }

        auto found = up_to_the_addend(input, is_private);
        if (found) {
            found->replaced.push_back(input);
            found->function = *unary;
        }

        return found;
    }

    auto join_tails(backend::plan& plan, const backend::tail_rule& takes_a_tail) -> void {
        const auto is_private = [&](const ml::array& array) -> bool {
            const auto& step = plan.steps[plan.index_of(array)];
            return step.readers == 1 && !step.held && !step.is_replaced && !step.group && !array.evaluated();
        };

        for (const auto index : std::views::iota(0uz, plan.order.size()) | std::views::reverse) {
            const auto& array = plan.order[index];
            auto& step = plan.steps[index];
            if (step.is_replaced || step.group || array.evaluated()) {
                continue;
            }

            auto tail = backend::tail_ending_in(array, is_private);
            if (!tail) {
                continue;
            }
            const auto& source = tail->replaced.front();
            const auto& node = std::get<nodes::convolve>(operation::of(source).node());
            const auto& choice = plan.steps[plan.index_of(source)].choice;
            if (!takes_a_tail(node, choice, source)) {
                continue;
            }

            step.choice = choice;
            auto reads = std::move(step.reads);
            for (const auto& each : tail->replaced) {
                auto& replaced = plan.steps[plan.index_of(each)];
                replaced.is_replaced = true;
                reads.append_range(replaced.reads);
            }
            std::erase_if(reads, [&](std::size_t read) -> bool { return plan.steps[read].is_replaced; });
            step.reads = std::move(reads);
            step.tail = std::move(tail);
        }
    }
} // namespace rei::ml::backend
