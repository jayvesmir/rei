#include "rei/ml/backend/plan.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace {
        using ml::detail::operation;
    } // namespace

    auto plan::index_of(const ml::array& array) const -> std::size_t {
        return *places.find(operation::id_of(array));
    }

    auto add_reader(std::vector<backend::read_step>& reads, std::size_t step) -> void {
        const auto place =
            std::ranges::lower_bound(reads, step, std::ranges::greater{}, &backend::read_step::step);
        if (place != reads.end() && place->step == step) {
            place->readers++;
        } else {
            reads.insert(place, {.step = step, .readers = 1});
        }
    }

    auto is_computed(const ml::detail::node& node) -> bool {
        return std::visit(
            []<typename NodeType>(const NodeType&) -> bool {
                return !backend::value_node<NodeType> && !backend::view_node<NodeType>;
            },
            node);
    }

    auto is_rectifier(const nodes::unary& node) noexcept -> bool {
        return node.function == nodes::function::relu || node.function == nodes::function::leaky_relu;
    }

    auto plan_of(ml::detail::walk walk) -> backend::plan {
        auto made = backend::plan{
            .order = std::move(walk.order),
            .places = std::move(walk.places),
            .claims = std::move(walk.claims),
        };
        made.steps.resize(made.order.size());

        for (const auto& [array, step] : std::views::zip(made.order, made.steps)) {
            if (std::holds_alternative<nodes::kernel>(operation::of(array).node())) {
                const auto results = operation::results_of(array);
                const auto is_first = operation::id_of(results.front()) == operation::id_of(array);
                step.results = is_first ? results.size() : 0;
            }
            if (step.results == 0) {
                continue;
            }
            for (const auto& input : operation::of(array).inputs()) {
                step.reads.push_back(made.index_of(input));
                made.steps[step.reads.back()].readers++;
            }
        }
        for (auto index = 0uz; index < made.order.size(); index++) {
            const auto results = std::span{made.steps}.subspan(index, made.steps[index].results);
            const auto accounted = std::ranges::fold_left(
                results | std::views::transform(&backend::step::readers), results.size(), std::plus{});
            const auto held = operation::references_to(made.order[index]) > accounted;
            for (auto& result : results) {
                result.held = held;
            }
        }

        return made;
    }

    auto plan_of(std::span<const ml::array> arrays) -> backend::plan {
        return backend::plan_of(ml::detail::walk_from(arrays));
    }

    auto explained(const backend::plan& plan) -> std::vector<ml::engine_step> {
        auto steps = std::vector<ml::engine_step>{};
        for (const auto& [array, step] : std::views::zip(plan.order, plan.steps)) {
            const auto& source = operation::of(array);
            if (!backend::is_computed(source.node()) || step.is_replaced || step.results == 0 ||
                array.evaluated()) {
                continue;
            }

            const auto name_of = [](const ml::array& each) -> std::string_view {
                return ml::detail::name_of(operation::of(each).node());
            };
            auto names = std::vector<std::string_view>{};
            if (step.tail) {
                names.append_range(step.tail->replaced | std::views::transform(name_of));
            }
            for (const auto& [index, word] : step.chain.value_or(backend::chain{})) {
                if (plan.steps[index].is_replaced) {
                    names.push_back(name_of(plan.order[index]));
                }
            }
            for (const auto& [index, is_turned] : step.sum.value_or(backend::sum_of_products{})) {
                names.push_back(name_of(plan.order[index]));
            }
            if (step.group) {
                const auto& joined = plan.groups[*step.group].steps;
                for (const auto index : joined | std::views::take(joined.size() - 1)) {
                    names.push_back(name_of(plan.order[index]));
                }
            }
            names.push_back(name_of(array));

            steps.push_back({
                .operation = std::string{names.front()},
                .dtype = array.dtype(),
                .shape = array.shape(),
                .path = step.choice.path,
                .kernel = step.choice.kernel,
                .location = source.location(),
                .fused = names | std::views::drop(1) | std::ranges::to<std::vector>(),
                .held = step.held,
            });
        }

        return steps;
    }
} // namespace rei::ml::backend
