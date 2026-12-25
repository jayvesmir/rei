#include "rei/ml/vk/detail/plan.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <ranges>
#include <span>
#include <utility>
#include <variant>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::vk::detail {
    namespace {
        using ml::detail::operation;
    } // namespace

    auto plan::index_of(const ml::array& array) const -> std::size_t {
        return *places.find(operation::id_of(array));
    }

    auto plan_of(std::span<const ml::array> arrays) -> detail::plan {
        auto [order, places] = ml::detail::walk_from(arrays);
        auto made = detail::plan{.order = std::move(order), .places = std::move(places)};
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
                results | std::views::transform(&detail::step::readers), results.size(), std::plus{});
            const auto held = operation::references_to(made.order[index]) > accounted;
            for (auto& result : results) {
                result.held = held;
            }
        }

        return made;
    }
} // namespace rei::ml::vk::detail
