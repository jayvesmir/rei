#include "rei/ml/backend/sums.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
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

        auto turns_matrices(const nodes::transpose& node) -> bool {
            const auto rank = node.order.size();
            if (rank < 2 || node.order[rank - 2] != rank - 1 || node.order[rank - 1] != rank - 2) {
                return false;
            }

            return std::ranges::equal(node.order | std::views::take(rank - 2),
                                      std::views::iota(0uz, rank - 2));
        }

        class sum_joiner {
          private:
            backend::plan& m_plan;
            const backend::sum_rule& m_takes;
            std::vector<std::size_t> m_products{};

            [[nodiscard]] auto _node_of(std::size_t index) const -> const ml::detail::node& {
                return operation::of(m_plan.order[index]).node();
            }

            [[nodiscard]] auto _products_behind(std::size_t read) const -> std::size_t {
                const auto& step = m_plan.steps[read];
                return step.readers == 1 && !step.held ? m_products[read] : 0;
            }

            [[nodiscard]] auto _products_in(std::size_t index) const -> std::size_t {
                const auto& array = m_plan.order[index];
                const auto& reads = m_plan.steps[index].reads;
                if (array.evaluated()) {
                    return 0;
                }

                return std::visit(
                    [&]<typename NodeType>(const NodeType& node) -> std::size_t {
                        if constexpr (std::same_as<NodeType, nodes::matmul>) {
                            return m_takes(array) ? 1 : 0;
                        } else if constexpr (std::same_as<NodeType, nodes::transpose>) {
                            return turns_matrices(node) ? _products_behind(reads.front()) : 0;
                        } else if constexpr (std::same_as<NodeType, nodes::binary>) {
                            const auto left = _products_behind(reads[0]);
                            const auto right = _products_behind(reads[1]);
                            return node == nodes::binary::add && left > 0 && right > 0 ? left + right : 0;
                        } else {
                            return 0;
                        }
                    },
                    _node_of(index));
            }

            auto _join(std::size_t last) -> void {
                auto sum = backend::sum_of_products{};
                auto reads = std::vector<std::size_t>{};
                auto open = std::vector{backend::product{.step = last, .is_turned = false}};
                while (!open.empty()) {
                    const auto [index, is_turned] = open.back();
                    open.pop_back();

                    auto& step = m_plan.steps[index];
                    step.is_replaced = index != last;
                    if (std::holds_alternative<nodes::matmul>(_node_of(index))) {
                        sum.push_back({.step = index, .is_turned = is_turned});
                        reads.append_range(step.reads);
                        continue;
                    }

                    const auto turns = std::holds_alternative<nodes::transpose>(_node_of(index));
                    for (const auto read : step.reads | std::views::reverse) {
                        open.push_back({.step = read, .is_turned = is_turned != turns});
                    }
                }

                auto& joined = m_plan.steps[last];
                joined.choice = m_plan.steps[sum.front().step].choice;
                joined.reads = std::move(reads);
                joined.sum = std::move(sum);
            }

          public:
            sum_joiner(backend::plan& plan, const backend::sum_rule& takes) : m_plan(plan), m_takes(takes) {}

            auto join() -> void {
                m_products.reserve(m_plan.order.size());
                for (auto index = 0uz; index < m_plan.order.size(); index++) {
                    m_products.push_back(_products_in(index));
                }

                for (const auto index : std::views::iota(0uz, m_plan.order.size()) | std::views::reverse) {
                    const auto adds = std::holds_alternative<nodes::binary>(_node_of(index));
                    if (adds && m_products[index] > 1 && !m_plan.steps[index].is_replaced) {
                        _join(index);
                    }
                }
            }
        };
    } // namespace

    auto join_sums(backend::plan& plan, const backend::sum_rule& takes) -> void {
        backend::sum_joiner{plan, takes}.join();
    }
} // namespace rei::ml::backend
