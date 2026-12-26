#include "rei/ml/backend/neural/groups.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/neural/text.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend::neural {
    namespace {
        using ml::detail::operation;

        // macOS 27.3 compiles some chains of 4 and more layers wrong, with arrays of 1 to 3 MiB.
        constexpr auto most_layers = 3U;
        // macOS 27.3 compiles transposed convolutions with a bias and a stride of 3 wrong.
        constexpr auto largest_stride = 2U;
        // macOS 27.3 compiles some convolutions with a dilation wrong.
        constexpr auto largest_dilation = 1U;
        // macOS 27.3 compiles some products wrong whose extents are no multiples of 32.
        constexpr auto multiple_of_extents = std::uint64_t{32};
        constexpr auto fewest_multiplications = std::uint64_t{1} << 26U;
        constexpr auto most_axes = 4uz;

        auto is_transposed_convolution(const ml::array& array) -> bool {
            const auto* const node = std::get_if<nodes::convolve>(&operation::of(array).node());

            return node != nullptr && node->target == nodes::role::first;
        }

        auto is_product(const ml::array& array) -> bool {
            return std::holds_alternative<nodes::matmul>(operation::of(array).node());
        }

        auto is_even_product(const ml::array& product) -> bool {
            return std::ranges::all_of(operation::of(product).inputs(), [](const ml::array& side) -> bool {
                return std::ranges::all_of(side.shape().extents().last(2), [](std::uint64_t extent) -> bool {
                    return extent % multiple_of_extents == 0;
                });
            });
        }

        auto multiplications_of(const ml::array& layer) -> std::uint64_t {
            const auto inputs = operation::of(layer).inputs();
            if (is_product(layer)) {
                return *layer.shape().elements() * inputs[0].shape().extents().back();
            }

            const auto places = (is_transposed_convolution(layer) ? inputs[0] : layer).shape().extents();
            return *inputs[1].shape().elements() * places[0] * places[2] * places[3];
        }

        class finder {
          private:
            // macOS 27.3 compiles programs wrong that hold these steps in other orders.
            enum class place : std::uint8_t { layer, constants, sum, rectifier, pool };

            struct part {
                finder::place place;
                std::optional<finder::place> after;
                std::vector<std::size_t> operands;
            };

            struct input {
                std::size_t step;
                std::size_t readers;
            };

            struct cut {
                std::size_t steps;
                std::vector<finder::input> inputs;
            };

            const backend::plan& m_plan;
            std::vector<std::optional<finder::part>> m_parts{};
            std::vector<bool> m_is_taken;
            std::vector<std::size_t> m_steps{};
            std::vector<finder::input> m_inputs{};

            [[nodiscard]] auto _follows(std::size_t operand, finder::place after) const -> bool {
                return m_parts[operand] && m_parts[operand]->place <= after;
            }

            [[nodiscard]] auto _part_after(finder::place after, finder::place place,
                                           std::vector<std::size_t> operands) const
                -> std::optional<finder::part> {
                const auto follows = std::ranges::any_of(
                    operands, [&](std::size_t operand) -> bool { return _follows(operand, after); });

                return follows ? std::optional{finder::part{
                                     .place = place,
                                     .after = after,
                                     .operands = std::move(operands),
                                 }}
                               : std::nullopt;
            }

            [[nodiscard]] auto _part_of(const nodes::binary& node, std::size_t index) const
                -> std::optional<finder::part> {
                const auto& reads = m_plan.steps[index].reads;
                const auto is_sum = node == nodes::binary::add;
                const auto is_taken =
                    is_sum || node == nodes::binary::subtract || node == nodes::binary::multiply;
                const auto may_follow = std::ranges::any_of(
                    reads, [&](std::size_t read) -> bool { return m_parts[read].has_value(); });
                if (!is_taken || !may_follow) {
                    return std::nullopt;
                }

                auto computed = reads | std::views::filter([&](std::size_t read) -> bool {
                                    return !neural::is_constant(m_plan.order[read]);
                                }) |
                                std::ranges::to<std::vector>();
                if (computed.size() == 1) {
                    return _part_after(place::constants, place::constants, std::move(computed));
                }

                return is_sum ? _part_after(place::constants, place::sum, std::move(computed)) : std::nullopt;
            }

            [[nodiscard]] auto _part_of(std::size_t index) const -> std::optional<finder::part> {
                const auto& array = m_plan.order[index];
                const auto& reads = m_plan.steps[index].reads;
                const auto is_half = array.dtype() == ml::dtype::float16;
                if (array.evaluated() || reads.empty() || array.shape().extents().size() > most_axes ||
                    (!is_half && array.dtype() != ml::dtype::float32)) {
                    return std::nullopt;
                }

                return std::visit(
                    [&]<typename NodeType>(const NodeType& node) -> std::optional<finder::part> {
                        if constexpr (std::same_as<NodeType, nodes::convolve>) {
                            const auto weights = operation::of(array).inputs() | std::views::drop(1);
                            const auto& options = node.options;
                            // The neural engine rounds terms to multiples of 2^-16, too coarse for slopes.
                            const auto is_taken = is_half && !node.is_slope && !options.multiply_in &&
                                                  std::ranges::max(options.stride) <= largest_stride &&
                                                  std::ranges::max(options.dilation) <= largest_dilation &&
                                                  std::ranges::all_of(weights, &neural::is_weight);

                            return is_taken ? std::optional{finder::part{
                                                  .place = place::layer,
                                                  .after = std::nullopt,
                                                  .operands = {reads[0]},
                                              }}
                                            : std::nullopt;
                        } else if constexpr (std::same_as<NodeType, nodes::matmul>) {
                            const auto is_taken = is_half && !node.is_slope && is_even_product(array) &&
                                                  neural::weight_of(array).has_value();

                            return is_taken ? std::optional{finder::part{
                                                  .place = place::layer,
                                                  .after = std::nullopt,
                                                  .operands = reads,
                                              }}
                                            : std::nullopt;
                        } else if constexpr (std::same_as<NodeType, nodes::binary>) {
                            return _part_of(node, index);
                        } else if constexpr (std::same_as<NodeType, nodes::unary>) {
                            const auto is_rectifier = node.function == nodes::function::relu ||
                                                      node.function == nodes::function::leaky_relu;

                            return is_rectifier ? _part_after(place::sum, place::rectifier, {reads[0]})
                                                : std::nullopt;
                        } else if constexpr (std::same_as<NodeType, nodes::max_pool>) {
                            const auto is_taken = is_half && node.target == nodes::role::result &&
                                                  std::ranges::max(node.stride) <= largest_stride;

                            return is_taken ? _part_after(place::rectifier, place::pool, {reads[0]})
                                            : std::nullopt;
                        } else if constexpr (std::same_as<NodeType, nodes::convert>) {
                            return m_parts[reads[0]].transform(
                                [&](const finder::part& converted) -> finder::part {
                                    return {
                                        .place = converted.place,
                                        .after = converted.place,
                                        .operands = {reads[0]},
                                    };
                                });
                        } else {
                            return std::nullopt;
                        }
                    },
                    operation::of(array).node());
            }

            [[nodiscard]] auto _is_open(const finder::input& input) const -> bool {
                const auto& [index, readers] = input;
                const auto& array = m_plan.order[index];
                const auto& step = m_plan.steps[index];

                return m_parts[index] && !m_is_taken[index] && !step.held && step.readers == readers &&
                       !is_transposed_convolution(array) && !is_product(array);
            }

            [[nodiscard]] auto _is_whole() const -> bool {
                const auto follows_its_own = [&](std::size_t index) -> bool {
                    const auto& [place, after, operands] = *m_parts[index];
                    return !after || std::ranges::any_of(operands, [&](std::size_t operand) -> bool {
                        return std::ranges::contains(m_steps, operand) && _follows(operand, *after);
                    });
                };

                return std::ranges::all_of(m_steps, follows_its_own) &&
                       std::ranges::all_of(m_inputs, [&](const finder::input& input) -> bool {
                           return m_plan.order[input.step].dtype() == ml::dtype::float16;
                       });
            }

            auto _read(std::size_t index) -> void {
                const auto place =
                    std::ranges::lower_bound(m_inputs, index, std::ranges::greater{}, &finder::input::step);
                if (place != m_inputs.end() && place->step == index) {
                    place->readers++;
                } else {
                    m_inputs.insert(place, {.step = index, .readers = 1});
                }
            }

            auto _grow_from(std::size_t last) -> std::optional<finder::cut> {
                m_steps.clear();
                m_inputs.assign(1, {.step = last, .readers = 1});

                auto best = std::optional<finder::cut>{};
                auto layers = 0U;
                for (auto i = 0uz; i < m_inputs.size();) {
                    const auto index = m_inputs[i].step;
                    if (index != last && !_is_open(m_inputs[i])) {
                        i++;
                        continue;
                    }

                    const auto& part = *m_parts[index];
                    const auto is_layer = !part.after;
                    layers += is_layer ? 1 : 0;
                    if (layers > most_layers) {
                        break;
                    }

                    m_steps.push_back(index);
                    m_inputs.erase(m_inputs.begin() + static_cast<std::ptrdiff_t>(i));
                    std::ranges::for_each(part.operands,
                                          [&](std::size_t operand) -> void { _read(operand); });
                    const auto is_better = !best || m_inputs.size() == 1 || best->inputs.size() > 1;
                    if (is_layer && is_better && _is_whole()) {
                        best = finder::cut{.steps = m_steps.size(), .inputs = m_inputs};
                    }
                    // macOS 27.3's compiler crashes on some products that share a program with other
                    // steps, and then it serves no process for up to 20 minutes.
                    if (is_product(m_plan.order[index])) {
                        break;
                    }
                }

                return best;
            }

          public:
            explicit finder(const backend::plan& plan) : m_plan(plan), m_is_taken(plan.order.size()) {
                m_parts.reserve(plan.order.size());
                for (auto index = 0uz; index < plan.order.size(); index++) {
                    m_parts.push_back(_part_of(index));
                }
            }

            auto find(std::size_t last) -> std::optional<backend::group> {
                if (!m_parts[last] || m_is_taken[last] || m_plan.order[last].dtype() != ml::dtype::float16) {
                    return std::nullopt;
                }

                const auto found = _grow_from(last);
                if (!found) {
                    return std::nullopt;
                }
                m_steps.resize(found->steps);
                const auto work = std::ranges::fold_left(
                    m_steps | std::views::filter([&](std::size_t index) -> bool {
                        return !m_parts[index]->after;
                    }) | std::views::transform([&](std::size_t index) -> std::uint64_t {
                        return multiplications_of(m_plan.order[index]);
                    }),
                    std::uint64_t{}, std::plus{});
                if (work < fewest_multiplications) {
                    return std::nullopt;
                }

                std::ranges::sort(m_steps);
                for (const auto index : m_steps) {
                    m_is_taken[index] = true;
                }
                auto group = backend::group{
                    .steps = m_steps,
                    .inputs = found->inputs | std::views::transform(&finder::input::step) |
                              std::ranges::to<std::vector>(),
                };
                neural::write(m_plan, group);

                return group;
            }
        };
    } // namespace

    auto find_groups(backend::plan& plan) -> void {
        auto finder = neural::finder{plan};
        for (const auto index : std::views::iota(0uz, plan.order.size()) | std::views::reverse) {
            if (auto group = finder.find(index)) {
                plan.groups.push_back(std::move(*group));
            }
        }
    }

    auto join(backend::plan& plan, std::size_t group) -> void {
        const auto& joined = plan.groups[group];
        const auto last = joined.steps.back();

        auto unread = std::vector<std::size_t>{};
        for (const auto index : joined.steps) {
            plan.steps[index].is_replaced = index != last;
            unread.append_range(std::exchange(plan.steps[index].reads, {}));
        }
        for (const auto input : joined.inputs) {
            plan.steps[input].readers++;
        }
        while (!unread.empty()) {
            const auto index = unread.back();
            unread.pop_back();

            auto& step = plan.steps[index];
            step.readers--;
            if (step.readers == 0 && !step.held && !step.is_replaced && !plan.order[index].evaluated()) {
                step.is_replaced = true;
                unread.append_range(step.reads);
            }
        }

        auto& step = plan.steps[last];
        step.reads = joined.inputs;
        step.group = group;
        step.choice = {.kernel = "neural_engine", .path = ml::path::hardware};
    }
} // namespace rei::ml::backend::neural
