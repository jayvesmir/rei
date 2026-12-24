#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/chain.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace kernel = kernels::chain;
        using ml::detail::operation;

        constexpr auto rank_id = 0U;
        constexpr auto inputs_id = 1U;
        constexpr auto steps_id = 2U;
        constexpr auto in_place_id = 3U;
        constexpr auto fold_id = 4U;
        constexpr auto folded_axis_id = 5U;
        constexpr auto first_step_id = 7U;

        constexpr auto most_axes = std::tuple_size_v<decltype(kernel::constants::extents)>;
        constexpr auto most_inputs = std::tuple_size_v<decltype(kernel::constants::sources)>;
        constexpr auto most_steps = 16uz;

        enum class step_kind : std::uint32_t { unary, binary, comparison, select };
        enum class fold_kind : std::uint32_t { none, sum, max };

        auto word_of(const ml::detail::node& node) -> std::optional<std::uint32_t> {
            const auto packed = [](step_kind kind, auto operation) -> std::uint32_t {
                return std::to_underlying(kind) | (std::uint32_t{std::to_underlying(operation)} << 4U);
            };

            if (const auto* const unary = std::get_if<nodes::unary>(&node);
                unary != nullptr && unary->function != nodes::function::leaky_relu) {
                return packed(step_kind::unary, unary->function);
            }
            if (const auto* const binary = std::get_if<nodes::binary>(&node)) {
                return packed(step_kind::binary, *binary);
            }
            if (const auto* const comparison = std::get_if<nodes::comparison>(&node)) {
                return packed(step_kind::comparison, *comparison);
            }
            if (std::holds_alternative<nodes::select>(node)) {
                return std::to_underlying(step_kind::select);
            }

            return std::nullopt;
        }

        class joiner {
          private:
            struct input {
                std::size_t step;
                std::size_t readers;
            };

            detail::plan& m_plan;
            std::vector<std::size_t> m_steps{};
            std::vector<joiner::input> m_inputs{};
            std::vector<joiner::input> m_instead{};

            [[nodiscard]] auto _is_private(const joiner::input& input) const -> bool {
                const auto& step = m_plan.steps[input.step];
                return step.readers == input.readers && !step.kept;
            }

            [[nodiscard]] auto _condition_of(std::size_t index) const -> std::optional<std::size_t> {
                const auto& node = operation::of(m_plan.order[index]).node();
                return std::holds_alternative<nodes::select>(node)
                           ? std::optional{m_plan.steps[index].reads.front()}
                           : std::nullopt;
            }

            [[nodiscard]] auto _compares_floats(std::size_t index) const -> bool {
                const auto& array = m_plan.order[index];
                return !array.evaluated() &&
                       std::holds_alternative<nodes::comparison>(operation::of(array).node()) &&
                       m_plan.order[m_plan.steps[index].reads.front()].dtype() == ml::dtype::float32;
            }

            [[nodiscard]] auto _is_fold(std::size_t index) const -> bool {
                const auto& array = m_plan.order[index];
                return !array.evaluated() &&
                       std::holds_alternative<nodes::reduce>(operation::of(array).node());
            }

            [[nodiscard]] auto _is_joinable(std::size_t index) const -> bool {
                const auto& array = m_plan.order[index];
                const auto& step = m_plan.steps[index];
                if (array.dtype() != ml::dtype::float32 || array.evaluated() || step.is_replaced ||
                    step.folded || !word_of(operation::of(array).node())) {
                    return false;
                }

                const auto condition = _condition_of(index);
                return !condition ||
                       (_is_private({.step = *condition, .readers = 1}) && _compares_floats(*condition));
            }

            [[nodiscard]] auto _number_of(std::size_t read) const -> std::uint32_t {
                const auto input = std::ranges::find(m_inputs, read, &joiner::input::step);
                const auto number = input != m_inputs.end()
                                        ? input - m_inputs.begin()
                                        : std::ranges::lower_bound(m_steps, read) - m_steps.begin() +
                                              static_cast<std::ptrdiff_t>(most_inputs);

                return static_cast<std::uint32_t>(number);
            }

            auto _read_instead(std::size_t index) -> void {
                const auto place =
                    std::ranges::lower_bound(m_instead, index, std::ranges::greater{}, &joiner::input::step);
                if (place != m_instead.end() && place->step == index) {
                    place->readers++;
                } else {
                    m_instead.insert(place, {.step = index, .readers = 1});
                }
            }

            auto _take_up(std::size_t place) -> bool {
                const auto index = m_inputs[place].step;
                const auto condition = _condition_of(index);
                if (m_steps.size() + (condition ? 2 : 1) > most_steps) {
                    return false;
                }

                m_instead = m_inputs;
                m_instead.erase(m_instead.begin() + static_cast<std::ptrdiff_t>(place));
                for (const auto read : m_plan.steps[index].reads) {
                    if (read != condition) {
                        _read_instead(read);
                    }
                }
                if (condition) {
                    std::ranges::for_each(m_plan.steps[*condition].reads,
                                          [&](std::size_t read) -> void { _read_instead(read); });
                }
                if (m_instead.size() > most_inputs) {
                    return false;
                }

                std::swap(m_inputs, m_instead);
                m_steps.push_back(index);
                if (condition) {
                    m_steps.push_back(*condition);
                }

                return true;
            }

            auto _link(std::size_t last) -> void {
                std::ranges::sort(m_steps);
                auto chain = detail::chain{};
                chain.reserve(m_steps.size());
                for (const auto index : m_steps) {
                    auto& step = m_plan.steps[index];
                    auto word = *word_of(operation::of(m_plan.order[index]).node());
                    auto shift = 8U;
                    for (const auto read : step.reads) {
                        word |= _number_of(read) << shift;
                        shift += 8;
                    }
                    chain.push_back({.step = index, .word = word});
                    step.is_replaced = index != last;
                }

                for (const auto& [index, readers] : m_inputs) {
                    m_plan.steps[index].readers -= readers - 1;
                }
                auto& joined = m_plan.steps[last];
                joined.reads =
                    m_inputs | std::views::transform(&joiner::input::step) | std::ranges::to<std::vector>();
                joined.chain = std::move(chain);
            }

          public:
            explicit joiner(detail::plan& plan) : m_plan(plan) {}

            auto join(std::size_t last) -> void {
                const auto folds = _is_fold(last);
                if (!folds && !_is_joinable(last)) {
                    return;
                }

                const auto end = folds ? m_plan.steps[last].reads.front() : last;
                const auto wide =
                    std::ranges::count_if(m_plan.order[end].shape().extents(),
                                          [](std::uint64_t extent) -> bool { return extent != 1; });
                if (std::cmp_greater(wide, most_axes)) {
                    return;
                }

                m_steps.clear();
                m_inputs.assign(1, {.step = end, .readers = 1});
                if (!folds) {
                    _take_up(0);
                }
                for (auto i = 0uz; i < m_inputs.size();) {
                    const auto& input = m_inputs[i];
                    if (!_is_private(input) || !_is_joinable(input.step) || !_take_up(i)) {
                        i++;
                    }
                }
                if (m_steps.size() + (folds ? 1 : 0) > 1) {
                    _link(last);
                }
            }
        };

        auto run(detail::recorder& recorder, const detail::chain& chain,
                 std::span<const detail::tensor> inputs, const detail::layout& layout,
                 const std::optional<detail::folding>& folding, const detail::tensor& result)
            -> detail::recorded {
            auto in_place = 0U;
            for (const auto& input : inputs | std::views::reverse) {
                in_place = (in_place << 1U) | (detail::is_in_place(input, result) ? 1U : 0U);
            }
            auto constants = std::vector<gpu::vk::specialization>{
                {rank_id, static_cast<std::uint32_t>(layout.extents.size())},
                {inputs_id, static_cast<std::uint32_t>(inputs.size())},
                {steps_id, static_cast<std::uint32_t>(chain.size())},
                {in_place_id, in_place},
            };
            if (folding) {
                const auto kind = folding->kind == nodes::reduction::sum ? fold_kind::sum : fold_kind::max;
                constants.emplace_back(fold_id, std::to_underlying(kind));
                constants.emplace_back(folded_axis_id, static_cast<std::uint32_t>(folding->axis));
            }
            for (const auto& [constant, link] : std::views::zip(std::views::iota(first_step_id), chain)) {
                constants.emplace_back(constant, link.word);
            }
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "chain", kernel::variant::float32, constants);
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto bound = inputs |
                               std::views::transform([&](const detail::tensor& input) -> detail::binding {
                                   return recorder.bind(input);
                               }) |
                               std::ranges::to<std::vector>();
            const auto range_of = [&](std::size_t input) -> const gpu::vk::buffer_range& {
                return bound[std::min(input, bound.size() - 1)].range;
            };
            auto extents = layout.extents;
            if (folding) {
                extents[folding->axis] = folding->pieces;
            }
            const auto count = detail::elements(extents);
            const auto grid = detail::grid_of(count, kernel::local_size.width);
            auto pushed = kernel::constants{};
            pushed.count = static_cast<std::uint32_t>(count);
            pushed.row = grid.row;
            if (folding) {
                pushed.folded = static_cast<std::uint32_t>(layout.extents[folding->axis]);
                pushed.pieces = static_cast<std::uint32_t>(folding->pieces);
            }
            std::ranges::copy_n(detail::words(extents).begin(), most_axes, pushed.extents.begin());
            for (const auto& [source, binding, strides] :
                 std::views::zip(pushed.sources, bound, layout.strides)) {
                source.offset = binding.offset;
                std::ranges::copy_n(detail::words(strides).begin(), most_axes, source.strides.begin());
            }

            auto& pass = recorder.pass(inputs, result);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .input_0 = range_of(0),
                .input_1 = range_of(1),
                .input_2 = range_of(2),
                .input_3 = range_of(3),
                .input_4 = range_of(4),
                .input_5 = range_of(5),
                .input_6 = range_of(6),
                .input_7 = range_of(7),
                .result = recorder.bind(result).range,
            });
            pass.push_constants(pushed);
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }
    } // namespace

    auto join_chains(detail::plan& plan) -> void {
        auto joiner = detail::joiner{plan};
        for (const auto index : std::views::iota(0uz, plan.order.size()) | std::views::reverse) {
            joiner.join(index);
        }
    }

    auto record(detail::recorder& recorder, const detail::chain& chain,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        return run(recorder, chain, inputs, detail::merged(inputs), std::nullopt, result);
    }

    auto fold(detail::recorder& recorder, const detail::chain& chain, std::span<const detail::tensor> inputs,
              const detail::layout& layout, const detail::folding& folding, const detail::tensor& target)
        -> detail::recorded {
        return run(recorder, chain, inputs, layout, folding, target);
    }
} // namespace rei::ml::vk::detail
