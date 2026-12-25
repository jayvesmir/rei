#include "rei/ml/vk/detail/chain.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "rei/ml/detail/graph.hpp"
#include "rei/ml/vk/detail/chains.hpp"
#include "rei/ml/vk/detail/dispatch.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/plan.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/chain.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace kernel = kernels::chain;

        constexpr auto most_axes = std::tuple_size_v<decltype(kernel::constants::extents)>;
        constexpr auto most_inputs = std::tuple_size_v<decltype(kernel::constants::sources)>;
        constexpr auto most_steps =
            (sizeof(kernel::specializations) - offsetof(kernel::specializations, step_0)) /
            sizeof(kernel::specializations::step_0);

        enum class fold_kind : std::uint32_t { none, sum, max };

        auto run(detail::recorder& recorder, const detail::chain& chain,
                 std::span<const detail::tensor> inputs, const detail::layout& layout,
                 const std::optional<detail::folding>& folding, const detail::tensor& result)
            -> detail::recorded {
            auto in_place = 0U;
            for (const auto& input : inputs | std::views::reverse) {
                in_place = (in_place << 1U) | (detail::is_in_place(input, result) ? 1U : 0U);
            }
            auto constants = kernel::specializations{
                .rank = static_cast<std::uint32_t>(layout.extents.size()),
                .inputs = static_cast<std::uint32_t>(inputs.size()),
                .steps = static_cast<std::uint32_t>(chain.size()),
                .in_place = in_place,
            };
            if (folding) {
                const auto kind = folding->kind == nodes::reduction::sum ? fold_kind::sum : fold_kind::max;
                constants.fold = std::to_underlying(kind);
                constants.folded_axis = static_cast<std::uint32_t>(folding->axis);
            }
            auto values = constants.values();
            for (const auto& [value, link] : std::views::zip(std::span{values}.last<most_steps>(), chain)) {
                value.bits = link.word;
            }

            const auto bound = inputs |
                               std::views::transform([&](const detail::tensor& input) -> detail::binding {
                                   return recorder.bind(input);
                               }) |
                               std::ranges::to<std::vector>();
            const auto range_of = [&](std::size_t input) -> const detail::bound_memory& {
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

            return recorder.run(
                {
                    .kernel = "chain",
                    .variant = std::to_underlying(kernel::variant::float32),
                    .constants = values,
                },
                kernel::arrays{
                    .input_0 = range_of(0),
                    .input_1 = range_of(1),
                    .input_2 = range_of(2),
                    .input_3 = range_of(3),
                    .input_4 = range_of(4),
                    .input_5 = range_of(5),
                    .input_6 = range_of(6),
                    .input_7 = range_of(7),
                    .result = recorder.bind(result).range,
                },
                pushed, grid.groups, inputs, result);
        }
    } // namespace

    auto limits_of_chains() noexcept -> detail::chain_limits {
        return {.axes = most_axes, .inputs = most_inputs, .steps = most_steps};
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
