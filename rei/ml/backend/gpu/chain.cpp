#include "rei/ml/backend/gpu/chain.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/kernels/chain.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    namespace {
        namespace kernel = kernels::chain;

        constexpr auto most_axes = std::tuple_size_v<decltype(kernel::constants::extents)>;
        constexpr auto most_inputs = std::tuple_size_v<decltype(kernel::constants::sources)>;
        constexpr auto most_steps =
            (sizeof(kernel::specializations) - offsetof(kernel::specializations, step_0)) /
            sizeof(kernel::specializations::step_0);

        enum class fold_kind : std::uint32_t { none, sum, max };

        auto is_rare(const backend::link& link) -> bool {
            constexpr auto rare = std::array{
                backend::word_of(backend::step_kind::unary, nodes::function::sin),
                backend::word_of(backend::step_kind::unary, nodes::function::cos),
                backend::word_of(backend::step_kind::unary, nodes::function::floor),
                backend::word_of(backend::step_kind::unary, nodes::function::round),
                backend::word_of(backend::step_kind::unary, nodes::function::erf),
                backend::word_of(backend::step_kind::binary, nodes::binary::power),
            };
            return std::ranges::contains(rare, link.word & 0xFFU);
        }

        auto run(backend::recorder& recorder, std::span<const backend::link> chain,
                 std::span<const backend::tensor> inputs, const backend::layout& layout,
                 const std::optional<backend::folding>& folding, const backend::tensor& result)
            -> backend::recorded {
            auto in_place = 0U;
            for (const auto& input : inputs | std::views::reverse) {
                in_place = (in_place << 1U) | (backend::is_in_place(input, result) ? 1U : 0U);
            }
            auto constants = kernel::specializations{
                .rank = layout.rank(),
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

            const auto variant = std::ranges::any_of(chain, &is_rare) ? kernel::variant::float32_rare
                                                                      : kernel::variant::float32;
            const auto bound = inputs |
                               std::views::transform([&](const backend::tensor& input) -> backend::binding {
                                   return recorder.bind(input);
                               }) |
                               std::ranges::to<std::vector>();
            const auto range_of = [&](std::size_t input) -> const backend::bound_memory& {
                return bound[std::min(input, bound.size() - 1)].range;
            };
            auto extents = layout.extents;
            if (folding) {
                extents[folding->axis] = folding->pieces;
            }
            const auto loop = backend::loop_over(backend::elements(extents), kernel::local_size.width);
            auto pushed = kernel::constants{};
            pushed.count = loop.count;
            pushed.row = loop.row;
            if (folding) {
                pushed.folded = static_cast<std::uint32_t>(layout.extents[folding->axis]);
                pushed.pieces = static_cast<std::uint32_t>(folding->pieces);
            }
            std::ranges::copy_n(backend::words(extents).begin(), most_axes, pushed.extents.begin());
            for (const auto& [source, binding, strides] :
                 std::views::zip(pushed.sources, bound, layout.strides)) {
                source.offset = binding.offset;
                std::ranges::copy_n(backend::words(strides).begin(), most_axes, source.strides.begin());
            }

            return recorder.run(
                {
                    .kernel = "chain",
                    .variant = std::to_underlying(variant),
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
                pushed, loop.groups, inputs, result);
        }
    } // namespace

    auto limits_of_chains() noexcept -> backend::chain_limits {
        return {.axes = most_axes, .inputs = most_inputs, .steps = most_steps};
    }

    auto record(backend::recorder& recorder, std::span<const backend::link> chain,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        return run(recorder, chain, inputs, backend::merged(inputs), std::nullopt, result);
    }

    auto fold(backend::recorder& recorder, std::span<const backend::link> chain,
              std::span<const backend::tensor> inputs, const backend::layout& layout,
              const backend::folding& folding, const backend::tensor& target) -> backend::recorded {
        return run(recorder, chain, inputs, layout, folding, target);
    }
} // namespace rei::ml::backend
