#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/take.hpp"
#include "rei/ml/backend/gpu/kernels/take_slope.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/scatter.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/refusals.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    namespace {
        auto along_rows(backend::tensor indices, const backend::extents& extents) -> backend::tensor {
            indices.extents = extents;
            indices.storage.strides.resize(extents.size());

            return indices;
        }

        auto look_up(backend::recorder& recorder, kernels::take::variant variant,
                     std::span<const backend::tensor> inputs, std::size_t axis, const backend::tensor& beside,
                     const backend::tensor& result) -> backend::recorded {
            namespace kernel = kernels::take;

            const auto& table = inputs[0];
            const auto layout = backend::merged(std::array{along_rows(inputs[1], result.extents), beside});
            const auto constants = kernel::specializations{.rank = layout.rank()};

            const auto from_table = recorder.bind(table);
            const auto from_indices = recorder.bind(inputs[1]);
            const auto loop = backend::loop_over(backend::elements(result.extents), kernel::local_size.width);

            return recorder.run(
                {
                    .kernel = "take",
                    .variant = std::to_underlying(variant),
                    .constants = constants.values(),
                },
                kernel::arrays{
                    .table = from_table.range,
                    .indices = from_indices.range,
                    .result = recorder.bind(result).range,
                },
                kernel::constants{
                    .count = loop.count,
                    .row = loop.row,
                    .rows = static_cast<std::uint32_t>(table.extents[axis]),
                    .stride = static_cast<std::uint32_t>(table.storage.strides[axis]),
                    .extents = backend::words(layout.extents),
                    .indices = {.offset = from_indices.offset, .strides = backend::words(layout.strides[0])},
                    .table = {.offset = from_table.offset, .strides = backend::words(layout.strides[1])},
                },
                loop.groups, inputs, result);
        }

        auto add_rows(backend::recorder& recorder, kernels::take_slope::variant variant,
                      const backend::sums& sums, const backend::tensor& indices) -> backend::recorded {
            namespace kernel = kernels::take_slope;

            const auto& slopes = sums.shares;
            const auto& totals = sums.totals;
            const auto layout = backend::merged(std::array{slopes, along_rows(indices, slopes.extents)});
            const auto constants = kernel::specializations{.rank = layout.rank()};

            const auto from_slopes = recorder.bind(slopes);
            const auto from_indices = recorder.bind(indices);
            const auto loop = backend::loop_over(backend::elements(slopes.extents), kernel::local_size.width);
            const auto rows = totals.extents[0];

            return recorder.run(
                {
                    .kernel = "take_slope",
                    .variant = std::to_underlying(variant),
                    .constants = constants.values(),
                },
                kernel::arrays{
                    .slopes = from_slopes.range,
                    .indices = from_indices.range,
                    .result = recorder.bind(totals).range,
                },
                kernel::constants{
                    .count = loop.count,
                    .row = loop.row,
                    .rows = static_cast<std::uint32_t>(rows),
                    .width = static_cast<std::uint32_t>(backend::elements(totals.extents) / rows),
                    .unit = sums.unit,
                    .extents = backend::words(layout.extents),
                    .slopes = {.offset = from_slopes.offset, .strides = backend::words(layout.strides[0])},
                    .indices = {.offset = from_indices.offset, .strides = backend::words(layout.strides[1])},
                },
                loop.groups, std::array{slopes, indices}, totals);
        }
    } // namespace

    auto choose(const backend::facts& facts, const nodes::take& node, const ml::array& array)
        -> backend::chosen {
        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto is_lookup = node.target == nodes::role::result;
        const auto& table = is_lookup ? inputs[0] : array;
        if (auto fits = backend::check_rows(table); !fits) {
            return std::unexpected(std::move(fits).error());
        }
        if (is_lookup) {
            return backend::word_variant_of<kernels::take::variant>(facts, array.dtype())
                .transform([](kernels::take::variant width) -> backend::choice {
                    return {.variant = std::to_underlying(width)};
                });
        }
        if (auto fits = backend::check_count(inputs[0]); !fits) {
            return std::unexpected(std::move(fits).error());
        }

        return backend::choose_summing(facts, "the slope for a table", array.dtype(),
                                       *table.shape().elements(), *inputs[0].shape().elements())
            .transform([&](backend::summing summing) -> backend::choice {
                using kernels::take_slope::variant;

                return {
                    .path = backend::path_of(summing, array.dtype()),
                    .variant = std::to_underlying(summing == backend::summing::whole ? variant::whole
                                                                                     : variant::float32),
                };
            });
    }

    auto record(backend::recorder& recorder, const nodes::take& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        if (node.target == nodes::role::result) {
            auto beside = inputs[0];
            beside.extents = result.extents;
            beside.storage.strides.assign(inputs[1].extents.size(), 0);
            beside.storage.strides.append_range(std::span{inputs[0].storage.strides}.subspan(1));

            return look_up(recorder, static_cast<kernels::take::variant>(choice.variant), inputs, 0, beside,
                           result);
        }

        const auto variant = static_cast<kernels::take_slope::variant>(choice.variant);
        const auto summing = variant == kernels::take_slope::variant::whole ? backend::summing::whole
                                                                            : backend::summing::floating;
        const auto& indices = inputs[1];
        const auto sums =
            backend::begin_sums(recorder, summing, inputs[0], backend::elements(indices.extents), result);
        if (!sums) {
            return std::unexpected(sums.error());
        }

        return add_rows(recorder, variant, *sums, indices).and_then([&] -> backend::recorded {
            return backend::end_sums(recorder, summing, *sums, result);
        });
    }

    auto choose(const backend::facts& facts, [[maybe_unused]] const nodes::arrange& node,
                const ml::array& array) -> backend::chosen {
        return backend::word_variant_of<kernels::take::variant>(facts, array.dtype())
            .transform([](kernels::take::variant width) -> backend::choice {
                return {.variant = std::to_underlying(width)};
            });
    }

    auto record(backend::recorder& recorder, const nodes::arrange& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        auto beside = inputs[0];
        beside.storage.strides[node.axis] = 0;

        return look_up(recorder, static_cast<kernels::take::variant>(choice.variant), inputs, node.axis,
                       beside, result);
    }
} // namespace rei::ml::backend
