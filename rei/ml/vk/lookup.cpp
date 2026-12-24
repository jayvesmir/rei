#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scatter.hpp"
#include "rei/ml/vk/kernels/take.hpp"
#include "rei/ml/vk/kernels/take_slope.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constexpr auto most_rows = std::uint64_t{1} << 31U;
        constexpr auto most_shares = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};

        auto along_rows(detail::tensor indices, const std::vector<std::uint64_t>& extents) -> detail::tensor {
            indices.extents = extents;
            indices.storage.strides.resize(extents.size());

            return indices;
        }

        auto look_up(detail::recorder& recorder, kernels::take::variant variant,
                     std::span<const detail::tensor> inputs, const detail::tensor& result)
            -> detail::recorded {
            namespace kernel = kernels::take;

            const auto& table = inputs[0];
            const auto& indices = inputs[1];
            auto row = table;
            row.extents = result.extents;
            row.storage.strides.assign(indices.extents.size(), 0);
            row.storage.strides.append_range(std::span{table.storage.strides}.subspan(1));

            const auto layout = detail::merged(std::array{along_rows(indices, result.extents), row});
            const auto constants =
                kernel::specializations{.rank = static_cast<std::uint32_t>(layout.extents.size())};
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "take", variant, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto from_table = recorder.bind(table);
            const auto from_indices = recorder.bind(indices);
            const auto count = detail::elements(result.extents);
            const auto grid = detail::grid_of(count, kernel::local_size.width);

            auto& pass = recorder.pass(inputs, result);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .table = from_table.range,
                .indices = from_indices.range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .rows = static_cast<std::uint32_t>(table.extents[0]),
                .stride = static_cast<std::uint32_t>(table.storage.strides[0]),
                .extents = detail::words(layout.extents),
                .indices = {.offset = from_indices.offset, .strides = detail::words(layout.strides[0])},
                .table = {.offset = from_table.offset, .strides = detail::words(layout.strides[1])},
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }

        auto add_rows(detail::recorder& recorder, kernels::take_slope::variant variant,
                      const detail::sums& sums, const detail::tensor& indices) -> detail::recorded {
            namespace kernel = kernels::take_slope;

            const auto& slopes = sums.shares;
            const auto& totals = sums.totals;
            const auto layout = detail::merged(std::array{slopes, along_rows(indices, slopes.extents)});
            const auto constants =
                kernel::specializations{.rank = static_cast<std::uint32_t>(layout.extents.size())};
            const auto pipeline = detail::pipeline_of<kernel::set_0, kernel::constants>(
                recorder, "take_slope", variant, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto from_slopes = recorder.bind(slopes);
            const auto from_indices = recorder.bind(indices);
            const auto count = detail::elements(slopes.extents);
            const auto grid = detail::grid_of(count, kernel::local_size.width);
            const auto rows = totals.extents[0];

            auto& pass = recorder.pass(std::array{slopes, indices}, totals);
            pass.bind(*pipeline);
            pass.push_descriptors(kernel::set_0{
                .slopes = from_slopes.range,
                .indices = from_indices.range,
                .result = recorder.bind(totals).range,
            });
            pass.push_constants(kernel::constants{
                .count = static_cast<std::uint32_t>(count),
                .row = grid.row,
                .rows = static_cast<std::uint32_t>(rows),
                .width = static_cast<std::uint32_t>(detail::elements(totals.extents) / rows),
                .unit = sums.unit,
                .extents = detail::words(layout.extents),
                .slopes = {.offset = from_slopes.offset, .strides = detail::words(layout.strides[0])},
                .indices = {.offset = from_indices.offset, .strides = detail::words(layout.strides[1])},
            });
            pass.dispatch(grid.groups[0], grid.groups[1], grid.groups[2]);

            return {};
        }
    } // namespace

    auto choose(const detail::facts& facts, const nodes::take& node, const ml::array& array)
        -> detail::chosen {
        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto is_lookup = node.target == nodes::role::result;
        const auto table = is_lookup ? inputs[0].shape().extents() : array.shape().extents();
        if (table.front() > most_rows) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a table has at most {} rows, as many as an int32 counts", most_rows),
            });
        }

        if (is_lookup) {
            return detail::word_variant_of<kernels::take::variant>(facts, array.dtype())
                .transform([](kernels::take::variant width) -> detail::choice {
                    return {.variant = std::to_underlying(width)};
                });
        }
        if (detail::elements(inputs[0].shape().extents()) > most_shares) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel counts {} elements at most", most_shares),
            });
        }

        return detail::choose_summing(
                   facts, "the slope for a table", array.dtype(), detail::elements(table),
                   detail::elements(ml::detail::operation::of(array).inputs()[0].shape().extents()))
            .transform([&](detail::summing summing) -> detail::choice {
                using kernels::take_slope::variant;

                return {
                    .path = detail::path_of(summing, array.dtype()),
                    .variant = std::to_underlying(summing == detail::summing::whole ? variant::whole
                                                                                    : variant::float32),
                };
            });
    }

    auto record(detail::recorder& recorder, const nodes::take& node, const detail::choice& choice,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded {
        if (node.target == nodes::role::result) {
            return look_up(recorder, static_cast<kernels::take::variant>(choice.variant), inputs, result);
        }

        const auto variant = static_cast<kernels::take_slope::variant>(choice.variant);
        const auto summing = variant == kernels::take_slope::variant::whole ? detail::summing::whole
                                                                            : detail::summing::floating;
        const auto& indices = inputs[1];
        const auto sums =
            detail::begin_sums(recorder, summing, inputs[0], detail::elements(indices.extents), result);
        if (!sums) {
            return std::unexpected(sums.error());
        }

        return add_rows(recorder, variant, *sums, indices).and_then([&] -> detail::recorded {
            return detail::end_sums(recorder, summing, *sums, result);
        });
    }
} // namespace rei::ml::vk::detail
