#include "rei/ml/backend/gpu/unfold.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/unfold.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    namespace {
        namespace kernel = kernels::unfold;

        constexpr auto rows_of_a_block = std::uint64_t{16};
        constexpr auto inner_of_a_block = std::uint64_t{16};
        constexpr auto columns_of_a_block = std::uint64_t{32};
        constexpr auto positions_of_a_thread = std::uint64_t{8};

        struct figures {
            std::uint64_t outputs;
            std::uint64_t taps;
            std::uint64_t pictures;
            std::uint64_t positions;
        };

        struct sheets {
            std::uint64_t count;
            std::uint64_t taps;
            std::uint64_t line;
        };

        struct window {
            std::uint64_t rows{1};
            std::uint64_t columns{1};
            ml::convolution_options options{};
        };

        auto figures_of(std::span<const std::uint64_t> weight, std::span<const std::uint64_t> small)
            -> backend::figures {
            return {
                .outputs = weight[0],
                .taps = weight[1] * weight[2] * weight[3],
                .pictures = small[0],
                .positions = small[2] * small[3],
            };
        }

        auto sheets_of(const backend::figures& size, nodes::role target) noexcept -> backend::sheets {
            const auto is_slope = target == nodes::role::second;
            const auto down = is_slope ? columns_of_a_block : inner_of_a_block;
            const auto across = is_slope ? inner_of_a_block : columns_of_a_block;
            const auto stands_alone =
                size.positions % across == 0 && (!is_slope || size.taps <= size.positions);

            return {
                .count = stands_alone ? size.pictures : 1,
                .taps = backend::rounded_up(size.taps, down),
                .line = stands_alone ? size.positions
                                     : backend::rounded_up(size.pictures * size.positions, across),
            };
        }

        auto bytes_of(const backend::sheets& sheets) noexcept -> std::uint64_t {
            return sheets.count * sheets.taps * sheets.line * sizeof(float);
        }

        auto reshaped(backend::tensor tensor, backend::extents extents) -> backend::tensor {
            tensor.storage.strides = backend::dense_strides(extents);
            tensor.extents = std::move(extents);

            return tensor;
        }

        auto unfolded(backend::recorder& recorder, const backend::tensor& large,
                      const backend::window& window, std::span<const std::uint64_t> small,
                      const backend::sheets& sheets) -> std::expected<backend::tensor, rei::error> {
            auto laid = recorder.scratch(large.dtype, {sheets.count, sheets.taps, sheets.line});
            if (!laid) {
                return laid;
            }

            const auto constants = kernel::specializations{
                .rows = static_cast<std::uint32_t>(window.rows),
                .columns = static_cast<std::uint32_t>(window.columns),
            };
            const auto count = backend::elements(laid->extents) / positions_of_a_thread;
            const auto grid = backend::grid_of(count, kernel::local_size.width);
            const auto from = recorder.bind(large);
            const auto& options = window.options;

            return recorder
                .run(
                    {
                        .kernel = "unfold",
                        .variant = std::to_underlying(kernel::variant::bits32),
                        .constants = constants.values(),
                    },
                    kernel::arrays{
                        .source = from.range,
                        .result = recorder.bind(*laid).range,
                    },
                    kernel::constants{
                        .count = static_cast<std::uint32_t>(count),
                        .row = grid.row,
                        .taps = static_cast<std::uint32_t>(sheets.taps),
                        .line = static_cast<std::uint32_t>(sheets.line),
                        .together = static_cast<std::uint32_t>(small[0] / sheets.count),
                        .pictures = static_cast<std::uint32_t>(small[0]),
                        .height = static_cast<std::uint32_t>(small[2]),
                        .width = static_cast<std::uint32_t>(small[3]),
                        .inputs = static_cast<std::uint32_t>(large.extents[1]),
                        .large_height = static_cast<std::uint32_t>(large.extents[2]),
                        .large_width = static_cast<std::uint32_t>(large.extents[3]),
                        .stride_down = options.stride[0],
                        .stride_across = options.stride[1],
                        .padding_down = options.padding[0],
                        .padding_across = options.padding[1],
                        .dilation_down = options.dilation[0],
                        .dilation_across = options.dilation[1],
                        .source = backend::operand_of<kernel::operand>(large, from),
                    },
                    grid.groups, {&large, 1}, *laid)
                .transform([&] -> backend::tensor { return std::move(*laid); });
        }

        auto dense(backend::recorder& recorder, const backend::tensor& source, backend::extents extents)
            -> std::expected<backend::tensor, rei::error> {
            if (source.extents == extents && backend::contiguous(source)) {
                return source;
            }

            return backend::copied(recorder, source, std::move(extents));
        }

        auto multiply(backend::recorder& recorder, const std::array<backend::tensor, 2>& operands,
                      const backend::tensor& result) -> backend::recorded {
            const auto count = result.extents[0];
            const auto size = backend::product_size{
                .layers =
                    {
                        .left = operands[0].storage.strides[0] == 0 ? 1 : count,
                        .right = count,
                        .result = count,
                    },
                .rows = result.extents[1],
                .columns = result.extents[2],
                .inner = operands[0].extents[2],
            };
            const auto& facts = recorder.facts();
            const auto adds_in_parts = size.inner > facts.rules.most_channels_of_a_plain_sum;

            return backend::record(recorder, nodes::matmul{},
                                   backend::choose_for_stacks(facts, size, adds_in_parts), operands, result);
        }

        auto convolve(backend::recorder& recorder, const nodes::convolve& node, const backend::tensor& value,
                      const backend::tensor& weight, const backend::tensor& result) -> backend::recorded {
            const auto size = figures_of(weight.extents, result.extents);
            const auto sheets = sheets_of(size, node.target);
            const auto window = backend::window{
                .rows = weight.extents[2],
                .columns = weight.extents[3],
                .options = node.options,
            };
            const auto taps = unfolded(recorder, value, window, result.extents, sheets);
            if (!taps) {
                return std::unexpected(taps.error());
            }

            auto factors =
                dense(recorder, weight, weight.extents)
                    .and_then([&](const backend::tensor& held) -> std::expected<backend::tensor, rei::error> {
                        return dense(recorder, reshaped(held, {size.outputs, size.taps}),
                                     {size.outputs, sheets.taps});
                    });
            if (!factors) {
                return std::unexpected(factors.error());
            }
            factors->extents.insert(factors->extents.begin(), sheets.count);
            factors->storage.strides.insert(factors->storage.strides.begin(), 0);

            if (sheets.line == size.positions) {
                return multiply(recorder, {*factors, *taps},
                                reshaped(result, {sheets.count, size.outputs, size.positions}));
            }

            const auto sums = recorder.scratch(result.dtype, {1, size.outputs, sheets.line});
            if (!sums) {
                return std::unexpected(sums.error());
            }

            return multiply(recorder, {*factors, *taps}, *sums).and_then([&] -> backend::recorded {
                auto source = *sums;
                source.extents = {size.outputs, size.pictures, size.positions};
                source.storage.strides = {sheets.line, size.positions, 1};
                auto target = result;
                target.extents = source.extents;
                target.storage.strides = {size.positions, size.outputs * size.positions, 1};

                return backend::copy(recorder, source, target);
            });
        }

        auto correlate(backend::recorder& recorder, const nodes::convolve& node, const backend::tensor& slope,
                       const backend::tensor& value, const backend::tensor& result) -> backend::recorded {
            const auto size = figures_of(result.extents, slope.extents);
            const auto sheets = sheets_of(size, node.target);
            const auto window = backend::window{
                .rows = result.extents[2],
                .columns = result.extents[3],
                .options = node.options,
            };
            const auto taps = unfolded(recorder, value, window, slope.extents, sheets);
            if (!taps) {
                return std::unexpected(taps.error());
            }

            const auto is_laid = sheets.line == size.positions;
            const auto slopes = is_laid ? dense(recorder, slope, slope.extents)
                                        : unfolded(recorder, slope, {}, slope.extents,
                                                   {.count = 1, .taps = size.outputs, .line = sheets.line});
            if (!slopes) {
                return std::unexpected(slopes.error());
            }

            const auto whole = reshaped(result, {1, size.outputs, size.taps});
            const auto fits = sheets.count == 1 && sheets.taps == size.taps;
            auto sums = fits ? std::expected<backend::tensor, rei::error>{whole}
                             : recorder.scratch(result.dtype, {sheets.count, size.outputs, sheets.taps});
            if (!sums) {
                return std::unexpected(sums.error());
            }

            return multiply(recorder,
                            {
                                reshaped(*slopes, {sheets.count, size.outputs, sheets.line}),
                                backend::turned(*taps),
                            },
                            *sums)
                .and_then([&] -> backend::recorded {
                    if (fits) {
                        return {};
                    }

                    sums->extents.back() = size.taps;
                    if (sheets.count == 1) {
                        return backend::copy(recorder, *sums, whole);
                    }

                    return backend::add_up(recorder, *sums, reshaped(result, {size.outputs, size.taps}));
                });
        }
    } // namespace

    auto unfold_candidate(const backend::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::optional<backend::candidate> {
        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto rule = std::ranges::find(facts.rules.unfoldings, node.target, &backend::unfolding::target);
        if (rule == facts.rules.unfoldings.end() || inputs.size() != 2 || node.options.groups != 1 ||
            node.options.multiply_in || array.dtype() != ml::dtype::float32 ||
            facts.prefer == ml::preference::accuracy) {
            return std::nullopt;
        }

        const auto is_slope = node.target == nodes::role::second;
        const auto weight = is_slope ? array.shape().extents() : inputs[1].shape().extents();
        const auto small = is_slope ? inputs[0].shape().extents() : array.shape().extents();
        auto of_a_picture = figures_of(weight, small);
        of_a_picture.pictures = 1;
        const auto least = backend::product_size{
            .layers = {.left = 1, .right = 1, .result = 1},
            .rows = rows_of_a_block,
            .columns = columns_of_a_block,
            .inner = inner_of_a_block,
        };
        if (std::ranges::min(node.options.stride) < rule->fewest_stride || weight[0] < rule->fewest_outputs ||
            weight[0] % rows_of_a_block != 0 ||
            bytes_of(sheets_of(of_a_picture, node.target)) > rule->most_bytes ||
            backend::choose_for_stacks(facts, least, false).path != ml::path::hardware) {
            return std::nullopt;
        }

        return backend::candidate{
            .choice =
                {
                    .kernel = "unfold",
                    .path = ml::path::hardware,
                    .variant = std::to_underlying(kernel::variant::bits32),
                },
        };
    }

    auto record_unfolded(backend::recorder& recorder, const nodes::convolve& node,
                         std::span<const backend::tensor> inputs, const backend::tensor& result)
        -> backend::recorded {
        const auto is_slope = node.target == nodes::role::second;
        const auto size = is_slope ? figures_of(result.extents, inputs[0].extents)
                                   : figures_of(inputs[1].extents, result.extents);
        const auto& rule =
            *std::ranges::find(recorder.facts().rules.unfoldings, node.target, &backend::unfolding::target);
        const auto wanted = backend::parts(bytes_of(sheets_of(size, node.target)), rule.most_bytes);
        const auto at_once = std::max(size.pictures / wanted, std::uint64_t{1});
        const auto portions = backend::parts(size.pictures, at_once);
        const auto portion_of = [&](backend::tensor pictures, std::uint64_t index) -> backend::tensor {
            pictures.extents[0] = std::min(at_once, size.pictures - (index * at_once));
            pictures.storage.offset += index * at_once * pictures.storage.strides[0];

            return pictures;
        };

        if (!is_slope) {
            for (auto i = std::uint64_t{}; i < portions; i++) {
                const auto recorded =
                    convolve(recorder, node, portion_of(inputs[0], i), inputs[1], portion_of(result, i));
                if (!recorded) {
                    return recorded;
                }
            }

            return {};
        }

        const auto sums = backend::pieces_of(recorder, result.dtype, portions, result);
        if (!sums) {
            return std::unexpected(sums.error());
        }
        for (auto i = std::uint64_t{}; i < portions; i++) {
            auto part = reshaped(*sums, result.extents);
            part.storage.offset += i * backend::elements(result.extents);
            const auto recorded =
                correlate(recorder, node, portion_of(inputs[0], i), portion_of(inputs[1], i), part);
            if (!recorded) {
                return recorded;
            }
        }

        return backend::add_up(recorder, *sums, result);
    }
} // namespace rei::ml::backend
