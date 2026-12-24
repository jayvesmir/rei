#include "rei/ml/vk/detail/winograd.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/matmul.hpp"
#include "rei/ml/vk/kernels/winograd_apart.hpp"
#include "rei/ml/vk/kernels/winograd_together.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace apart = kernels::winograd_apart;
        namespace together = kernels::winograd_together;

        constexpr auto small_tile = 2U;
        constexpr auto large_tile = 4U;
        constexpr auto widest_padding = 2U;
        constexpr auto bytes_of_a_slice = std::uint64_t{16} << 20U;
        constexpr auto tiles_of_a_step = std::uint64_t{64};
        constexpr auto most_rows_of_a_stack = std::uint64_t{1} << 16U;
        constexpr auto most_tiles_of_a_sum = std::uint64_t{256};
        constexpr auto most_tiles_of_a_whole_number = std::uint64_t{200'704};
        constexpr auto fewest_channels = std::uint64_t{48};
        constexpr auto fewest_channels_beside_matrices = std::uint64_t{256};
        constexpr auto enough_channels = std::uint64_t{64};
        constexpr auto most_channels_of_a_sum = std::uint64_t{2560};
        constexpr auto most_pixels_of_few_channels = std::uint64_t{16 * 16};
        constexpr auto most_pixels_beside_matrices = std::uint64_t{2 * 2};
        constexpr auto most_pixels_of_a_slope_beside_matrices = std::uint64_t{8 * 8};

        enum class transform : std::uint32_t { pictures, slopes, weights };

        struct pictures {
            std::span<const std::uint64_t> read;
            std::span<const std::uint64_t> made;
        };

        struct tiles {
            std::uint32_t side;
            std::uint64_t points;
            std::uint64_t down;
            std::uint64_t across;
            std::uint64_t count;
            std::uint64_t of_a_slice;
        };

        struct blocks {
            std::uint64_t count;
            std::uint64_t rows;
        };

        struct window {
            detail::transform transform;
            std::uint32_t side;
            std::uint64_t first{0};
            std::uint64_t count;
            std::uint64_t down{1};
            std::uint64_t across{1};
            std::array<std::uint32_t, 2> padding{};
            bool turned{false};
        };

        struct ending {
            std::optional<detail::tensor> seen{};
            std::optional<detail::tensor> bias{};
            detail::tail tail{};
            bool adds{false};
        };

        auto tiles_of_a_slice(std::uint64_t points, std::uint64_t channels) noexcept -> std::uint64_t {
            const auto wanted =
                std::min(bytes_of_a_slice / (points * channels * sizeof(float)), most_rows_of_a_stack);

            return std::max(wanted / tiles_of_a_step, std::uint64_t{1}) * tiles_of_a_step;
        }

        auto tiles_over(const detail::pictures& given, std::uint32_t side) -> detail::tiles {
            const auto points = std::uint64_t{side + 2} * (side + 2);
            const auto down = detail::parts(given.made[2], side);
            const auto across = detail::parts(given.made[3], side);
            const auto count = given.made[0] * down * across;
            const auto channels = std::max(given.read[1], given.made[1]);

            return {
                .side = side,
                .points = points,
                .down = down,
                .across = across,
                .count = count,
                .of_a_slice = std::min(tiles_of_a_slice(points, channels), count),
            };
        }

        auto blocks_of(std::uint64_t tiles) noexcept -> detail::blocks {
            const auto count = detail::parts(tiles, most_tiles_of_a_sum);

            return {.count = count, .rows = detail::parts(tiles, count)};
        }

        auto cut_to(detail::tensor stack, std::uint64_t rows) -> detail::tensor {
            stack.extents[2] = rows;
            stack.storage.strides = detail::dense_strides(stack.extents);

            return stack;
        }

        auto in_blocks(detail::tensor stack, const detail::blocks& blocks) -> detail::tensor {
            stack.extents[0] = blocks.count;
            stack.extents[2] = blocks.rows;
            stack.storage.strides[0] = blocks.rows * stack.storage.strides[2];

            return stack;
        }

        auto turned(detail::tensor stack) -> detail::tensor {
            std::swap(stack.extents[2], stack.extents[3]);
            std::swap(stack.storage.strides[2], stack.storage.strides[3]);

            return stack;
        }

        auto take_apart(detail::recorder& recorder, const detail::tensor& source,
                        const detail::window& window, const std::optional<detail::tensor>& seen,
                        const detail::tensor& target) -> detail::recorded {
            const auto constants = apart::specializations{
                .tile = window.side,
                .chosen = std::to_underlying(window.transform),
                .turned = window.turned,
                .marks = seen.has_value(),
            };
            const auto pipeline = detail::pipeline_of<apart::set_0, apart::constants>(
                recorder, "winograd_apart", apart::variant::float32, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto channels = source.extents[1];
            const auto rows = target.extents[2];
            const auto from = recorder.bind(source);
            const auto written = std::array{target, seen.value_or(target)};
            auto& pass = recorder.pass({&source, 1}, written);
            pass.bind(*pipeline);
            pass.push_descriptors(apart::set_0{
                .source = from.range,
                .result = recorder.bind(target).range,
                .seen = recorder.bind(written.back()).range,
            });
            pass.push_constants(apart::constants{
                .channels = static_cast<std::uint32_t>(channels),
                .rows = static_cast<std::uint32_t>(rows),
                .tiles = static_cast<std::uint32_t>(window.count),
                .first = static_cast<std::uint32_t>(window.first),
                .down = static_cast<std::uint32_t>(window.down),
                .across = static_cast<std::uint32_t>(window.across),
                .height = static_cast<std::uint32_t>(source.extents[2]),
                .width = static_cast<std::uint32_t>(source.extents[3]),
                .padding_down = window.padding[0],
                .padding_across = window.padding[1],
                .source = detail::operand_of<apart::operand>(source, from),
            });
            pass.dispatch(static_cast<std::uint32_t>(detail::parts(channels, apart::local_size.width)),
                          static_cast<std::uint32_t>(detail::parts(rows, apart::local_size.height)), 1);

            return {};
        }

        auto put_together(detail::recorder& recorder, const detail::tensor& source,
                          const detail::window& window, const detail::ending& ending,
                          const detail::tensor& result) -> detail::recorded {
            const auto& [seen, bias, tail, adds] = ending;
            const auto constants = together::specializations{
                .tile = window.side,
                .chosen = std::to_underlying(window.transform),
                .adds = adds,
                .biased = bias.has_value(),
                .has_factor = tail.factor.has_value(),
                .has_addend = tail.addend.has_value(),
                .function = detail::function_of(tail),
                .keeps_zeros = seen.has_value(),
            };
            const auto pipeline = detail::pipeline_of<together::set_0, together::constants>(
                recorder, "winograd_together", together::variant::float32, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto channels = source.extents[3];
            const auto read = std::array{
                source,
                bias.value_or(source),
                tail.factor.value_or(source),
                tail.addend.value_or(source),
                seen.value_or(source),
            };
            const auto& [sums, shift, factor, addend, marked] = read;
            const auto bound_bias = recorder.bind(shift);
            const auto bound_factor = recorder.bind(factor);
            const auto bound_addend = recorder.bind(addend);
            auto& pass = recorder.pass(read, result);
            pass.bind(*pipeline);
            pass.push_descriptors(together::set_0{
                .source = recorder.bind(sums).range,
                .bias = bound_bias.range,
                .scales = bound_factor.range,
                .addend = bound_addend.range,
                .seen = recorder.bind(marked).range,
                .result = recorder.bind(result).range,
            });
            pass.push_constants(together::constants{
                .channels = static_cast<std::uint32_t>(channels),
                .words = seen ? static_cast<std::uint32_t>(seen->extents[1]) : 0U,
                .blocks = static_cast<std::uint32_t>(source.extents[0]),
                .tiles = static_cast<std::uint32_t>(window.count),
                .first = static_cast<std::uint32_t>(window.first),
                .down = static_cast<std::uint32_t>(window.down),
                .across = static_cast<std::uint32_t>(window.across),
                .height = static_cast<std::uint32_t>(result.extents[2]),
                .width = static_cast<std::uint32_t>(result.extents[3]),
                .bias = bound_bias.offset,
                .bias_stride = static_cast<std::uint32_t>(shift.storage.strides[0]),
                .factor = bound_factor.offset,
                .factor_stride = detail::steps_of(factor)[1],
                .addend = detail::operand_of<together::operand>(addend, bound_addend),
                .leak = tail.function ? static_cast<float>(tail.function->parameter) : 0.0F,
            });
            pass.dispatch(
                static_cast<std::uint32_t>(detail::parts(channels, together::local_size.width)),
                static_cast<std::uint32_t>(detail::parts(window.count, together::local_size.height)), 1);

            return {};
        }

        auto multiply(detail::recorder& recorder, const detail::tensor& left, const detail::tensor& right,
                      const detail::tensor& result) -> detail::recorded {
            return detail::record(recorder, nodes::matmul{},
                                  {
                                      .path = ml::path::generic,
                                      .variant = std::to_underlying(kernels::matmul::variant::float32),
                                  },
                                  std::array{left, right}, result);
        }

        auto weight_of(const nodes::convolve& node, const ml::array& array)
            -> std::span<const std::uint64_t> {
            return node.target == nodes::role::second
                       ? array.shape().extents()
                       : ml::detail::operation::of(array).inputs()[1].shape().extents();
        }

        auto pictures_of(const nodes::convolve& node, const ml::array& array) -> detail::pictures {
            const auto inputs = ml::detail::operation::of(array).inputs();
            const auto first = inputs[0].shape().extents();

            return node.target == nodes::role::second
                       ? pictures{.read = inputs[1].shape().extents(), .made = first}
                       : pictures{.read = first, .made = array.shape().extents()};
        }

        auto window_over(const detail::tiles& tiles, std::uint64_t first) -> detail::window {
            return {
                .transform = transform::pictures,
                .side = tiles.side,
                .first = first,
                .count = std::min(tiles.of_a_slice, tiles.count - first),
                .down = tiles.down,
                .across = tiles.across,
            };
        }

        auto over_results(detail::window window) -> detail::window {
            window.transform = transform::slopes;
            window.padding = {};

            return window;
        }

        auto convolve(detail::recorder& recorder, const nodes::convolve& node, std::uint32_t side,
                      std::span<const detail::tensor> inputs, const detail::tail& tail,
                      const detail::tensor& result) -> detail::recorded {
            const auto& value = inputs[0];
            const auto tiles = tiles_over({.read = value.extents, .made = result.extents}, side);
            const auto read = value.extents[1];
            const auto made = result.extents[1];
            const auto weights = recorder.scratch(ml::dtype::float32, {1, tiles.points, read, made});
            if (!weights) {
                return std::unexpected(weights.error());
            }
            const auto pictures =
                recorder.scratch(ml::dtype::float32, {1, tiles.points, tiles.of_a_slice, read});
            if (!pictures) {
                return std::unexpected(pictures.error());
            }
            const auto sums = recorder.scratch(ml::dtype::float32, {1, tiles.points, tiles.of_a_slice, made});
            if (!sums) {
                return std::unexpected(sums.error());
            }

            auto ending = detail::ending{.tail = tail};
            if (inputs.size() == 3) {
                ending.bias = inputs[2];
            }
            if (side == large_tile) {
                auto seen = recorder.scratch(
                    ml::dtype::uint32, {tiles.of_a_slice, detail::parts(read, apart::local_size.width)});
                if (!seen) {
                    return std::unexpected(std::move(seen).error());
                }
                ending.seen = std::move(*seen);
            }

            const auto is_turned = node.target == nodes::role::first;
            auto weight = inputs[1];
            if (!is_turned) {
                std::swap(weight.extents[0], weight.extents[1]);
                std::swap(weight.storage.strides[0], weight.storage.strides[1]);
            }
            const auto over_weights = detail::window{
                .transform = transform::weights,
                .side = side,
                .count = read,
                .turned = is_turned,
            };
            if (auto taken = take_apart(recorder, weight, over_weights, std::nullopt, *weights); !taken) {
                return taken;
            }

            for (auto first = std::uint64_t{0}; first < tiles.count; first += tiles.of_a_slice) {
                auto window = window_over(tiles, first);
                window.padding = node.options.padding;
                if (is_turned) {
                    window.padding = {
                        widest_padding - window.padding[0],
                        widest_padding - window.padding[1],
                    };
                }
                const auto picture = cut_to(*pictures, window.count);
                const auto sum = cut_to(*sums, window.count);
                const auto done =
                    take_apart(recorder, value, window, ending.seen, picture)
                        .and_then(
                            [&] -> detail::recorded { return multiply(recorder, picture, *weights, sum); })
                        .and_then([&] -> detail::recorded {
                            return put_together(recorder, sum, over_results(window), ending, result);
                        });
                if (!done) {
                    return done;
                }
            }

            return {};
        }

        auto correlate(detail::recorder& recorder, const nodes::convolve& node, std::uint32_t side,
                       std::span<const detail::tensor> inputs, const detail::tensor& result)
            -> detail::recorded {
            const auto& slope = inputs[0];
            const auto& value = inputs[1];
            const auto tiles = tiles_over({.read = value.extents, .made = slope.extents}, side);
            const auto outputs = result.extents[0];
            const auto most = blocks_of(tiles.of_a_slice);
            const auto rows = most.count * most.rows;
            const auto sums =
                recorder.scratch(ml::dtype::float32, {most.count, tiles.points, outputs, result.extents[1]});
            if (!sums) {
                return std::unexpected(sums.error());
            }
            const auto pictures =
                recorder.scratch(ml::dtype::float32, {1, tiles.points, rows, result.extents[1]});
            if (!pictures) {
                return std::unexpected(pictures.error());
            }
            const auto slopes = recorder.scratch(ml::dtype::float32, {1, tiles.points, rows, outputs});
            if (!slopes) {
                return std::unexpected(slopes.error());
            }

            for (auto first = std::uint64_t{0}; first < tiles.count; first += tiles.of_a_slice) {
                auto window = window_over(tiles, first);
                window.padding = node.options.padding;
                const auto blocks = blocks_of(window.count);
                const auto picture = cut_to(*pictures, blocks.count * blocks.rows);
                const auto others = cut_to(*slopes, blocks.count * blocks.rows);
                auto sum = *sums;
                sum.extents[0] = blocks.count;
                const auto done =
                    take_apart(recorder, value, window, std::nullopt, picture)
                        .and_then([&] -> detail::recorded {
                            return take_apart(recorder, slope, over_results(window), std::nullopt, others);
                        })
                        .and_then([&] -> detail::recorded {
                            return multiply(recorder, turned(in_blocks(others, blocks)),
                                            in_blocks(picture, blocks), sum);
                        })
                        .and_then([&] -> detail::recorded {
                            return put_together(recorder, sum,
                                                {
                                                    .transform = transform::weights,
                                                    .side = side,
                                                    .count = outputs,
                                                },
                                                {.adds = first > 0}, result);
                        });
                if (!done) {
                    return done;
                }
            }

            return {};
        }
    } // namespace

    auto is_a_tile_of_winograd(std::uint32_t side) noexcept -> bool {
        return side == small_tile || side == large_tile;
    }

    auto by_winograd(const detail::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::optional<detail::candidate> {
        const auto& [stride, padding, dilation, groups, narrow] = node.options;
        const auto weight = weight_of(node, array);
        const auto [channels, most_channels] = std::minmax(weight[0], weight[1]);
        const auto takes_floats =
            array.dtype() == ml::dtype::float32 &&
            ml::detail::operation::of(array).inputs()[0].dtype() == ml::dtype::float32 &&
            (!narrow || *narrow == ml::dtype::float16 || *narrow == ml::dtype::bfloat16);
        if (!takes_floats || groups != 1 || stride != std::array{1U, 1U} || dilation != std::array{1U, 1U} ||
            weight[2] != 3 || weight[3] != 3 || std::ranges::max(padding) > widest_padding ||
            channels < (narrow ? fewest_channels_beside_matrices : fewest_channels) ||
            most_channels > most_rows_of_a_stack) {
            return std::nullopt;
        }

        const auto given = pictures_of(node, array);
        if (node.target != nodes::role::second && given.read[1] > most_channels_of_a_sum) {
            return std::nullopt;
        }

        const auto shortest = std::min({given.read[2], given.read[3], given.made[2], given.made[3]});
        const auto side = shortest > small_tile ? large_tile : small_tile;
        const auto points = std::uint64_t{side + 2} * (side + 2);
        const auto of_a_slice = tiles_of_a_slice(points, most_channels);
        const auto rows = std::max(of_a_slice, channels * blocks_of(of_a_slice).count);
        if (points * rows * most_channels * sizeof(float) > facts.largest_buffer) {
            return std::nullopt;
        }

        return detail::candidate{
            .kernel = "winograd",
            .choice =
                {
                    .path = narrow ? ml::path::converted : ml::path::generic,
                    .variant = side,
                    .scheme = scheme::winograd,
                },
            .is_exact = side == small_tile,
        };
    }

    auto rank_of_winograd(const nodes::convolve& node, const ml::array& array) -> detail::rank {
        const auto weight = weight_of(node, array);
        const auto made = pictures_of(node, array).made;
        const auto pixels = made[2] * made[3];
        const auto is_slope = node.target == nodes::role::second;
        if (node.options.multiply_in) {
            const auto most = is_slope ? most_pixels_of_a_slope_beside_matrices : most_pixels_beside_matrices;
            return pixels <= most ? rank::first : rank::before_plain;
        }

        const auto pays = is_slope || std::min(weight[0], weight[1]) >= enough_channels ||
                          pixels <= most_pixels_of_few_channels;
        return pays ? rank::before_plain : rank::last;
    }

    auto winograd_keeps_whole_numbers(const nodes::convolve& node, const ml::array& array) -> bool {
        return node.target != nodes::role::second ||
               tiles_over(pictures_of(node, array), large_tile).count <= most_tiles_of_a_whole_number;
    }

    auto winograd(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                  std::span<const detail::tensor> inputs, const detail::tail& tail,
                  const detail::tensor& result) -> detail::recorded {
        return node.target == nodes::role::second
                   ? correlate(recorder, node, choice.variant, inputs, result)
                   : convolve(recorder, node, choice.variant, inputs, tail, result);
    }
} // namespace rei::ml::vk::detail
