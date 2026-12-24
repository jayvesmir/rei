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
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/matmul.hpp"
#include "rei/ml/vk/kernels/winograd_apart.hpp"
#include "rei/ml/vk/kernels/winograd_together.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    namespace {
        namespace apart = kernels::winograd_apart;
        namespace together = kernels::winograd_together;

        constexpr auto small_tile = 2U;
        constexpr auto large_tile = 4U;
        constexpr auto widest_padding = 2U;
        constexpr auto widest_stride_of_a_slope = 2U;
        constexpr auto bytes_of_a_slice = std::uint64_t{16} << 20U;
        constexpr auto bytes_of_a_block = std::uint64_t{24} << 20U;
        constexpr auto most_bytes_of_the_weights = std::uint64_t{512} << 20U;
        constexpr auto bytes_of_the_cache = std::uint64_t{64} << 20U;
        constexpr auto rows_of_a_step = std::uint64_t{64};
        constexpr auto most_tiles_of_a_whole_number = std::uint64_t{200'704};
        constexpr auto fewest_channels = std::uint64_t{48};
        constexpr auto fewest_channels_beside_matrices = std::uint64_t{256};
        constexpr auto enough_channels = std::uint64_t{64};
        constexpr auto enough_channels_beside_few = std::uint64_t{128};
        constexpr auto enough_channels_made = std::uint64_t{128};
        constexpr auto many_channels = std::uint64_t{1024};
        constexpr auto many_channels_made = std::uint64_t{2048};
        constexpr auto most_channels_of_a_plain_sum = std::uint64_t{256};
        constexpr auto most_channels_of_a_sum = std::uint64_t{8192};
        constexpr auto most_pixels_of_few_channels = std::uint64_t{16 * 16};
        constexpr auto most_pixels_of_many_channels = std::uint64_t{18 * 18};
        constexpr auto channels_for_a_pixel = std::uint64_t{8};
        constexpr auto most_pixels_beside_matrices = std::uint64_t{2 * 2};
        constexpr auto most_pixels_of_a_slope_beside_matrices = std::uint64_t{8 * 8};

        enum class transform : std::uint32_t { pictures, slopes, weights };

        struct pictures {
            std::array<std::uint64_t, 4> read;
            std::array<std::uint64_t, 4> made;
        };

        struct tiles {
            std::uint32_t side;
            std::uint64_t points;
            std::uint64_t down;
            std::uint64_t across;
            std::uint64_t count;
        };

        struct share {
            std::uint64_t tiles;
            std::uint64_t channels;
        };

        struct window {
            detail::transform transform;
            std::uint32_t side;
            std::uint64_t first{0};
            std::uint64_t count;
            std::uint64_t down{1};
            std::uint64_t across{1};
            std::array<std::uint32_t, 2> padding{};
            std::array<std::uint32_t, 2> stride{1, 1};
            bool turned{false};
        };

        struct ending {
            std::optional<detail::tensor> seen{};
            std::optional<detail::tensor> bias{};
            detail::tail tail{};
            bool adds{false};
        };

        auto tiles_over(std::span<const std::uint64_t> made, std::uint32_t side) -> detail::tiles {
            const auto down = detail::parts(made[2], side);
            const auto across = detail::parts(made[3], side);

            return {
                .side = side,
                .points = std::uint64_t{side + 2} * (side + 2),
                .down = down,
                .across = across,
                .count = made[0] * down * across,
            };
        }

        auto rows_within(std::uint64_t bytes, std::uint64_t points, std::uint64_t columns) noexcept
            -> std::uint64_t {
            const auto wanted = bytes / (points * columns * sizeof(float));

            return std::max(wanted / rows_of_a_step, std::uint64_t{1}) * rows_of_a_step;
        }

        auto share_of(const detail::tiles& tiles, std::uint64_t read, std::uint64_t channels) noexcept
            -> detail::share {
            const auto rows = rows_within(bytes_of_a_slice, tiles.points, std::max(read, channels));

            return {.tiles = std::min(rows, tiles.count), .channels = channels};
        }

        auto share_in_blocks(const detail::tiles& tiles, std::uint64_t read, std::uint64_t made) noexcept
            -> detail::share {
            return share_of(tiles, read, std::min(rows_within(bytes_of_a_block, tiles.points, read), made));
        }

        auto cut_to(detail::tensor stack, std::uint64_t rows, std::uint64_t columns) -> detail::tensor {
            stack.extents[1] = rows;
            stack.extents[2] = columns;
            stack.storage.strides = detail::dense_strides(stack.extents);

            return stack;
        }

        auto part_of(detail::tensor whole, std::size_t axis, std::uint64_t first, std::uint64_t count)
            -> detail::tensor {
            whole.storage.offset += first * whole.storage.strides[axis];
            whole.extents[axis] = count;

            return whole;
        }

        auto turned(detail::tensor stack) -> detail::tensor {
            std::swap(stack.extents[1], stack.extents[2]);
            std::swap(stack.storage.strides[1], stack.storage.strides[2]);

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
                .stride_down = window.stride[0],
                .stride_across = window.stride[1],
            };
            const auto pipeline = detail::pipeline_of<apart::set_0, apart::constants>(
                recorder, "winograd_apart", apart::variant::float32, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }

            const auto channels = source.extents[1];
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
                          static_cast<std::uint32_t>(detail::parts(window.count, apart::local_size.height)),
                          1);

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
                .function = std::to_underlying(detail::function_of(tail)),
                .keeps_zeros = seen.has_value(),
            };
            const auto pipeline = detail::pipeline_of<together::set_0, together::constants>(
                recorder, "winograd_together", together::variant::float32, constants.values());
            if (!pipeline) {
                return std::unexpected(pipeline.error());
            }
            const auto leak = detail::leak_of(tail, result.dtype);
            if (!leak) {
                return std::unexpected(leak.error());
            }

            const auto channels = source.extents[2];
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
                .planes = static_cast<std::uint32_t>(result.storage.strides[0] / result.storage.strides[1]),
                .channels = static_cast<std::uint32_t>(channels),
                .words = seen ? static_cast<std::uint32_t>(seen->extents[1]) : 0U,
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
                .leak = static_cast<float>(*leak),
            });
            pass.dispatch(
                static_cast<std::uint32_t>(detail::parts(channels, together::local_size.width)),
                static_cast<std::uint32_t>(detail::parts(window.count, together::local_size.height)), 1);

            return {};
        }

        auto multiply(detail::recorder& recorder, const detail::tensor& left, const detail::tensor& right,
                      bool adds_in_parts, const detail::tensor& result) -> detail::recorded {
            return detail::record(recorder, nodes::matmul{},
                                  {
                                      .path = ml::path::generic,
                                      .variant = std::to_underlying(kernels::matmul::variant::float32),
                                      .adds_in_parts = adds_in_parts,
                                  },
                                  std::array{left, right}, result);
        }

        auto weight_of(const nodes::convolve& node, const ml::array& array)
            -> std::span<const std::uint64_t> {
            return node.target == nodes::role::second
                       ? array.shape().extents()
                       : ml::detail::operation::of(array).inputs()[1].shape().extents();
        }

        auto spread(std::span<const std::uint64_t> extents, std::array<std::uint32_t, 2> stride)
            -> std::array<std::uint64_t, 4> {
            return {
                extents[0],
                extents[1],
                ((extents[2] - 1) * stride[0]) + 1,
                ((extents[3] - 1) * stride[1]) + 1,
            };
        }

        auto pictures_of(const nodes::convolve& node, const ml::array& array) -> detail::pictures {
            const auto inputs = ml::detail::operation::of(array).inputs();
            const auto first = spread(inputs[0].shape().extents(), node.options.stride);
            const auto& other = node.target == nodes::role::second ? inputs[1] : array;
            const auto second = spread(other.shape().extents(), {1, 1});

            return node.target == nodes::role::second ? pictures{.read = second, .made = first}
                                                      : pictures{.read = first, .made = second};
        }

        auto window_over(const detail::tiles& tiles, std::uint64_t first, std::uint64_t most,
                         std::array<std::uint32_t, 2> padding) -> detail::window {
            return {
                .transform = transform::pictures,
                .side = tiles.side,
                .first = first,
                .count = std::min(most, tiles.count - first),
                .down = tiles.down,
                .across = tiles.across,
                .padding = padding,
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
            const auto read = value.extents[1];
            const auto made = result.extents[1];
            const auto tiles = tiles_over(result.extents, side);
            const auto bytes = tiles.points * read * made * sizeof(float);
            auto share = share_in_blocks(tiles, read, made);
            const auto slices = detail::parts(tiles.count, share.tiles);
            if (slices > 1 && bytes < slices * bytes_of_the_cache &&
                bytes <= std::min(most_bytes_of_the_weights, recorder.facts().largest_buffer)) {
                share = share_of(tiles, read, made);
            }

            const auto weights = recorder.scratch(ml::dtype::float32, {tiles.points, read, share.channels});
            if (!weights) {
                return std::unexpected(weights.error());
            }
            const auto pictures = recorder.scratch(ml::dtype::float32, {tiles.points, share.tiles, read});
            if (!pictures) {
                return std::unexpected(pictures.error());
            }
            const auto sums =
                recorder.scratch(ml::dtype::float32, {tiles.points, share.tiles, share.channels});
            if (!sums) {
                return std::unexpected(sums.error());
            }

            auto seen = std::optional<detail::tensor>{};
            if (side == large_tile) {
                auto marks = recorder.scratch(ml::dtype::uint32,
                                              {share.tiles, detail::parts(read, apart::local_size.width)});
                if (!marks) {
                    return std::unexpected(std::move(marks).error());
                }
                seen = std::move(*marks);
            }

            const auto is_turned = node.target == nodes::role::first;
            auto padding = node.options.padding;
            auto weight = inputs[1];
            if (is_turned) {
                padding = {widest_padding - padding[0], widest_padding - padding[1]};
            } else {
                std::swap(weight.extents[0], weight.extents[1]);
                std::swap(weight.storage.strides[0], weight.storage.strides[1]);
            }

            const auto adds_in_parts = read > most_channels_of_a_plain_sum;
            for (auto first = std::uint64_t{0}; first < tiles.count; first += share.tiles) {
                auto window = window_over(tiles, first, share.tiles, padding);
                window.stride = node.options.stride;
                const auto picture = cut_to(*pictures, window.count, read);
                if (auto taken = take_apart(recorder, value, window, seen, picture); !taken) {
                    return taken;
                }

                for (auto begin = std::uint64_t{0}; begin < made; begin += share.channels) {
                    const auto channels = std::min(share.channels, made - begin);
                    const auto block_of = [&](const detail::tensor& whole) -> detail::tensor {
                        return part_of(whole, 1, begin, channels);
                    };
                    const auto taps = cut_to(*weights, read, channels);
                    const auto sum = cut_to(*sums, window.count, channels);
                    if (first == 0 || share.channels < made) {
                        const auto taken = take_apart(recorder, block_of(weight),
                                                      {
                                                          .transform = transform::weights,
                                                          .side = side,
                                                          .count = read,
                                                          .turned = is_turned,
                                                      },
                                                      std::nullopt, taps);
                        if (!taken) {
                            return taken;
                        }
                    }

                    const auto ending = detail::ending{
                        .seen = seen,
                        .bias = inputs.size() == 3 ? std::optional{part_of(inputs[2], 0, begin, channels)}
                                                   : std::nullopt,
                        .tail =
                            {
                                .factor = tail.factor.transform(block_of),
                                .addend = tail.addend.transform(block_of),
                                .function = tail.function,
                            },
                    };
                    const auto done = multiply(recorder, picture, taps, adds_in_parts, sum)
                                          .and_then([&] -> detail::recorded {
                                              return put_together(recorder, sum, over_results(window), ending,
                                                                  block_of(result));
                                          });
                    if (!done) {
                        return done;
                    }
                }
            }

            return {};
        }

        auto correlate(detail::recorder& recorder, const nodes::convolve& node, std::uint32_t side,
                       std::span<const detail::tensor> inputs, const detail::tensor& result)
            -> detail::recorded {
            const auto& slope = inputs[0];
            const auto& value = inputs[1];
            const auto made = result.extents[0];
            const auto read = result.extents[1];
            const auto tiles = tiles_over(spread(slope.extents, node.options.stride), side);
            const auto share = share_in_blocks(tiles, read, made);
            const auto sums = recorder.scratch(ml::dtype::float32, {tiles.points, share.channels, read});
            if (!sums) {
                return std::unexpected(sums.error());
            }
            const auto pictures = recorder.scratch(ml::dtype::float32, {tiles.points, share.tiles, read});
            if (!pictures) {
                return std::unexpected(pictures.error());
            }
            const auto slopes =
                recorder.scratch(ml::dtype::float32, {tiles.points, share.tiles, share.channels});
            if (!slopes) {
                return std::unexpected(slopes.error());
            }

            constexpr auto adds_in_parts = true;
            for (auto first = std::uint64_t{0}; first < tiles.count; first += share.tiles) {
                const auto window = window_over(tiles, first, share.tiles, node.options.padding);
                auto over_slopes = over_results(window);
                over_slopes.stride = node.options.stride;
                const auto picture = cut_to(*pictures, window.count, read);
                if (auto taken = take_apart(recorder, value, window, std::nullopt, picture); !taken) {
                    return taken;
                }

                for (auto begin = std::uint64_t{0}; begin < made; begin += share.channels) {
                    const auto channels = std::min(share.channels, made - begin);
                    const auto other = cut_to(*slopes, window.count, channels);
                    const auto sum = cut_to(*sums, channels, read);
                    const auto done =
                        take_apart(recorder, part_of(slope, 1, begin, channels), over_slopes, std::nullopt,
                                   other)
                            .and_then([&] -> detail::recorded {
                                return multiply(recorder, turned(other), picture, adds_in_parts, sum);
                            })
                            .and_then([&] -> detail::recorded {
                                return put_together(recorder, sum,
                                                    {
                                                        .transform = transform::weights,
                                                        .side = side,
                                                        .count = channels,
                                                    },
                                                    {.adds = first > 0}, part_of(result, 0, begin, channels));
                            });
                    if (!done) {
                        return done;
                    }
                }
            }

            return {};
        }
    } // namespace

    auto hash_of_winograd(std::uint32_t side) noexcept -> std::optional<std::uint64_t> {
        if (side != small_tile && side != large_tile) {
            return std::nullopt;
        }

        return detail::hash_of(
            kernels::matmul::float32_spirv,
            detail::hash_of(together::float32_spirv, detail::hash_of(apart::float32_spirv)));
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
        const auto widest_stride =
            narrow || node.target == nodes::role::result ? 1U : widest_stride_of_a_slope;
        if (!takes_floats || groups != 1 || std::ranges::max(stride) > widest_stride ||
            dilation != std::array{1U, 1U} || weight[2] != 3 || weight[3] != 3 ||
            std::ranges::max(padding) > widest_padding ||
            channels < (narrow ? fewest_channels_beside_matrices : fewest_channels) ||
            facts.prefer == vk::preference::accuracy || most_channels > most_channels_of_a_sum) {
            return std::nullopt;
        }

        const auto [read, made] = pictures_of(node, array);
        const auto is_small =
            std::min({read[2], read[3], made[2], made[3]}) <= small_tile ||
            (most_channels >= many_channels && made[2] * made[3] <= most_pixels_of_many_channels);
        const auto side = is_small ? small_tile : large_tile;

        return detail::candidate{
            .choice =
                {
                    .kernel = "winograd",
                    .path = narrow ? ml::path::converted : ml::path::generic,
                    .variant = side,
                },
            .is_exact = side == small_tile,
        };
    }

    auto rank_of_winograd(const nodes::convolve& node, const ml::array& array) -> detail::rank {
        const auto weight = weight_of(node, array);
        const auto made = pictures_of(node, array).made;
        const auto pixels = made[2] * made[3];
        const auto is_slope = node.target == nodes::role::second;
        if (!is_slope && made[1] >= many_channels_made && pixels * channels_for_a_pixel < made[1]) {
            return rank::last;
        }
        if (node.options.multiply_in) {
            const auto most = is_slope ? most_pixels_of_a_slope_beside_matrices : most_pixels_beside_matrices;
            return pixels <= most ? rank::first : rank::before_plain;
        }

        if (std::ranges::max(node.options.stride) > 1) {
            const auto makes_enough = made[1] >= enough_channels_made && weight[1] >= enough_channels;
            return makes_enough || !is_slope ? rank::before_plain : rank::last;
        }

        const auto [channels, most_channels] = std::minmax(weight[0], weight[1]);
        const auto pays = is_slope || channels >= enough_channels ||
                          most_channels >= enough_channels_beside_few ||
                          pixels <= most_pixels_of_few_channels;
        return pays ? rank::before_plain : rank::last;
    }

    auto winograd_keeps_whole_numbers(const nodes::convolve& node, const ml::array& array) -> bool {
        return node.target != nodes::role::second ||
               tiles_over(pictures_of(node, array).made, large_tile).count <= most_tiles_of_a_whole_number;
    }

    auto winograd(detail::recorder& recorder, const nodes::convolve& node, const detail::choice& choice,
                  std::span<const detail::tensor> inputs, const detail::tail& tail,
                  const detail::tensor& result) -> detail::recorded {
        return node.target == nodes::role::second
                   ? correlate(recorder, node, choice.variant, inputs, result)
                   : convolve(recorder, node, choice.variant, inputs, tail, result);
    }
} // namespace rei::ml::vk::detail
