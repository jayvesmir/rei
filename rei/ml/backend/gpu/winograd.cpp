#include "rei/ml/backend/gpu/winograd.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/winograd_apart.hpp"
#include "rei/ml/backend/gpu/kernels/winograd_together.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::backend {
    namespace {
        namespace apart = kernels::winograd_apart;
        namespace together = kernels::winograd_together;

        constexpr auto small_tile = backend::sides_of_winograd.front();
        constexpr auto large_tile = backend::sides_of_winograd.back();
        constexpr auto widest_padding = 2U;
        constexpr auto widest_stride_of_a_slope = 2U;
        constexpr auto bytes_of_a_slice = std::uint64_t{16} << 20U;
        constexpr auto bytes_of_a_block = std::uint64_t{24} << 20U;
        constexpr auto most_bytes_of_the_weights = std::uint64_t{512} << 20U;
        constexpr auto bytes_of_the_cache = std::uint64_t{64} << 20U;
        constexpr auto rows_of_a_step = std::uint64_t{64};
        constexpr auto tiles_held_together = std::uint64_t{16};
        constexpr auto most_tiles_of_a_whole_number = std::uint64_t{200'704};
        constexpr auto enough_channels = std::uint64_t{64};
        constexpr auto enough_channels_beside_few = std::uint64_t{128};
        constexpr auto enough_channels_made = std::uint64_t{128};
        constexpr auto many_channels = std::uint64_t{1024};
        constexpr auto many_channels_made = std::uint64_t{2048};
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

        struct slice {
            backend::transform transform;
            std::uint32_t side;
            std::uint64_t first{0};
            std::uint64_t count;
            std::uint64_t down{1};
            std::uint64_t across{1};
            std::array<std::uint32_t, 2> padding{};
            std::array<std::uint32_t, 2> stride{1, 1};
            bool reversed{false};
        };

        struct finish {
            std::optional<backend::tensor> seen{};
            std::optional<backend::tensor> bias{};
            backend::tail tail{};
            bool adds{false};
        };

        auto tiles_over(std::span<const std::uint64_t> made, std::uint32_t side) -> backend::tiles {
            const auto down = backend::parts(made[2], side);
            const auto across = backend::parts(made[3], side);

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

        auto share_of(const backend::tiles& tiles, std::uint64_t read, std::uint64_t channels) noexcept
            -> backend::share {
            const auto rows = rows_within(bytes_of_a_slice, tiles.points, std::max(read, channels));

            return {.tiles = std::min(rows, tiles.count), .channels = channels};
        }

        auto share_in_blocks(const backend::tiles& tiles, std::uint64_t read, std::uint64_t made) noexcept
            -> backend::share {
            return share_of(tiles, read, std::min(rows_within(bytes_of_a_block, tiles.points, read), made));
        }

        auto cut_to(backend::tensor stack, std::uint64_t rows, std::uint64_t columns) -> backend::tensor {
            stack.extents[1] = rows;
            stack.extents[2] = columns;
            stack.storage.strides = backend::dense_strides(stack.extents);

            return stack;
        }

        auto part_of(backend::tensor whole, std::size_t axis, std::uint64_t first, std::uint64_t count)
            -> backend::tensor {
            whole.storage.offset += first * whole.storage.strides[axis];
            whole.extents[axis] = count;

            return whole;
        }

        auto slice_over(const backend::tiles& tiles, std::uint64_t first, std::uint64_t most,
                        std::array<std::uint32_t, 2> padding) -> backend::slice {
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

        auto over_results(backend::slice slice) -> backend::slice {
            slice.transform = transform::slopes;
            slice.padding = {};

            return slice;
        }

        auto spread_by(std::span<const std::uint64_t> extents, std::array<std::uint32_t, 2> stride)
            -> std::array<std::uint64_t, 4> {
            return {
                extents[0],
                extents[1],
                ((extents[2] - 1) * stride[0]) + 1,
                ((extents[3] - 1) * stride[1]) + 1,
            };
        }

        auto to_points(backend::recorder& recorder, const backend::tensor& source,
                       const backend::slice& slice, const std::optional<backend::tensor>& seen,
                       const backend::tensor& target) -> backend::recorded {
            const auto constants = apart::specializations{
                .tile = slice.side,
                .chosen = std::to_underlying(slice.transform),
                .reversed = slice.reversed,
                .keeps_zeros = seen.has_value(),
                .stride_down = slice.stride[0],
                .stride_across = slice.stride[1],
            };

            const auto channels = source.extents[1];
            const auto laid_out = target.extents[1];
            const auto from = recorder.bind(source);
            const auto written = std::array{target, seen.value_or(target)};

            return recorder.run(
                {
                    .kernel = "winograd_apart",
                    .variant =
                        std::to_underlying(laid_out == slice.count ? apart::variant::float32
                                                                   : apart::variant::float32_in_sixteens),
                    .constants = constants.values(),
                },
                apart::arrays{
                    .source = from.range,
                    .result = recorder.bind(target).range,
                    .seen = recorder.bind(written.back()).range,
                },
                apart::constants{
                    .channels = static_cast<std::uint32_t>(channels),
                    .tiles = static_cast<std::uint32_t>(slice.count),
                    .first = static_cast<std::uint32_t>(slice.first),
                    .down = static_cast<std::uint32_t>(slice.down),
                    .across = static_cast<std::uint32_t>(slice.across),
                    .height = static_cast<std::uint32_t>(source.extents[2]),
                    .width = static_cast<std::uint32_t>(source.extents[3]),
                    .padding_down = slice.padding[0],
                    .padding_across = slice.padding[1],
                    .source = backend::operand_of<apart::operand>(source, from),
                },
                {
                    static_cast<std::uint32_t>(backend::parts(channels, apart::local_size.width)),
                    static_cast<std::uint32_t>(backend::parts(laid_out, apart::local_size.height)),
                    1,
                },
                {&source, 1}, written);
        }

        auto from_points(backend::recorder& recorder, const backend::tensor& source,
                         const backend::slice& slice, const backend::finish& finish,
                         const backend::tensor& result) -> backend::recorded {
            const auto& [seen, bias, tail, adds] = finish;
            const auto joined = backend::operands_of(tail, source, result.dtype);
            if (!joined) {
                return std::unexpected(joined.error());
            }

            const auto& [factor, addend, function, leak] = *joined;
            const auto constants = together::specializations{
                .tile = slice.side,
                .chosen = std::to_underlying(slice.transform),
                .adds = adds,
                .biased = bias.has_value(),
                .has_factor = tail.factor.has_value(),
                .has_addend = tail.addend.has_value(),
                .function = std::to_underlying(function),
                .keeps_zeros = seen.has_value(),
            };
            const auto channels = source.extents[2];
            const auto shift = bias.value_or(source);
            const auto marks = seen.value_or(source);
            const auto bound_shift = recorder.bind(shift);
            const auto bound_factor = recorder.bind(factor);
            const auto bound_addend = recorder.bind(addend);

            return recorder.run(
                {
                    .kernel = "winograd_together",
                    .variant = std::to_underlying(source.extents[1] == slice.count
                                                      ? together::variant::float32
                                                      : together::variant::float32_in_sixteens),
                    .constants = constants.values(),
                },
                together::arrays{
                    .source = recorder.bind(source).range,
                    .bias = bound_shift.range,
                    .scales = bound_factor.range,
                    .addend = bound_addend.range,
                    .seen = recorder.bind(marks).range,
                    .result = recorder.bind(result).range,
                },
                together::constants{
                    .planes =
                        static_cast<std::uint32_t>(result.storage.strides[0] / result.storage.strides[1]),
                    .channels = static_cast<std::uint32_t>(channels),
                    .words = seen ? static_cast<std::uint32_t>(seen->extents[1]) : 0U,
                    .tiles = static_cast<std::uint32_t>(slice.count),
                    .first = static_cast<std::uint32_t>(slice.first),
                    .down = static_cast<std::uint32_t>(slice.down),
                    .across = static_cast<std::uint32_t>(slice.across),
                    .height = static_cast<std::uint32_t>(result.extents[2]),
                    .width = static_cast<std::uint32_t>(result.extents[3]),
                    .bias = bound_shift.offset,
                    .bias_stride = static_cast<std::uint32_t>(shift.storage.strides[0]),
                    .factor = bound_factor.offset,
                    .factor_stride = backend::strides_of(factor)[1],
                    .addend = backend::operand_of<together::operand>(addend, bound_addend),
                    .leak = static_cast<float>(leak),
                },
                {
                    static_cast<std::uint32_t>(backend::parts(channels, together::local_size.width)),
                    static_cast<std::uint32_t>(backend::parts(slice.count, together::local_size.height)),
                    1,
                },
                std::array{source, shift, factor, addend, marks}, result);
        }

        auto size_of(std::uint64_t points, std::uint64_t rows, std::uint64_t inner,
                     std::uint64_t columns) noexcept -> backend::product_size {
            return {
                .layers = {.left = points, .right = points, .result = points},
                .rows = rows,
                .columns = columns,
                .inner = inner,
            };
        }

        template <typename SizeType>
        auto count_with_filling(const backend::facts& facts, std::uint64_t count, const SizeType& size_with)
            -> std::uint64_t {
            const auto together = backend::rounded_up(count, tiles_held_together);
            const auto choice = backend::choose_for_stacks(facts, size_with(together), false);

            return choice.path == ml::path::hardware ? together : count;
        }

        template <std::size_t count>
        auto arrays_of(backend::recorder& recorder, const std::array<backend::extents, count>& wanted)
            -> std::expected<std::array<backend::tensor, count>, rei::error> {
            auto made = std::array<backend::tensor, count>{};
            for (const auto& [array, extents] : std::views::zip(made, wanted)) {
                auto lent = recorder.scratch(ml::dtype::float32, extents);
                if (!lent) {
                    return std::unexpected(std::move(lent).error());
                }
                array = std::move(*lent);
            }

            return made;
        }

        auto marks_of(backend::recorder& recorder, const backend::tiles& tiles, const backend::share& share,
                      std::uint64_t read) -> std::expected<std::optional<backend::tensor>, rei::error> {
            if (tiles.side != large_tile) {
                return std::nullopt;
            }

            return recorder.scratch(ml::dtype::uint32,
                                    {share.tiles, backend::parts(read, apart::local_size.width)});
        }

        auto finish_of(std::span<const backend::tensor> inputs, const backend::tail& tail,
                       const std::optional<backend::tensor>& seen, std::uint64_t first, std::uint64_t count)
            -> backend::finish {
            const auto part_of_the_channels = [&](const backend::tensor& whole) -> backend::tensor {
                return part_of(whole, 1, first, count);
            };

            return {
                .seen = seen,
                .bias =
                    inputs.size() == 3 ? std::optional{part_of(inputs[2], 0, first, count)} : std::nullopt,
                .tail =
                    {
                        .factor = tail.factor.transform(part_of_the_channels),
                        .addend = tail.addend.transform(part_of_the_channels),
                        .function = tail.function,
                    },
            };
        }

        auto share_of_a_convolution(const backend::tiles& tiles, std::uint64_t read, std::uint64_t made,
                                    std::uint64_t largest_buffer) noexcept -> backend::share {
            const auto in_blocks = share_in_blocks(tiles, read, made);
            const auto slices = backend::parts(tiles.count, in_blocks.tiles);
            const auto bytes = tiles.points * read * made * sizeof(float);
            const auto keeps_all_weights = slices > 1 && bytes < slices * bytes_of_the_cache &&
                                           bytes <= std::min(most_bytes_of_the_weights, largest_buffer);

            return keeps_all_weights ? share_of(tiles, read, made) : in_blocks;
        }

        auto convolve(backend::recorder& recorder, const nodes::convolve& node, std::uint32_t side,
                      std::span<const backend::tensor> inputs, const backend::tail& tail,
                      const backend::tensor& result) -> backend::recorded {
            const auto& value = inputs[0];
            const auto read = value.extents[1];
            const auto made = result.extents[1];
            const auto tiles = tiles_over(result.extents, side);
            const auto share = share_of_a_convolution(tiles, read, made, recorder.facts().largest_buffer);
            const auto with_filling = [&](std::uint64_t count) -> std::uint64_t {
                return count_with_filling(recorder.facts(), count,
                                          [&](std::uint64_t rows) -> backend::product_size {
                                              return size_of(tiles.points, rows, read, share.channels);
                                          });
            };
            const auto laid_out = with_filling(share.tiles);

            const auto arrays =
                arrays_of(recorder, std::array{
                                        backend::extents{tiles.points, read, share.channels},
                                        backend::extents{tiles.points, laid_out, read},
                                        backend::extents{tiles.points, laid_out, share.channels},
                                    });
            if (!arrays) {
                return std::unexpected(arrays.error());
            }

            const auto& [weights, pictures, sums] = *arrays;
            const auto seen = marks_of(recorder, tiles, share, read);
            if (!seen) {
                return std::unexpected(seen.error());
            }

            const auto is_reversed = node.target == nodes::role::first;
            auto padding = node.options.padding;
            auto weight = inputs[1];
            if (is_reversed) {
                padding = {widest_padding - padding[0], widest_padding - padding[1]};
            } else {
                std::swap(weight.extents[0], weight.extents[1]);
                std::swap(weight.storage.strides[0], weight.storage.strides[1]);
            }

            const auto adds_in_parts = read > recorder.facts().rules.most_channels_of_a_plain_sum;
            for (auto first = std::uint64_t{0}; first < tiles.count; first += share.tiles) {
                auto slice = slice_over(tiles, first, share.tiles, padding);
                slice.stride = node.options.stride;
                const auto rows = with_filling(slice.count);
                const auto picture = cut_to(pictures, rows, read);
                if (auto taken = to_points(recorder, value, slice, *seen, picture); !taken) {
                    return taken;
                }

                for (auto begin = std::uint64_t{0}; begin < made; begin += share.channels) {
                    const auto channels = std::min(share.channels, made - begin);
                    const auto taps = cut_to(weights, read, channels);
                    const auto sum = cut_to(sums, rows, channels);
                    if (first == 0 || share.channels < made) {
                        const auto taken = to_points(recorder, part_of(weight, 1, begin, channels),
                                                     {
                                                         .transform = transform::weights,
                                                         .side = side,
                                                         .count = read,
                                                         .reversed = is_reversed,
                                                     },
                                                     std::nullopt, taps);
                        if (!taken) {
                            return taken;
                        }
                    }

                    const auto finish = finish_of(inputs, tail, *seen, begin, channels);
                    const auto done =
                        backend::multiply_stacks(recorder, std::array{picture, taps}, adds_in_parts, sum)
                            .and_then([&] -> backend::recorded {
                                return from_points(recorder, sum, over_results(slice), finish,
                                                   part_of(result, 1, begin, channels));
                            });
                    if (!done) {
                        return done;
                    }
                }
            }

            return {};
        }

        auto correlate(backend::recorder& recorder, const nodes::convolve& node, std::uint32_t side,
                       std::span<const backend::tensor> inputs, const backend::tensor& result)
            -> backend::recorded {
            const auto& slope = inputs[0];
            const auto& value = inputs[1];
            const auto made = result.extents[0];
            const auto read = result.extents[1];
            const auto tiles = tiles_over(spread_by(slope.extents, node.options.stride), side);
            const auto share = share_in_blocks(tiles, read, made);
            const auto with_filling = [&](std::uint64_t count) -> std::uint64_t {
                return count_with_filling(recorder.facts(), count,
                                          [&](std::uint64_t inner) -> backend::product_size {
                                              return size_of(tiles.points, share.channels, inner, read);
                                          });
            };
            const auto laid_out = with_filling(share.tiles);

            const auto arrays =
                arrays_of(recorder, std::array{
                                        backend::extents{tiles.points, share.channels, read},
                                        backend::extents{tiles.points, laid_out, read},
                                        backend::extents{tiles.points, laid_out, share.channels},
                                    });
            if (!arrays) {
                return std::unexpected(arrays.error());
            }

            const auto& [sums, pictures, slopes] = *arrays;
            constexpr auto adds_in_parts = true;
            for (auto first = std::uint64_t{0}; first < tiles.count; first += share.tiles) {
                const auto slice = slice_over(tiles, first, share.tiles, node.options.padding);
                auto over_slopes = over_results(slice);
                over_slopes.stride = node.options.stride;
                const auto inner = with_filling(slice.count);
                const auto picture = cut_to(pictures, inner, read);
                if (auto taken = to_points(recorder, value, slice, std::nullopt, picture); !taken) {
                    return taken;
                }

                for (auto begin = std::uint64_t{0}; begin < made; begin += share.channels) {
                    const auto channels = std::min(share.channels, made - begin);
                    const auto other = cut_to(slopes, inner, channels);
                    const auto sum = cut_to(sums, channels, read);
                    const auto done =
                        to_points(recorder, part_of(slope, 1, begin, channels), over_slopes, std::nullopt,
                                  other)
                            .and_then([&] -> backend::recorded {
                                return backend::multiply_stacks(recorder,
                                                                std::array{backend::turned(other), picture},
                                                                adds_in_parts, sum);
                            })
                            .and_then([&] -> backend::recorded {
                                return from_points(recorder, sum,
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

        auto weight_of(const nodes::convolve& node, const ml::array& array)
            -> std::span<const std::uint64_t> {
            return node.target == nodes::role::second
                       ? array.shape().extents()
                       : ml::detail::operation::of(array).inputs()[1].shape().extents();
        }

        auto pictures_of(const nodes::convolve& node, const ml::array& array) -> backend::pictures {
            const auto inputs = ml::detail::operation::of(array).inputs();
            const auto first = spread_by(inputs[0].shape().extents(), node.options.stride);
            const auto& other = node.target == nodes::role::second ? inputs[1] : array;
            const auto second = spread_by(other.shape().extents(), {1, 1});

            return node.target == nodes::role::second ? pictures{.read = second, .made = first}
                                                      : pictures{.read = first, .made = second};
        }
    } // namespace

    auto winograd_candidate(const backend::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::optional<backend::candidate> {
        const auto& [stride, padding, dilation, groups, narrow] = node.options;
        const auto weight = weight_of(node, array);
        const auto [fewer, more] = std::minmax(weight[0], weight[1]);
        const auto takes_floats =
            array.dtype() == ml::dtype::float32 &&
            ml::detail::operation::of(array).inputs()[0].dtype() == ml::dtype::float32 &&
            (!narrow || *narrow == ml::dtype::float16 || *narrow == ml::dtype::bfloat16);
        const auto widest_stride =
            narrow || node.target == nodes::role::result ? 1U : widest_stride_of_a_slope;
        if (!takes_floats || groups != 1 || std::ranges::max(stride) > widest_stride ||
            dilation != std::array{1U, 1U} || weight[2] != 3 || weight[3] != 3 ||
            std::ranges::max(padding) > widest_padding ||
            fewer < (narrow ? facts.rules.fewest_channels_of_winograd_beside_matrices
                            : facts.rules.fewest_channels_of_winograd) ||
            facts.prefer == ml::preference::accuracy || more > most_channels_of_a_sum) {
            return std::nullopt;
        }

        const auto [read, made] = pictures_of(node, array);
        const auto is_small = std::min({read[2], read[3], made[2], made[3]}) <= small_tile ||
                              (more >= many_channels && made[2] * made[3] <= most_pixels_of_many_channels);
        const auto side = is_small ? small_tile : large_tile;

        return backend::candidate{
            .choice =
                {
                    .kernel = "winograd",
                    .path = narrow ? ml::path::converted : ml::path::generic,
                    .variant = side,
                },
            .is_exact = side == small_tile,
        };
    }

    auto standing_of_winograd(const backend::facts& facts, const nodes::convolve& node,
                              const ml::array& array) -> backend::standing {
        const auto weight = weight_of(node, array);
        const auto made = pictures_of(node, array).made;
        const auto pixels = made[2] * made[3];
        const auto is_slope = node.target == nodes::role::second;
        if (!is_slope && made[1] >= many_channels_made && pixels * channels_for_a_pixel < made[1]) {
            return backend::standing::last;
        }
        if (node.options.multiply_in) {
            const auto most = is_slope ? most_pixels_of_a_slope_beside_matrices : most_pixels_beside_matrices;
            return pixels <= most ? backend::standing::first : backend::standing::before_plain;
        }

        const auto kind = backend::convolution_kind{
            .target = node.target,
            .stride = std::ranges::max(node.options.stride),
        };
        const auto where_it_pays = std::ranges::contains(facts.rules.winograd_before_tiles, kind)
                                       ? backend::standing::first
                                       : backend::standing::before_plain;
        if (kind.stride > 1) {
            const auto makes_enough = made[1] >= enough_channels_made && weight[1] >= enough_channels;
            return makes_enough || !is_slope ? where_it_pays : backend::standing::last;
        }

        const auto [fewer, more] = std::minmax(weight[0], weight[1]);
        const auto pays = is_slope || fewer >= enough_channels || more >= enough_channels_beside_few ||
                          pixels <= most_pixels_of_few_channels;
        return pays ? where_it_pays : backend::standing::last;
    }

    auto winograd_keeps_whole_numbers(const nodes::convolve& node, const ml::array& array) -> bool {
        return node.target != nodes::role::second ||
               tiles_over(pictures_of(node, array).made, large_tile).count <= most_tiles_of_a_whole_number;
    }

    auto record_winograd(backend::recorder& recorder, const nodes::convolve& node,
                         const backend::choice& choice, std::span<const backend::tensor> inputs,
                         const backend::tail& tail, const backend::tensor& result) -> backend::recorded {
        return node.target == nodes::role::second
                   ? correlate(recorder, node, choice.variant, inputs, result)
                   : convolve(recorder, node, choice.variant, inputs, tail, result);
    }
} // namespace rei::ml::backend
