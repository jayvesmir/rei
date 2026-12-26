#include <algorithm>
#include <cstdint>
#include <expected>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/convolution.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/correlate_tiles.hpp"
#include "rei/ml/backend/gpu/matrices.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::backend {
    namespace {
        namespace summed_tiles = kernels::correlate_tiles;

        constexpr auto fewest_subgroups = std::uint64_t{384};
        constexpr auto most_subgroups_of_a_slope = std::uint64_t{2};
        constexpr auto fewest_lines = std::uint64_t{8};
        constexpr auto most_chunks_for_a_full_one = std::uint64_t{4};
        constexpr auto most_outputs_of_a_subgroup = std::uint64_t{4};
        constexpr auto most_tiles_of_a_box = std::uint64_t{16};
        constexpr auto registers_of_sums = std::uint64_t{144};

        struct share {
            std::uint64_t outputs;
            std::uint64_t inputs;
            std::uint64_t rows;
            std::uint64_t columns;
        };

        auto view_of(const backend::tensor& pictures, const backend::binding& bound) -> summed_tiles::view {
            const auto& strides = pictures.storage.strides;

            return {
                .offset = bound.offset,
                .picture = static_cast<std::uint32_t>(strides[0]),
                .channel = static_cast<std::uint32_t>(strides[1]),
                .row = static_cast<std::uint32_t>(strides[2]),
            };
        }

        auto share_of(std::span<const std::uint64_t> weight, std::uint32_t side, std::uint32_t lanes)
            -> backend::share {
            const auto most =
                std::max(registers_of_sums * lanes / (std::uint64_t{side} * side), std::uint64_t{1});
            const auto outputs =
                backend::evenly(backend::parts(weight[0], side), std::min(most, most_outputs_of_a_subgroup));
            const auto tiles = std::min(most / outputs, most_tiles_of_a_box);
            const auto columns = backend::evenly(weight[3], tiles);
            const auto rows = backend::evenly(weight[2], tiles / columns);

            return {
                .outputs = outputs,
                .inputs = backend::evenly(backend::parts(weight[1], side), tiles / columns / rows),
                .rows = rows,
                .columns = columns,
            };
        }

        auto sums_of(std::span<const std::uint64_t> weight, std::uint32_t side, const backend::share& share)
            -> std::vector<std::uint64_t> {
            const auto outputs = share.outputs * side;
            const auto inputs = share.inputs * side;

            return {
                backend::parts(weight[2], share.rows) * share.rows,
                backend::parts(weight[3], share.columns) * share.columns,
                backend::parts(weight[1], inputs) * inputs,
                backend::parts(weight[0], outputs) * outputs,
            };
        }

        auto most_products(ml::dtype dtype) noexcept -> std::uint64_t {
            return dtype == ml::dtype::int8 ? most_products_in_int8 : largest_int;
        }

        struct course {
            std::uint64_t bands_down;
            std::uint64_t bands_across;
            std::uint64_t pieces_in;
            std::uint64_t pieces_out;
            std::uint64_t subgroups;
            std::uint64_t shares;
            std::uint64_t lines;
            std::uint64_t walks;
            std::uint64_t chunks;
        };

        auto course_of(const backend::facts& facts, const backend::slope_tiling& tiling, std::uint32_t lanes,
                       const backend::share& share, std::span<const std::uint64_t> whole,
                       const backend::tensor& small) -> backend::course {
            const auto bands_down = whole[0] / share.rows;
            const auto bands_across = whole[1] / share.columns;
            const auto pieces_in = whole[2] / tiling.side / share.inputs;
            const auto pieces_out = whole[3] / tiling.side / share.outputs;

            const auto of_a_tile = std::uint64_t{tiling.side} * tiling.side * ml::bits(tiling.dtype) / 8;
            const auto box = share.rows * share.columns * share.inputs * of_a_tile;
            const auto subgroups =
                backend::evenly(pieces_out, std::min({
                                                most_subgroups_of_a_slope,
                                                backend::subgroups_within(facts, lanes),
                                                (facts.shared_memory - box) / (share.outputs * of_a_tile),
                                            }));
            const auto shares = bands_down * bands_across * pieces_in * backend::parts(pieces_out, subgroups);

            const auto height = small.extents[2];
            const auto strips = small.extents[0] * backend::parts(small.extents[3], tiling.side);
            const auto wanted = backend::parts(fewest_subgroups, shares * subgroups);
            const auto most = most_products(tiling.dtype) / tiling.side;
            const auto lines = std::min(std::max(backend::parts(height, backend::parts(wanted, strips)),
                                                 std::min(fewest_lines, height)),
                                        most);
            const auto walks = strips * backend::parts(height, lines);

            return {
                .bands_down = bands_down,
                .bands_across = bands_across,
                .pieces_in = pieces_in,
                .pieces_out = pieces_out,
                .subgroups = subgroups,
                .shares = shares,
                .lines = lines,
                .walks = walks,
                .chunks = backend::parts(walks, std::min(backend::parts(walks, wanted), most / lines)),
            };
        }

        auto with_dense_rows(backend::recorder& recorder, std::span<const backend::tensor> pictures)
            -> std::expected<std::vector<backend::tensor>, rei::error> {
            auto dense = std::vector<backend::tensor>{};
            for (const auto& picture : pictures) {
                auto operand = picture.storage.strides[3] == 1
                                   ? std::expected<backend::tensor, rei::error>{picture}
                                   : backend::packed(recorder, picture);
                if (!operand) {
                    return std::unexpected(std::move(operand).error());
                }
                dense.push_back(std::move(*operand));
            }

            return dense;
        }

        auto with_chunks_joined(backend::recorder& recorder, backend::tensor sums,
                                const backend::extents& whole) -> std::expected<backend::tensor, rei::error> {
            if (sums.extents.front() == 1) {
                return sums;
            }

            return recorder.scratch(ml::dtype::float32, whole)
                .and_then([&](backend::tensor joined) -> std::expected<backend::tensor, rei::error> {
                    return backend::add_up(recorder, sums, joined).transform([&] -> backend::tensor {
                        return std::move(joined);
                    });
                });
        }
    } // namespace

    auto slope_candidates(const backend::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::vector<backend::candidate> {
        if (node.options.groups != 1) {
            return {};
        }

        const auto dtype = node.options.multiply_in.value_or(array.dtype());
        const auto small = ml::detail::operation::of(array).inputs()[0].shape().extents();
        const auto weight = array.shape().extents();
        const auto fits = [&](const backend::slope_tiling& tiling, std::uint32_t lanes) -> bool {
            if (tiling.dtype != dtype) {
                return false;
            }

            const auto share = share_of(weight, tiling.side, lanes);
            const auto sums = ml::shape{sums_of(weight, tiling.side, share)}.elements();
            const auto positions = small[0] * small[2] * backend::parts(small[3], tiling.side) * tiling.side;
            const auto chunks = backend::parts(positions * most_chunks_for_a_full_one, most_products(dtype));

            return backend::multiplies(facts, tiling.side, dtype, tiling.sum, ml::dtype::float32) && sums &&
                   *sums <= facts.largest_buffer / sizeof(float) / chunks;
        };

        auto found = std::vector<backend::candidate>{};
        for (const auto& tiling : facts.rules.slopes) {
            for (const auto lanes : backend::lanes_of(facts, tiling.lanes)) {
                if (fits(tiling, lanes)) {
                    found.push_back(backend::tiled_candidate("correlate_tiles", tiling.variant, lanes));
                }
            }
        }

        return found;
    }

    auto slope_tiling_of(const backend::facts& facts, const backend::choice& choice)
        -> const backend::slope_tiling& {
        return *std::ranges::find(facts.rules.slopes, choice.variant, &slope_tiling::variant);
    }

    auto correlate_in_tiles(backend::recorder& recorder, const nodes::convolve& node,
                            const backend::choice& choice, std::span<const backend::tensor> pictures,
                            const backend::scaling& scaling, const backend::tensor& result)
        -> backend::recorded {
        const auto operands = with_dense_rows(recorder, pictures);
        if (!operands) {
            return std::unexpected(operands.error());
        }

        const auto& tiling = backend::slope_tiling_of(recorder.facts(), choice);
        const auto& options = node.options;
        const auto& small = operands->front();
        const auto& large = operands->back();
        const auto share = share_of(result.extents, tiling.side, *choice.lanes);
        const auto whole = std::ranges::to<backend::extents>(sums_of(result.extents, tiling.side, share));
        const auto course = course_of(recorder.facts(), tiling, *choice.lanes, share, whole, small);

        auto extents = whole;
        extents.insert(extents.begin(), course.chunks);
        auto sums = recorder.scratch(ml::dtype::float32, std::move(extents));
        if (!sums) {
            return std::unexpected(std::move(sums).error());
        }

        const auto stride = options.stride[0];
        const auto dilation = options.dilation[0];
        const auto constants = summed_tiles::specializations{
            .lanes = *choice.lanes,
            .subgroups = static_cast<std::uint32_t>(course.subgroups),
            .outputs = static_cast<std::uint32_t>(share.outputs),
            .inputs = static_cast<std::uint32_t>(share.inputs),
            .rows = static_cast<std::uint32_t>(share.rows),
            .columns = static_cast<std::uint32_t>(share.columns),
            .new_rows = static_cast<std::uint32_t>(
                stride % dilation == 0 ? std::min<std::uint64_t>(stride / dilation, share.rows) : share.rows),
            .stride_across = options.stride[1],
        };

        const auto grid = backend::grid_over(recorder.facts(), course.shares, course.chunks);
        const auto from_small = recorder.bind(small);
        const auto from_large = recorder.bind(large);

        const auto recorded = recorder.run(
            {
                .kernel = "correlate_tiles",
                .variant = choice.variant,
                .constants = constants.values(),
                .lanes = choice.lanes,
            },
            summed_tiles::arrays{
                .small = from_small.range,
                .large = from_large.range,
                .result = recorder.bind(*sums).range,
            },
            summed_tiles::constants{
                .row = grid.row,
                .chunks = static_cast<std::uint32_t>(course.chunks),
                .lines = static_cast<std::uint32_t>(course.lines),
                .walks = static_cast<std::uint32_t>(course.walks),
                .parts_out = static_cast<std::uint32_t>(course.pieces_out),
                .parts_in = static_cast<std::uint32_t>(course.pieces_in),
                .bands_down = static_cast<std::uint32_t>(course.bands_down),
                .bands_across = static_cast<std::uint32_t>(course.bands_across),
                .small = extents_of<summed_tiles::extents>(small.extents[1], small),
                .large = extents_of<summed_tiles::extents>(large.extents[1], large),
                .stride_down = stride,
                .padding_down = options.padding[0],
                .padding_across = options.padding[1],
                .dilation_down = dilation,
                .dilation_across = options.dilation[1],
                .from_small = view_of(small, from_small),
                .from_large = view_of(large, from_large),
            },
            grid.groups, *operands, *sums);

        return recorded
            .and_then([&] -> std::expected<backend::tensor, rei::error> {
                return with_chunks_joined(recorder, std::move(*sums), whole);
            })
            .and_then([&](backend::tensor joined) -> backend::recorded {
                const auto of_a_column = whole[2] * whole[3];
                joined.extents = result.extents;
                joined.storage.strides = {1, whole[3], whole[1] * of_a_column, of_a_column};

                return backend::convert(recorder, joined, result, scaling);
            });
    }
} // namespace rei::ml::backend
