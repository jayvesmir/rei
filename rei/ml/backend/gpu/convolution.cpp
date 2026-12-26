#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/convolution.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/convolve.hpp"
#include "rei/ml/backend/gpu/kernels/correlate.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/gpu/unfold.hpp"
#include "rei/ml/backend/gpu/winograd.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        namespace plain = kernels::convolve;
        namespace summed = kernels::correlate;

        auto exponent_of_the_top(ml::dtype dtype) noexcept -> std::optional<std::uint32_t> {
            switch (dtype) {
            case ml::dtype::float16:
            case ml::dtype::float8_e5m2:
                return 127 + 14;
            case ml::dtype::float8_e4m3:
                return 127 + 7;
            case ml::dtype::int8:
                return 127 + 6;
            default:
                return std::nullopt;
            }
        }

        auto narrow_operands(backend::recorder& recorder, std::span<backend::tensor> operands,
                             ml::dtype dtype, ml::path path) -> std::expected<backend::scaling, rei::error> {
            auto scaling = backend::scaling{};
            if (const auto top = exponent_of_the_top(dtype)) {
                auto exponents = backend::largest_exponents(recorder, operands);
                if (!exponents) {
                    return std::unexpected(std::move(exponents).error());
                }
                scaling = {
                    .exponents = std::move(*exponents),
                    .top = *top,
                    .way = backend::way::back,
                    .hides_nan = dtype == ml::dtype::int8,
                };
            }

            const auto convert_to = [&](ml::dtype target, backend::way way) -> backend::recorded {
                for (auto i = 0uz; i < operands.size(); i++) {
                    auto own = backend::scaling{};
                    if (!scaling.exponents.empty()) {
                        own = {.exponents = {scaling.exponents[i]}, .top = scaling.top, .way = way};
                    }
                    auto held = backend::converted(recorder, operands[i], target, own);
                    if (!held) {
                        return std::unexpected(std::move(held).error());
                    }
                    operands[i] = std::move(*held);
                }

                return {};
            };
            if (auto recorded = convert_to(dtype, backend::way::up); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
            if (path == ml::path::hardware) {
                return scaling;
            }

            return convert_to(ml::dtype::float32, backend::way::back).transform([&] -> backend::scaling {
                scaling.way = backend::way::none;
                return std::move(scaling);
            });
        }
    } // namespace

    auto axes_of(const nodes::convolve& node, std::span<const std::uint64_t> weight,
                 std::span<const std::uint64_t> made) -> std::array<backend::convolved_axis, 2> {
        const auto& [stride, padding, dilation, groups, narrow] = node.options;
        const auto is_transposed = node.target == nodes::role::first;
        const auto axis_of = [&](std::size_t place) -> backend::convolved_axis {
            const auto extent = made[place + 2];
            return {
                .stride = stride[place],
                .padding = padding[place],
                .dilation = dilation[place],
                .taps = static_cast<std::uint32_t>(weight[place + 2]),
                .apart = is_transposed ? stride[place] / std::gcd(stride[place], dilation[place]) : 1,
                .phases = is_transposed
                              ? static_cast<std::uint32_t>(std::min<std::uint64_t>(stride[place], extent))
                              : 1,
                .pixels = is_transposed ? backend::parts(extent, stride[place]) : extent,
            };
        };

        return {axis_of(0), axis_of(1)};
    }

    auto largest_part(std::uint64_t whole, std::uint32_t most) noexcept -> std::uint32_t {
        auto part = most;
        while (whole % part != 0) {
            part--;
        }

        return part;
    }

    auto evenly(std::uint64_t whole, std::uint64_t most) noexcept -> std::uint64_t {
        return backend::parts(whole, backend::parts(whole, most));
    }

    auto packed(backend::recorder& recorder, const backend::tensor& source)
        -> std::expected<backend::tensor, rei::error> {
        if (backend::contiguous(source)) {
            return source;
        }

        return backend::copied(recorder, source, source.extents);
    }

    auto candidates(const backend::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> std::vector<backend::candidate> {
        const auto is_slope = node.target == nodes::role::second;
        const auto dtype = node.options.multiply_in ? ml::dtype::float32 : array.dtype();
        const auto is_converted =
            node.options.multiply_in || ml::detail::operation::of(array).inputs()[0].dtype() != dtype;

        auto found = is_slope ? backend::slope_candidates(facts, node, array)
                              : backend::tiled_candidates(facts, node, array);
        if (const auto path = backend::arithmetic(facts, dtype)) {
            const auto taken =
                is_converted || *path == ml::path::converted ? ml::path::converted : ml::path::generic;
            found.push_back({
                .choice =
                    {
                        .kernel = is_slope ? "correlate" : "convolve",
                        .path = taken,
                        .variant =
                            is_slope ? std::to_underlying(backend::variant_of<summed::variant>(dtype, taken))
                                     : std::to_underlying(backend::variant_of<plain::variant>(dtype, taken)),
                        .adds_in_parts = facts.prefer == ml::preference::accuracy,
                    },
            });

            const auto keeps_digits =
                facts.prefer == ml::preference::accuracy && !is_converted && dtype == ml::dtype::float32;
            const auto& front = found.front().choice;
            const auto wastes_tiles =
                !is_slope && front.path == ml::path::hardware &&
                !backend::pays_on_tiles(backend::convolution_tiling_of(facts, front), node, array);
            if (keeps_digits || wastes_tiles) {
                std::ranges::rotate(found, std::prev(found.end()));
            }
        }
        if (const auto unfolded = backend::unfold_candidate(facts, node, array)) {
            found.insert(found.begin(), *unfolded);
        }
        if (const auto transformed = backend::winograd_candidate(facts, node, array)) {
            const auto standing = backend::standing_of_winograd(facts, node, array);
            auto place = found.end();
            if (standing == backend::standing::first) {
                place = found.begin();
            } else if (standing == backend::standing::before_plain) {
                place = std::ranges::find_if(found, [](const backend::candidate& each) -> bool {
                    return each.choice.path != ml::path::hardware;
                });
            }
            found.insert(place, *transformed);
        }

        return found;
    }

    auto describe(const backend::facts& facts, const nodes::convolve& node, const backend::choice& choice)
        -> std::string {
        if (choice.kernel == "winograd") {
            return std::format("tiles of {} by Winograd", choice.variant);
        }
        if (choice.kernel == "unfold") {
            return "its taps laid out for a product";
        }
        if (choice.path != ml::path::hardware) {
            return "plain";
        }

        if (node.target == nodes::role::second) {
            const auto& tiling = backend::slope_tiling_of(facts, choice);
            return std::format("tiles of {}, {} lanes", tiling.side, *choice.lanes);
        }

        const auto& tiling = backend::convolution_tiling_of(facts, choice);
        return std::format("tiles of {} in {} lines, {} lanes", tiling.side, tiling.lines, *choice.lanes);
    }

    auto operands_of(const backend::tail& tail, const backend::tensor& stand_in, ml::dtype dtype)
        -> std::expected<backend::tail_operands, rei::error> {
        const auto& [factor, addend, function] = tail;
        auto operands = backend::tail_operands{
            .factor = factor.value_or(stand_in),
            .addend = addend.value_or(stand_in),
            .function = backend::rectifier::none,
            .leak = 0,
        };
        if (!function) {
            return operands;
        }

        return backend::rounded_to(dtype, function->parameter)
            .transform([&](double leak) -> backend::tail_operands {
                operands.function = function->function == nodes::function::relu
                                        ? backend::rectifier::relu
                                        : backend::rectifier::leaky_relu;
                operands.leak = leak;

                return operands;
            });
    }

    auto takes_a_tail(const nodes::convolve& node, const backend::choice& choice, const ml::array& array)
        -> bool {
        const auto dtype = array.dtype();
        const auto is_floating = std::ranges::contains(ml::detail::floating_dtypes, dtype);
        const auto is_direct = !node.options.multiply_in ||
                               (dtype == ml::dtype::float32 && (choice.path == ml::path::hardware ||
                                                                node.options.multiply_in != ml::dtype::int8));

        return is_floating && is_direct && node.target != nodes::role::second && choice.kernel != "unfold";
    }

    auto choose(const backend::facts& facts, const nodes::convolve& node, const ml::array& array)
        -> backend::chosen {
        const auto narrow = node.options.multiply_in;
        const auto inputs = ml::detail::operation::of(array).inputs();
        const auto is_slope = node.target == nodes::role::second;
        const auto& value = inputs[is_slope ? 1 : 0];
        const auto& large = node.target == nodes::role::first ? array : value;
        for (const auto [extent, padding] :
             std::views::zip(large.shape().extents() | std::views::drop(2), node.options.padding)) {
            if (extent + (2 * std::uint64_t{padding}) > ml::detail::largest_picture) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a picture has at most {} pixels an axis with its padding",
                                ml::detail::largest_picture),
                });
            }
        }

        if (is_slope) {
            const auto small = inputs[0].shape().extents();
            if (small[0] * small[2] * small[3] > largest_int) {
                return std::unexpected(rei::error{
                    ml::error_code::too_large,
                    std::format("a kernel adds {} products at most", largest_int),
                });
            }
        }
        for (const auto written : {array.dtype(), narrow.value_or(array.dtype())}) {
            if (const auto words = backend::check_words(facts, written); !words) {
                return std::unexpected(words.error());
            }
        }

        const auto found = backend::candidates(facts, node, array);
        if (found.empty()) {
            return std::unexpected(
                backend::arithmetic(facts, narrow ? ml::dtype::float32 : array.dtype()).error());
        }

        return backend::pick(facts, array, found);
    }

    auto record(backend::recorder& recorder, const nodes::convolve& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tensor& result) -> backend::recorded {
        return backend::record(recorder, node, choice, inputs, backend::tail{}, result);
    }

    auto record(backend::recorder& recorder, const nodes::convolve& node, const backend::choice& choice,
                std::span<const backend::tensor> inputs, const backend::tail& tail,
                const backend::tensor& result) -> backend::recorded {
        if (choice.kernel == "winograd") {
            return backend::record_winograd(recorder, node, choice, inputs, tail, result);
        }
        if (choice.kernel == "unfold") {
            return backend::record_unfolded(recorder, node, inputs, result);
        }

        const auto narrow = node.options.multiply_in;
        const auto dtype = narrow ? ml::dtype::float32 : result.dtype;
        auto operands = std::ranges::to<std::vector>(inputs);
        if (narrow || choice.path != ml::path::hardware) {
            for (auto& operand : operands) {
                auto held = backend::converted(recorder, operand, dtype);
                if (!held) {
                    return std::unexpected(std::move(held).error());
                }
                operand = std::move(*held);
            }
        }
        if (result.dtype != dtype) {
            return backend::record_in(recorder, dtype, result,
                                      [&](const backend::tensor& held) -> backend::recorded {
                                          return backend::record(recorder, node, choice, operands, held);
                                      });
        }

        auto scaling = backend::scaling{};
        if (narrow) {
            auto taken_up = narrow_operands(recorder, std::span{operands}.first(2), *narrow, *choice.path);
            if (!taken_up) {
                return std::unexpected(std::move(taken_up).error());
            }
            scaling = std::move(*taken_up);
        }

        const auto is_slope = node.target == nodes::role::second;
        if (choice.path != ml::path::hardware) {
            const auto compute = [&](const backend::tensor& sums) -> backend::recorded {
                return is_slope ? backend::correlate_plainly(recorder, node, choice, operands, sums)
                                : backend::convolve_plainly(recorder, node, choice, operands, tail, sums);
            };
            return scaling.hides_nan ? backend::record_in(recorder, dtype, result, compute, scaling)
                                     : compute(result);
        }

        return is_slope ? backend::correlate_in_tiles(recorder, node, choice, operands, scaling, result)
                        : backend::convolve_in_tiles(recorder, node, choice, std::move(operands), scaling,
                                                     tail, result);
    }
} // namespace rei::ml::backend
