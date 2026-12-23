#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <ranges>
#include <source_location>
#include <string_view>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/composition.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/pool.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        auto windows(const ml::array& value, std::int32_t axis, std::uint64_t window, std::uint64_t stride,
                     std::uint64_t count, std::source_location location) -> ml::array {
            auto extents = std::ranges::to<std::vector>(value.shape().extents());
            extents[axis] = count;
            extents.insert(extents.begin() + axis + 1, stride);

            auto parts = std::vector<ml::array>{};
            for (auto begin = std::uint64_t{}; begin < window; begin += stride) {
                const auto run =
                    ml::slice(value, axis, {.begin = begin, .end = begin + (count * stride)}, location);
                parts.push_back(ml::slice(ml::reshape(run, ml::shape{extents}, location), axis + 1,
                                          {.begin = 0, .end = std::min(stride, window - begin)}, location));
            }

            return ml::concatenate(parts, axis + 1, location);
        }

        auto windows(std::string_view name, const ml::array& value, ml::dtype computed_in,
                     const ml::pool_options& options, double beyond, std::source_location location)
            -> ml::array {
            if (const auto refused = detail::refused_unless_floating(name, {value}, location)) {
                return *refused;
            }

            const auto strides = options.stride.value_or(options.window);
            const auto refuse = [&](ml::error_code code, std::string_view reason) -> ml::array {
                return detail::refused(name, {value}, code, reason, location);
            };
            if (value.shape().extents().size() != 4) {
                return refuse(ml::error_code::shape_mismatch, "it takes a batch of pictures, 4 axes");
            }
            if (std::ranges::contains(options.window, 0U) || std::ranges::contains(strides, 0U)) {
                return refuse(
                    ml::error_code::invalid_argument,
                    std::format("windows {} and strides {} have to be 1 or more", options.window, strides));
            }

            auto result = ml::convert(value, computed_in, location);
            for (auto axis = 0uz; axis < strides.size(); axis++) {
                const auto window = std::uint64_t{options.window[axis]};
                const auto stride = std::uint64_t{strides[axis]};
                const auto padding = std::uint64_t{options.padding[axis]};
                const auto extent = value.shape().extents()[axis + 2];
                if (2 * padding > window || extent + (2 * padding) < window) {
                    return refuse(ml::error_code::shape_mismatch,
                                  std::format("windows {} with a padding of {} do not fit it", options.window,
                                              options.padding));
                }

                const auto count = ((extent + (2 * padding) - window) / stride) + 1;
                const auto reached = ((count - 1) * stride) + (((window + stride - 1) / stride) * stride);
                const auto after = std::max(reached, extent + padding) - (extent + padding);
                const auto place = static_cast<std::int32_t>(2 + (2 * axis));
                const auto wide =
                    ml::pad(result, place, {.before = padding, .after = after}, beyond, location);
                result = windows(wide, place, window, stride, count, location);
            }

            return result;
        }

        auto without_windows(const ml::array& folded, std::source_location location) -> ml::array {
            if (folded.error()) {
                return folded;
            }

            const auto extents = folded.shape().extents();
            return ml::reshape(folded, {extents[0], extents[1], extents[2], extents[4]}, location);
        }
    } // namespace

    auto max_pool(const ml::array& value, const ml::pool_options& options, std::source_location location)
        -> ml::array {
        const auto lowest = -std::numeric_limits<double>::infinity();

        return without_windows(
            ml::max(windows("max_pool", value, value.dtype(), options, lowest, location), {3, 5}, location),
            location);
    }

    auto average_pool(const ml::array& value, const ml::pool_options& options, std::source_location location)
        -> ml::array {
        const auto wide = ml::bits(value.dtype()) < 32 ? ml::dtype::float32 : value.dtype();
        const auto averages =
            ml::mean(windows("average_pool", value, wide, options, 0, location), {3, 5}, location);

        return ml::convert(without_windows(averages, location), value.dtype(), location);
    }
} // namespace rei::ml
