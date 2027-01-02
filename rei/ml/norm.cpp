#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <ranges>
#include <source_location>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/detail/arrays.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
        using detail::located;

        auto along(const ml::array& value, std::size_t axis, std::size_t rank, std::source_location location)
            -> ml::array {
            auto extents = std::vector<std::uint64_t>(rank, 1);
            extents[axis] = value.shape().extents().front();

            return ml::reshape(detail::widened(value, location), ml::shape{std::move(extents)}, location);
        }

        auto refused_statistics(std::string_view name, const ml::array& value,
                                const ml::batch_statistics& statistics, std::source_location location)
            -> std::optional<ml::array> {
            const auto& [mean, variance] = statistics;
            for (const auto& given : {value, mean, variance}) {
                if (auto refused = detail::refused_unless_floating(name, {given}, location)) {
                    return refused;
                }
            }

            const auto refuse = [&](std::string_view reason) -> ml::array {
                return detail::refused(name, {value, mean, variance}, ml::error_code::shape_mismatch, reason,
                                       location);
            };
            const auto extents = value.shape().extents();
            if (extents.size() < 2 || mean.shape() != ml::shape{extents[1]} ||
                variance.shape() != mean.shape()) {
                return refuse("it keeps a mean and a variance for each channel");
            }

            const auto computed_in = detail::widened(value.dtype());
            if (detail::widened(mean.dtype()) != computed_in ||
                detail::widened(variance.dtype()) != computed_in) {
                return refuse(detail::mixed_dtypes);
            }

            return std::nullopt;
        }

        template <typename CallType>
        auto scaled(std::string_view name, const ml::array& value, std::optional<std::size_t> axis,
                    const ml::array& weight, const std::optional<ml::array>& bias,
                    std::source_location location, const CallType& normalized) -> ml::array {
            if (const auto refused =
                    detail::refused_unless_floating(name, {value, weight, bias.value_or(weight)}, location)) {
                return *refused;
            }

            const auto extents = value.shape().extents();
            const auto rank = extents.size();
            const auto place = axis.value_or(rank - 1);
            if (place >= rank || weight.shape() != ml::shape{extents[place]} ||
                (bias && bias->shape() != weight.shape())) {
                return detail::refused(name, {value, weight}, ml::error_code::shape_mismatch,
                                       "it scales and moves each channel by one number", location);
            }

            auto result = normalized(detail::widened(value, location), along(weight, place, rank, location));
            if (bias) {
                result = located{result, location} + along(*bias, place, rank, location);
            }

            return ml::convert(result, value.dtype(), location);
        }

        struct spread {
            ml::array mean;
            located centered;
            located variance;
        };

        auto spread_of(const ml::array& value, const ml::axes& axes, std::source_location location)
            -> spread {
            auto mean = ml::mean(value, axes, ml::reduced_axes::keep, location);
            const auto centered = located{value, location} - mean;

            return {
                .mean = std::move(mean),
                .centered = centered,
                .variance = {ml::mean(centered * centered, axes, ml::reduced_axes::keep, location), location},
            };
        }

        struct measured_batch {
            ml::array centered;
            ml::array deviation;
            ml::batch_statistics statistics;
        };

        auto measured(const ml::array& value, const ml::batch_statistics& statistics,
                      const ml::batch_options& options, std::source_location location) -> measured_batch {
            const auto refuse = [&](const ml::array& reason) -> measured_batch {
                return {.centered = reason, .deviation = reason, .statistics = statistics};
            };
            if (const auto reason = refused_statistics("normalize_batch", value, statistics, location)) {
                return refuse(*reason);
            }

            const auto channels = value.shape().extents()[1];
            const auto count = static_cast<double>(*value.shape().elements() / channels);
            if (count < 2) {
                return refuse(detail::refused("normalize_batch", {value}, ml::error_code::invalid_argument,
                                              "one value a channel has no variance", location));
            }

            auto axes = ml::axes{0};
            axes.append_range(std::views::iota(2, static_cast<std::int32_t>(value.shape().extents().size())));
            const auto [mean, centered, variance] =
                spread_of(detail::widened(value, location), axes, location);
            const auto moved = [&](const ml::array& kept, const ml::array& found,
                                   double factor) -> ml::array {
                const auto fresh =
                    located{ml::reshape(ml::detach(found, location), {channels}, location), location} *
                    (options.momentum * factor);
                const auto old = located{detail::widened(ml::detach(kept, location), location), location};

                return ml::convert((old * (1 - options.momentum)) + fresh, kept.dtype(), location);
            };

            return {
                .centered = centered,
                .deviation = ml::sqrt(variance + options.epsilon, location),
                .statistics =
                    {
                        .mean = moved(statistics.mean, mean, 1),
                        .variance = moved(statistics.variance, variance, count / (count - 1)),
                    },
            };
        }
    } // namespace

    auto normalize(const ml::array& value, const ml::axes& axes, double epsilon,
                   std::source_location location) -> ml::array {
        if (const auto refused = detail::refused_unless_floating("normalize", {value}, location)) {
            return *refused;
        }

        const auto [mean, centered, variance] = spread_of(detail::widened(value, location), axes, location);
        if (mean.error()) {
            return detail::refused("normalize", {value}, ml::error_code::invalid_argument,
                                   std::format("{} names an axis twice or one it does not have", axes),
                                   location);
        }

        return ml::convert(centered / ml::sqrt(variance + epsilon, location), value.dtype(), location);
    }

    auto normalize_batch(const ml::array& value, const ml::batch_statistics& statistics,
                         const ml::batch_options& options, std::source_location location)
        -> ml::normalized_batch {
        auto [centered, deviation, moved] = measured(value, statistics, options, location);
        const auto normalized = located{centered, location} / deviation;

        return {.value = ml::convert(normalized, value.dtype(), location), .statistics = std::move(moved)};
    }

    auto batch_norm::make(std::uint64_t channels, const ml::batch_options& options,
                          std::source_location location) -> ml::batch_norm {
        const auto zeros = ml::full({channels}, 0, ml::dtype::float32, location);
        const auto ones = ml::full({channels}, 1, ml::dtype::float32, location);

        return {
            .weight = ones,
            .bias = zeros,
            .statistics = {.mean = zeros, .variance = ones},
            .options = options,
        };
    }

    auto batch_norm::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        if (const auto refused = refused_statistics("batch_norm", value, statistics, location)) {
            return *refused;
        }

        return scaled("batch_norm", value, 1, weight, bias, location,
                      [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                          const auto rank = wide.shape().extents().size();
                          const auto mean = along(ml::detach(statistics.mean, location), 1, rank, location);
                          const auto variance =
                              along(ml::detach(statistics.variance, location), 1, rank, location);
                          const auto deviation =
                              ml::sqrt(located{variance, location} + options.epsilon, location);

                          return (located{wide, location} - mean) * (located{factor, location} / deviation);
                      });
    }

    auto batch_norm::train(const ml::array& value, std::source_location location) -> ml::array {
        auto moved = statistics;
        auto result = scaled("batch_norm", value, 1, weight, bias, location,
                             [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                                 auto batch = measured(wide, statistics, options, location);
                                 moved = std::move(batch.statistics);

                                 return located{batch.centered, location} *
                                        (located{factor, location} / batch.deviation);
                             });
        statistics = std::move(moved);

        return result;
    }

    auto batch_norm::parameters() -> ml::parameters {
        return {
            {"weight", weight},
            {"bias", bias},
            {"running_mean", statistics.mean, ml::parameters::kind::kept},
            {"running_var", statistics.variance, ml::parameters::kind::kept},
        };
    }

    auto group_norm::make(std::uint64_t channels, std::uint64_t groups, std::source_location location)
        -> ml::group_norm {
        return {
            .weight = ml::full({channels}, 1, ml::dtype::float32, location),
            .bias = ml::full({channels}, 0, ml::dtype::float32, location),
            .groups = groups,
        };
    }

    auto group_norm::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        return scaled(
            "group_norm", value, 1, weight, bias, location,
            [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                const auto extents = wide.shape().extents();
                if (groups == 0 || extents[1] % groups != 0) {
                    return detail::refused("group_norm", {value}, ml::error_code::shape_mismatch,
                                           std::format("its channels do not make {} groups", groups),
                                           location);
                }

                const auto channels = extents[1] / groups;
                const auto pixels = *wide.shape().elements() / (extents[0] * extents[1]);
                const auto parted = ml::reshape(wide, {extents[0], groups, channels, pixels}, location);
                const auto [mean, centered, variance] = spread_of(parted, {2, 3}, location);
                const auto deviation = ml::sqrt(variance + epsilon, location);
                const auto scale =
                    located{ml::reshape(factor, {groups, channels, 1}, location), location} / deviation;

                auto of_channels = std::vector<std::uint64_t>(extents.size(), 1);
                std::ranges::copy(extents.first(2), of_channels.begin());
                return located{ml::reshape(centered, wide.shape(), location), location} *
                       ml::reshape(scale, ml::shape{std::move(of_channels)}, location);
            });
    }

    auto group_norm::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }

    auto layer_norm::make(std::uint64_t width, std::source_location location) -> ml::layer_norm {
        return {
            .weight = ml::full({width}, 1, ml::dtype::float32, location),
            .bias = ml::full({width}, 0, ml::dtype::float32, location),
        };
    }

    auto layer_norm::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        return scaled("layer_norm", value, std::nullopt, weight, bias, location,
                      [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                          return located{ml::normalize(wide, {-1}, epsilon, location), location} * factor;
                      });
    }

    auto layer_norm::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }

    auto rms_norm::make(std::uint64_t width, std::source_location location) -> ml::rms_norm {
        return {.weight = ml::full({width}, 1, ml::dtype::float32, location)};
    }

    auto rms_norm::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        return scaled("rms_norm", value, std::nullopt, weight, std::nullopt, location,
                      [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                          const auto row = located{wide, location};
                          const auto power =
                              located{ml::mean(row * row, {-1}, ml::reduced_axes::keep, location), location};

                          return row / ml::sqrt(power + epsilon, location) * factor;
                      });
    }

    auto rms_norm::parameters() -> ml::parameters {
        return {{"weight", weight}};
    }
} // namespace rei::ml
