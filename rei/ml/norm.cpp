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
#include "rei/ml/detail/composition.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    namespace {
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

            const auto computed_in = detail::widened(value, location).dtype();
            if (detail::widened(mean, location).dtype() != computed_in ||
                detail::widened(variance, location).dtype() != computed_in) {
                return refuse("the element types differ, convert one of them");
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

            const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
            auto result = normalized(detail::widened(value, location), along(weight, place, rank, location));
            if (bias) {
                result = here(result) + here(along(*bias, place, rank, location));
            }

            return ml::convert(result, value.dtype(), location);
        }

        struct measured_batch {
            ml::array centered;
            ml::array deviation;
            ml::batch_statistics statistics;
        };

        auto measured(const ml::array& value, const ml::batch_statistics& statistics,
                      const ml::batch_options& options, std::source_location location) -> measured_batch {
            const auto refused = [&](const ml::array& reason) -> measured_batch {
                return {.centered = reason, .deviation = reason, .statistics = statistics};
            };
            if (const auto reason = refused_statistics("normalize_batch", value, statistics, location)) {
                return refused(*reason);
            }

            const auto channels = value.shape().extents()[1];
            const auto count = static_cast<double>(*value.shape().elements() / channels);
            if (count < 2) {
                return refused(detail::refused("normalize_batch", {value}, ml::error_code::invalid_argument,
                                               "one value a channel has no variance", location));
            }

            const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
            auto axes = ml::axes{0};
            axes.append_range(std::views::iota(2, static_cast<std::int32_t>(value.shape().extents().size())));
            const auto wide = detail::widened(value, location);
            const auto mean = ml::mean(wide, axes, location);
            const auto centered = here(wide) - here(mean);
            const auto variance = ml::mean(here(centered) * here(centered), axes, location);
            const auto moved = [&](const ml::array& kept, const ml::array& found,
                                   double factor) -> ml::array {
                const auto share = options.momentum * factor;
                const auto fresh =
                    here(ml::reshape(ml::detach(found, location), {channels}, location)) * share;
                const auto old = here(detail::widened(ml::detach(kept, location), location));

                return ml::convert(here(old * (1 - options.momentum)) + here(fresh), kept.dtype(), location);
            };

            return {
                .centered = centered,
                .deviation = ml::sqrt(here(variance) + options.epsilon, location),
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

        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        const auto wide = detail::widened(value, location);
        const auto mean = ml::mean(wide, axes, location);
        if (mean.error()) {
            return detail::refused("normalize", {value}, ml::error_code::invalid_argument,
                                   std::format("{} names an axis twice or one it does not have", axes),
                                   location);
        }

        const auto centered = here(here(wide) - here(mean));
        const auto variance = ml::mean(centered * centered, axes, location);

        return ml::convert(centered / here(ml::sqrt(here(variance) + epsilon, location)), value.dtype(),
                           location);
    }

    auto normalize_batch(const ml::array& value, const ml::batch_statistics& statistics,
                         const ml::batch_options& options, std::source_location location)
        -> ml::normalized_batch {
        auto [centered, deviation, moved] = measured(value, statistics, options, location);
        const auto normalized = ml::operand{centered, location} / ml::operand{deviation, location};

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

        return scaled(
            "batch_norm", value, 1, weight, bias, location,
            [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                const auto rank = wide.shape().extents().size();
                const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
                const auto mean = along(ml::detach(statistics.mean, location), 1, rank, location);
                const auto variance = along(ml::detach(statistics.variance, location), 1, rank, location);
                const auto deviation = ml::sqrt(here(variance) + options.epsilon, location);

                return here(here(wide) - here(mean)) * here(here(factor) / here(deviation));
            });
    }

    auto batch_norm::train(const ml::array& value, std::source_location location) -> ml::array {
        const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
        auto moved = statistics;
        auto result = scaled("batch_norm", value, 1, weight, bias, location,
                             [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                                 auto batch = measured(wide, statistics, options, location);
                                 moved = std::move(batch.statistics);

                                 return here(batch.centered) * here(here(factor) / here(batch.deviation));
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

                const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
                const auto channels = extents[1] / groups;
                const auto pixels = *wide.shape().elements() / (extents[0] * extents[1]);
                const auto parted = ml::reshape(wide, {extents[0], groups, channels, pixels}, location);
                const auto centered = here(parted) - here(ml::mean(parted, {2, 3}, location));
                const auto variance = ml::mean(here(centered) * here(centered), {2, 3}, location);
                const auto deviation = ml::sqrt(here(variance) + epsilon, location);
                const auto scale =
                    here(ml::reshape(factor, {groups, channels, 1}, location)) / here(deviation);

                auto of_channels = std::vector<std::uint64_t>(extents.size(), 1);
                std::ranges::copy(extents.first(2), of_channels.begin());
                return here(ml::reshape(centered, wide.shape(), location)) *
                       here(ml::reshape(scale, ml::shape{std::move(of_channels)}, location));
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
                          return ml::operand{ml::normalize(wide, {-1}, epsilon, location), location} *
                                 ml::operand{factor, location};
                      });
    }

    auto layer_norm::parameters() -> ml::parameters {
        return {{"weight", weight}, {"bias", bias}};
    }

    auto rms_norm::make(std::uint64_t width, std::source_location location) -> ml::rms_norm {
        return {.weight = ml::full({width}, 1, ml::dtype::float32, location)};
    }

    auto rms_norm::operator()(const ml::array& value, std::source_location location) const -> ml::array {
        return scaled(
            "rms_norm", value, std::nullopt, weight, std::nullopt, location,
            [&](const ml::array& wide, const ml::array& factor) -> ml::array {
                const auto here = [&](const ml::array& array) -> ml::operand { return {array, location}; };
                const auto power = ml::mean(here(wide) * here(wide), {-1}, location);

                return here(here(wide) / here(ml::sqrt(here(power) + epsilon, location))) * here(factor);
            });
    }

    auto rms_norm::parameters() -> ml::parameters {
        return {{"weight", weight}};
    }
} // namespace rei::ml
