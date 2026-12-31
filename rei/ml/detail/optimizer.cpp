#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/optimizer.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::detail {
    auto shared_by_two(std::span<const ml::parameters::entry> entries) -> std::optional<std::string> {
        auto holders =
            std::unordered_map<std::uint64_t, std::reference_wrapper<const ml::parameters::entry>>{};
        for (const auto& entry : entries) {
            const auto [holder, is_new] = holders.try_emplace(operation::id_of(entry.array), entry);
            if (!is_new && &holder->second.get().array.get() != &entry.array.get()) {
                return std::format(
                    "{} and {} are two members that hold one array, as after a copy of a layer; "
                    "make each by itself, or list one member twice to share it",
                    holder->second.get().name, entry.name);
            }
        }

        return std::nullopt;
    }

    auto flat_zeros(const ml::parameters& parameters, std::source_location location) -> ml::array {
        auto count = std::uint64_t{};
        auto dtype = ml::dtype::float32;
        for (const auto& entry : parameters.trained()) {
            const auto& array = entry.array.get();
            if (array.error()) {
                return array;
            }

            count += *array.shape().elements();
            dtype = array.dtype();
        }

        return ml::full({count}, 0, dtype, location);
    }

    auto flattened(std::string_view name, const ml::parameters& parameters, std::span<const ml::array> slopes,
                   std::initializer_list<ml::array> averages, std::source_location location)
        -> std::expected<detail::flat_arrays, ml::array> {
        const auto refuse = [&](ml::error_code code, std::string reason) -> std::unexpected<ml::array> {
            return std::unexpected(operation::failed(rei::error{code, std::move(reason), location}));
        };

        const auto entries = parameters.trained();
        if (slopes.size() != entries.size()) {
            return refuse(ml::error_code::invalid_argument,
                          std::format("{} of {} arrays got {} slopes", name, entries.size(), slopes.size()));
        }

        if (const auto shared = shared_by_two(entries)) {
            return refuse(ml::error_code::invalid_argument, std::format("{}: {}", name, *shared));
        }

        auto old_weights = std::vector<ml::array>{};
        auto new_slopes = std::vector<ml::array>{};
        auto total = std::uint64_t{};
        for (const auto& [entry, slope] : std::views::zip(entries, slopes)) {
            const auto& weight = entry.array.get();
            if (weight.error() || slope.error()) {
                return std::unexpected(weight.error() ? weight : slope);
            }
            if (const auto& first = entries.front(); weight.dtype() != first.array.get().dtype()) {
                return refuse(ml::error_code::shape_mismatch,
                              std::format("{}: {} is {} and {} {}; train the arrays of each element type "
                                          "with a call and a state of their own",
                                          name, first.name, first.array.get().dtype(), entry.name,
                                          weight.dtype()));
            }
            if (slope.shape() != weight.shape()) {
                return refuse(ml::error_code::shape_mismatch,
                              std::format("{}: {} is {} and its slope {}", name, entry.name, weight.shape(),
                                          slope.shape()));
            }

            const auto count = *weight.shape().elements();
            old_weights.push_back(ml::reshape(weight, {count}, location));
            new_slopes.push_back(ml::reshape(slope, {count}, location));
            total += count;
        }

        for (const auto& average : averages) {
            if (average.error()) {
                return std::unexpected(average);
            }
            if (average.shape() != ml::shape{total}) {
                return refuse(ml::error_code::shape_mismatch,
                              std::format("{}: an average is {} and the arrays have {} elements", name,
                                          average.shape(), total));
            }
        }

        return detail::flat_arrays{
            .weights = ml::concatenate(old_weights, 0, location),
            .slopes = ml::concatenate(new_slopes, 0, location),
        };
    }

    auto write_back(const ml::parameters& parameters, const ml::array& weights,
                    std::vector<ml::array> averages, std::source_location location)
        -> std::vector<ml::array> {
        auto result = std::move(averages);
        auto begin = std::uint64_t{};
        for (const auto& entry : parameters.entries()) {
            auto& array = entry.array.get();
            if (entry.kind == ml::parameters::kind::trained) {
                const auto shape = array.shape();
                const auto end = begin + *shape.elements();
                array = ml::reshape(ml::slice(weights, 0, {.begin = begin, .end = end}, location), shape,
                                    location);
                begin = end;
            }
            result.push_back(array);
        }

        return result;
    }
} // namespace rei::ml::detail
