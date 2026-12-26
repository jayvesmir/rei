#pragma once

#include <expected>
#include <initializer_list>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/parameters.hpp"

namespace rei::ml::detail {
    struct flat_step {
        ml::array weights;
        ml::array slopes;
    };

    [[nodiscard]] auto shared_by_two(std::span<const ml::parameters::entry> entries)
        -> std::optional<std::string>;
    [[nodiscard]] auto flat_zeros(const ml::parameters& parameters, std::source_location location)
        -> ml::array;
    [[nodiscard]] auto flat_step_of(std::string_view name, const ml::parameters& parameters,
                                    std::span<const ml::array> slopes,
                                    std::initializer_list<ml::array> averages, std::source_location location)
        -> std::expected<detail::flat_step, ml::array>;
    [[nodiscard]] auto hand_out(const ml::parameters& parameters, const ml::array& changed,
                                std::vector<ml::array> averages, std::source_location location)
        -> std::vector<ml::array>;
} // namespace rei::ml::detail
