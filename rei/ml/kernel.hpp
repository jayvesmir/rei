#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    struct kernel_output {
        ml::dtype dtype;
        ml::shape shape;
        bool zeroed{false};
    };

    using kernel_gradient =
        std::function<auto(std::span<const ml::array> inputs, std::span<const ml::array> outputs,
                           std::span<const ml::array> slopes)
                          ->std::vector<std::optional<ml::array>>>;

    struct kernel {
        std::variant<std::vector<std::uint32_t>, std::string> source;
        std::string entry_point{};
        std::array<std::uint32_t, 3> groups{1, 1, 1};
        std::vector<std::byte> constants{};
        ml::kernel_gradient gradient{};
        std::string name{"kernel"};
    };

    [[nodiscard]] auto run(ml::kernel kernel, std::vector<ml::array> inputs,
                           std::vector<ml::kernel_output> outputs,
                           std::source_location location = std::source_location::current())
        -> std::vector<ml::array>;
} // namespace rei::ml
