#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"

namespace rei::ml {
    using detail::operation;
    namespace nodes = detail::nodes;

    auto run(ml::kernel kernel, std::vector<ml::array> inputs, std::vector<ml::kernel_output> outputs,
             std::source_location location) -> std::vector<ml::array> {
        for (const auto& input : inputs) {
            if (input.error()) {
                return {outputs.size(), input};
            }
        }

        const auto refused = [&](std::string_view reason) -> std::vector<ml::array> {
            return {
                outputs.size(),
                operation::failed(rei::error{
                    ml::error_code::invalid_argument,
                    std::format("{}: {}", kernel.name, reason),
                    location,
                }),
            };
        };
        if (std::visit([](const auto& source) -> bool { return source.empty(); }, kernel.source)) {
            return refused("it has no shader");
        }
        if (std::ranges::contains(kernel.groups, 0U)) {
            return refused(std::format("{} work groups compute nothing", kernel.groups));
        }

        auto results = std::vector<detail::output>{};
        auto zeroed = std::vector<std::size_t>{};
        for (auto& output : outputs) {
            if (output.zeroed) {
                zeroed.push_back(results.size());
            }
            results.push_back({.dtype = output.dtype, .shape = std::move(output.shape)});
        }

        return operation::make(
            nodes::kernel{
                .kernel = std::make_shared<const ml::kernel>(std::move(kernel)),
                .zeroed = std::move(zeroed),
            },
            std::move(inputs), std::move(results), location);
    }
} // namespace rei::ml
