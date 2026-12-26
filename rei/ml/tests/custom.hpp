#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/tests/support.hpp"

namespace rei::ml::tests {
    class custom_kernels : public tests::engines {
      protected:
        static auto path_in(const char* variable) -> std::filesystem::path {
            const auto* const path = std::getenv(variable);
            EXPECT_NE(path, nullptr) << variable << " is set by the test's target";

            return path != nullptr ? path : "";
        }

        static auto divide(ml::kernel kernel, const ml::array& numbers, std::uint32_t divisor)
            -> std::vector<ml::array> {
            const auto count = static_cast<std::uint32_t>(*numbers.shape().elements());
            const auto constants = std::array{count, divisor};
            kernel.groups = {(count + 3) / 4, 1, 1};
            kernel.constants = std::ranges::to<std::vector>(std::as_bytes(std::span{constants}));

            return ml::run(std::move(kernel), {numbers},
                           {
                               {.dtype = ml::dtype::uint32, .shape = numbers.shape()},
                               {.dtype = ml::dtype::uint32, .shape = numbers.shape()},
                               {.dtype = ml::dtype::uint32, .shape = {divisor}, .zeroed = true},
                           });
        }

        auto expect_divided(const std::vector<ml::array>& results, const std::vector<std::uint32_t>& numbers,
                            std::uint32_t divisor) const -> void {
            auto quotients = std::vector<std::uint32_t>{};
            auto remainders = std::vector<std::uint32_t>{};
            auto counts = std::vector<std::uint32_t>(divisor);
            for (const auto number : numbers) {
                quotients.push_back(number / divisor);
                remainders.push_back(number % divisor);
                counts[number % divisor]++;
            }

            ASSERT_EQ(results.size(), 3U);
            EXPECT_EQ(values_of<std::uint32_t>(results[0]), quotients);
            EXPECT_EQ(values_of<std::uint32_t>(results[1]), remainders);
            EXPECT_EQ(values_of<std::uint32_t>(results[2]), counts);
        }
    };
} // namespace rei::ml::tests
