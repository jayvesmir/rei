#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/bench.hpp"
#include "rei/ml/tests/checks.hpp"

namespace rei::ml::tests {
    class engines : public tests::bench {
      protected:
        auto make_engine(std::initializer_list<tests::without> withheld = {},
                         const tests::engine_options& options = {}) -> void {
            auto chosen = options;
            chosen.overwrite_freed = options.overwrite_freed || std::getenv("ML_OVERWRITE_FREED") != nullptr;
            open(withheld, chosen);
        }

        template <ml::element ValueType>
        static auto values_of(const engine_type& engine, const ml::array& array) -> std::vector<ValueType> {
            const auto tensor = engine.read(array);
            EXPECT_TRUE(tensor) << tensor.error();

            return tensor ? std::ranges::to<std::vector>(*tensor->template values<ValueType>())
                          : std::vector<ValueType>{};
        }

        template <ml::element ValueType>
        [[nodiscard]] auto values_of(const ml::array& array) const -> std::vector<ValueType> {
            return values_of<ValueType>(engine(), array);
        }

        template <typename HostType>
        static auto read(const engine_type& engine, const ml::array& array) -> std::vector<HostType> {
            if constexpr (std::same_as<HostType, double>) {
                const auto tensor = engine.read(array);
                EXPECT_TRUE(tensor) << tensor.error();

                return tensor ? doubles_of(tensor->view()) : std::vector<double>{};
            } else {
                return values_of<HostType>(engine, array);
            }
        }

        template <typename HostType>
        [[nodiscard]] auto read(const ml::array& array) const -> std::vector<HostType> {
            return read<HostType>(engine(), array);
        }

        template <typename HostType>
        [[nodiscard]] auto read_all(std::span<const ml::array> arrays) const
            -> std::vector<std::vector<HostType>> {
            const auto done = engine().evaluate(arrays);
            EXPECT_TRUE(done) << done.error();

            return arrays | std::views::transform([&](const ml::array& array) -> std::vector<HostType> {
                       return read<HostType>(array);
                   }) |
                   std::ranges::to<std::vector>();
        }

        template <typename HostType>
        [[nodiscard]] auto rounded(ml::dtype dtype, const std::vector<HostType>& values) const
            -> std::vector<HostType> {
            return read<HostType>(numbers<HostType>(dtype, {values.size()}, values));
        }

        auto expect_within(ml::dtype dtype, const std::vector<double>& found,
                           const std::vector<double>& exact, double distance) const -> void {
            ASSERT_EQ(found.size(), exact.size());
            ASSERT_FALSE(exact.empty());

            const auto rounded_beside = [&](double moved) -> std::vector<double> {
                return rounded<double>(dtype, exact | std::views::transform([=](double value) -> double {
                                                  return value + moved;
                                              }) | std::ranges::to<std::vector>());
            };
            const auto lowest = rounded_beside(-distance);
            const auto highest = rounded_beside(distance);
            for (auto i = 0uz; i < found.size(); i++) {
                EXPECT_TRUE(found[i] >= lowest[i] && found[i] <= highest[i]) << std::format(
                    "element {} is {} and not from {} to {}", i, found[i], lowest[i], highest[i]);
            }
        }

        [[nodiscard]] auto arithmetic_path(ml::dtype dtype) const -> std::optional<ml::path> {
            if (computes(dtype)) {
                return ml::path::hardware;
            }

            return dtype == ml::dtype::float16 || dtype == ml::dtype::bfloat16
                       ? std::optional{ml::path::generic}
                       : std::nullopt;
        }

        static auto product_step_of(const engine_type& engine, const ml::array& array) -> ml::engine_step {
            const auto steps = engine.explain({array});
            EXPECT_TRUE(steps) << steps.error();
            for (const auto& step : steps.value_or(std::vector<ml::engine_step>{})) {
                if (step.operation == "matmul" || step.operation == "convolve") {
                    return step;
                }
            }

            ADD_FAILURE() << "no step is a product or a convolution";
            return {};
        }
    };

    class engines_apart : public tests::engines {
      private:
        std::optional<bench::engine_type> m_apart;

      protected:
        auto TearDown() -> void override {
            m_apart.reset();
            engines::TearDown();
        }

        auto make_engines(std::initializer_list<tests::without> withheld = {},
                          const tests::engine_options& options = {}) -> void {
            m_apart.reset();
            make_engine(withheld, options);
            if (!ready()) {
                return;
            }

            auto unfused = options;
            unfused.fuse = false;
            m_apart = another_engine(unfused);
        }

        [[nodiscard]] auto apart() const -> const engine_type& { return *m_apart; }

        static auto steps_of(const engine_type& engine, const ml::array& array) -> std::vector<std::string> {
            const auto steps = engine.explain({array});
            EXPECT_TRUE(steps) << steps.error();

            auto found = std::vector<std::string>{};
            for (const auto& step : steps.value_or(std::vector<ml::engine_step>{})) {
                auto& name = found.emplace_back(step.operation);
                for (const auto fused : step.fused) {
                    name += std::format(" {}", fused);
                }
            }

            return found;
        }

        auto expect_as_apart(const ml::array& array, const ml::array& computed_apart) const -> void {
            const auto found = read<double>(array);
            const auto expected = read<double>(apart(), computed_apart);
            ASSERT_EQ(found.size(), expected.size());

            const auto wrong = std::ranges::mismatch(found, expected, [](double left, double right) -> bool {
                return std::bit_cast<std::uint64_t>(left) == std::bit_cast<std::uint64_t>(right) ||
                       (std::isnan(left) && std::isnan(right));
            });
            EXPECT_TRUE(wrong.in1 == found.end()) << std::format(
                "element {} is {:a} and not {:a}", wrong.in1 - found.begin(), *wrong.in1, *wrong.in2);
        }
    };
} // namespace rei::ml::tests
