#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/tensor.hpp"

#include "hwy/targets.h"

namespace ml = rei::ml;
namespace cpu = rei::ml::backend::cpu;

namespace {
    auto converted(ml::dtype from, std::span<const std::byte> bytes, ml::dtype target) -> ml::tensor {
        const auto count = bytes.size() * 8 / ml::bits(from);
        return *ml::convert(*ml::tensor_view::make(from, {count}, bytes), target);
    }

    auto values_around(std::span<const float> steps) -> std::vector<float> {
        auto values = std::vector<float>{};
        for (const auto step : steps) {
            for (const auto lower : {step, std::nextafter(step, 0.0F)}) {
                values.push_back(lower);
                values.push_back(-lower);
            }
        }

        return values;
    }

    class ml_cpu_blocks : public cpu::tests::every_unit {};

    TEST_F(ml_cpu_blocks, sixteen_bit_floats_round_once_to_nearest_even_on_every_unit) {
        constexpr auto infinity = std::numeric_limits<float>::infinity();
        constexpr auto one_less_than_vectors = 65535uz;

        auto patterns = std::vector<std::uint16_t>(one_less_than_vectors);
        std::ranges::iota(patterns, std::uint16_t{0});

        for (const auto target : hwy::SupportedAndGeneratedTargets()) {
            hwy::SetSupportedTargetsForTest(target);
            SCOPED_TRACE(cpu::vector_unit());
            std::cout << std::format("16-bit floats on {}\n", cpu::vector_unit());

            for (const auto& [dtype, no_number] : {
                     std::pair{ml::dtype::float16, std::uint16_t{0x7E00}},
                     std::pair{ml::dtype::bfloat16, std::uint16_t{0x7FC0}},
                 }) {
                SCOPED_TRACE(ml::to_string(dtype));

                const auto exact = converted(dtype, std::as_bytes(std::span{patterns}), ml::dtype::float32);
                const auto expected = *exact.values<float>();
                auto wide = std::vector<float>(patterns.size());
                cpu::widen(dtype, patterns, wide);
                for (auto i = 0uz; i < wide.size(); i++) {
                    ASSERT_TRUE(std::isnan(expected[i]) ? std::isnan(wide[i])
                                                        : std::bit_cast<std::uint32_t>(wide[i]) ==
                                                              std::bit_cast<std::uint32_t>(expected[i]))
                        << std::format("{:#x} becomes {} and not {}", patterns[i], wide[i], expected[i]);
                }

                auto between = std::vector<float>{0.0F, infinity, std::numeric_limits<float>::max()};
                for (auto i = 0uz; i + 1 < wide.size() && wide[i] < infinity; i++) {
                    const auto next =
                        std::isinf(wide[i + 1]) ? wide[i] + (wide[i] - wide[i - 1]) : wide[i + 1];
                    between.push_back(wide[i]);
                    between.push_back(wide[i] + ((next - wide[i]) / 2));
                }
                auto values = values_around(between);
                values.push_back(std::numeric_limits<float>::quiet_NaN());
                values.push_back(-std::numeric_limits<float>::quiet_NaN());

                const auto rounded = converted(ml::dtype::float32, std::as_bytes(std::span{values}), dtype);
                const auto wanted = *rounded.values<std::uint16_t>();
                auto found = std::vector<std::uint16_t>(values.size());
                cpu::narrow(dtype, values, found);
                for (auto i = 0uz; i < found.size(); i++) {
                    ASSERT_EQ(found[i], std::isnan(values[i]) ? no_number : wanted[i])
                        << std::format("{:a}", values[i]);
                }
            }
        }
    }
} // namespace
