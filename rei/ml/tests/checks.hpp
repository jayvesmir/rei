#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    enum class without : std::uint8_t {
        float16,
        float64,
        int8,
        int16,
        matrices,
        float32_sums,
        int64_sums,
    };

    struct engine_options {
        bool narrow_float64{false};
        bool fuse{true};
        ml::preference prefer{ml::preference::speed};
        ml::matrix_units matrices{ml::matrix_units::where_faster};
        std::optional<std::uint64_t> memory_limit{};
        bool overwrite_freed{false};
    };

    class checks : public testing::Test {
      protected:
        static constexpr auto joins_tails = true;
        static constexpr auto counts_in_32_bits = true;
        static constexpr auto computes_at_once = false;
        static constexpr auto has_every_kernel_in_float64 = false;
        static constexpr auto tiles_slopes_of_weights = true;
        static constexpr auto winograd_stands_before_tiles = false;

        static auto kernel_of_small_products() -> std::string_view { return "matmul"; }

        static auto has_error(const std::optional<rei::error>& error, std::error_code expected)
            -> testing::AssertionResult {
            if (!error) {
                return testing::AssertionFailure() << "it succeeded";
            }
            if (error->code() != expected) {
                return testing::AssertionFailure() << "unexpected error " << *error;
            }

            return testing::AssertionSuccess();
        }

        template <typename ValueType>
        static auto has_error(const std::expected<ValueType, rei::error>& result, std::error_code expected)
            -> testing::AssertionResult {
            return has_error(result ? std::nullopt : std::optional{result.error()}, expected);
        }

        static auto has_error(const ml::array& array, std::error_code expected) -> testing::AssertionResult {
            return has_error(array.error(), expected);
        }

        template <ml::element ValueType>
        static auto array_of(ml::dtype dtype, ml::shape shape, std::span<const ValueType> values)
            -> ml::array {
            auto tensor = ml::tensor::make(dtype, std::move(shape));
            EXPECT_TRUE(tensor) << tensor.error();
            EXPECT_EQ(tensor->template values<ValueType>()->size(), values.size());
            std::ranges::copy(values, tensor->template values<ValueType>()->begin());

            return ml::array{std::move(*tensor)};
        }

        static auto floats(ml::shape shape, const std::vector<float>& values) -> ml::array {
            return ml::array::make(std::move(shape), values);
        }

        static auto counted(std::uint64_t count, float first = 0.0F) -> std::vector<float> {
            auto values = std::vector<float>(count);
            std::ranges::generate(values, [&] -> float { return first++; });

            return values;
        }

        static auto fraction(std::mt19937& random) -> float {
            return (static_cast<float>(random() >> 8U) / 0x1p23F) - 1.0F;
        }

        static auto fractions(std::mt19937& random, const ml::shape& shape) -> ml::array {
            auto values = std::vector<float>(*shape.elements());
            std::ranges::generate(values, [&] -> float { return fraction(random); });

            return floats(shape, values);
        }

        template <ml::element ValueType = float, typename EngineType>
        static auto values_of(EngineType& engine, const ml::array& array) -> std::vector<ValueType> {
            const auto tensor = engine.read(array);
            EXPECT_TRUE(tensor) << tensor.error();

            return tensor ? std::ranges::to<std::vector>(*tensor->template values<ValueType>())
                          : std::vector<ValueType>{};
        }

        static auto doubles_of(const ml::tensor_view& tensor) -> std::vector<double> {
            switch (tensor.dtype()) {
            case ml::dtype::int8:
                return std::ranges::to<std::vector<double>>(*tensor.values<std::int8_t>());
            case ml::dtype::int16:
                return std::ranges::to<std::vector<double>>(*tensor.values<std::int16_t>());
            case ml::dtype::int32:
                return std::ranges::to<std::vector<double>>(*tensor.values<std::int32_t>());
            case ml::dtype::uint32:
                return std::ranges::to<std::vector<double>>(*tensor.values<std::uint32_t>());
            default:
                break;
            }

            const auto wide = ml::convert(tensor, ml::dtype::float64);
            EXPECT_TRUE(wide) << wide.error();

            return wide ? std::ranges::to<std::vector>(*wide->values<double>()) : std::vector<double>{};
        }

        static auto reference() -> const ml::model& {
            static const auto model = [] -> ml::model {
                const auto* const file = std::getenv("ML_REFERENCE");
                if (file == nullptr) {
                    ADD_FAILURE() << "ML_REFERENCE should name reference.safetensors";
                    return {};
                }

                auto opened = rei::formats::safetensors::open(file);
                EXPECT_TRUE(opened) << opened.error();
                return opened ? std::move(*opened) : ml::model{};
            }();

            return model;
        }

        template <typename HostType>
        static auto numbers(ml::dtype dtype, ml::shape shape, const std::vector<HostType>& values)
            -> ml::array {
            if constexpr (std::same_as<HostType, double>) {
                const auto view = ml::tensor_view::make(ml::dtype::float64, std::move(shape),
                                                        std::as_bytes(std::span{values}));
                return ml::array{*ml::convert(*view, dtype)};
            } else {
                return array_of<HostType>(dtype, std::move(shape), values);
            }
        }

        static auto stored(ml::dtype dtype, std::string_view name) -> ml::array {
            const auto found = reference().find(name);
            if (!found) {
                ADD_FAILURE() << "the reference file has no " << name;
                return ml::full({}, 0, dtype);
            }

            return numbers<double>(dtype, found->get().shape(), doubles_of(found->get()));
        }

        template <typename CheckType> static auto in_every_dtype(const CheckType& check) -> void {
            for (const auto dtype : ml::detail::floating_dtypes) {
                check.template operator()<double>(dtype);
            }
            check.template operator()<std::int8_t>(ml::dtype::int8);
            check.template operator()<std::uint8_t>(ml::dtype::uint8);
            check.template operator()<std::int16_t>(ml::dtype::int16);
            check.template operator()<std::uint16_t>(ml::dtype::uint16);
            check.template operator()<std::int32_t>(ml::dtype::int32);
            check.template operator()<std::uint32_t>(ml::dtype::uint32);
            check.template operator()<std::int64_t>(ml::dtype::int64);
            check.template operator()<std::uint64_t>(ml::dtype::uint64);
        }

        static auto part_of_a_larger_one(const ml::array& value, const ml::axes& order) -> ml::array {
            const auto rank = static_cast<std::int32_t>(order.size());
            auto larger = ml::transpose(value, order);
            for (auto axis = 0; axis < rank; axis++) {
                auto extents = std::ranges::to<std::vector>(larger.shape().extents());
                extents[axis] = 1;
                auto filled = *ml::tensor::make(value.dtype(), ml::shape{std::move(extents)});
                std::ranges::fill(filled.bytes(), std::byte{0xFF});
                const auto around = ml::array{std::move(filled)};
                larger = ml::concatenate({around, larger, around}, axis);
            }

            auto result = ml::transpose(larger, order);
            for (auto axis = 0; axis < rank; axis++) {
                result = ml::slice(result, axis, {.begin = 1, .end = 1 + value.shape().extents()[axis]});
            }

            return result;
        }
    };
} // namespace rei::ml::tests
