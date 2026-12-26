#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <vector>

#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests::products {
    using numbers = std::vector<std::int64_t>;

    struct extents {
        std::uint64_t rows;
        std::uint64_t inner;
        std::uint64_t columns;
    };

    struct range {
        std::int64_t low;
        std::int64_t high;
    };

    struct problem {
        numbers left;
        numbers right;
        numbers product;
    };

    inline auto exact_range_of(ml::dtype dtype) -> range {
        switch (dtype) {
        case ml::dtype::int8:
            return {.low = -128, .high = 127};
        case ml::dtype::uint8:
            return {.low = 0, .high = 255};
        case ml::dtype::int16:
            return {.low = -32768, .high = 32767};
        case ml::dtype::uint16:
            return {.low = 0, .high = 65535};
        case ml::dtype::int32:
            return {.low = -2147483648, .high = 2147483647};
        case ml::dtype::uint32:
            return {.low = 0, .high = 4294967295};
        case ml::dtype::float64:
            return {.low = -1048576, .high = 1048576};
        case ml::dtype::float32:
            return {.low = -400, .high = 400};
        case ml::dtype::float16:
            return {.low = -5, .high = 5};
        default:
            return {.low = -2, .high = 2};
        }
    }

    inline auto problem_of(const extents& size, const range& range, std::uint64_t layers = 1) -> problem {
        const auto choices = static_cast<std::uint64_t>(range.high - range.low + 1);
        auto random = std::mt19937{7};
        const auto drawn = [&](std::uint64_t count) -> numbers {
            auto values = numbers(count);
            std::ranges::generate(values, [&] -> std::int64_t {
                return range.low + static_cast<std::int64_t>(random() % choices);
            });

            return values;
        };

        auto result = problem{
            .left = drawn(layers * size.rows * size.inner),
            .right = drawn(layers * size.inner * size.columns),
            .product = numbers(layers * size.rows * size.columns),
        };
        for (auto i = 0uz; i < layers * size.rows; i++) {
            const auto first = i / size.rows * size.inner * size.columns;
            for (auto j = 0uz; j < size.columns; j++) {
                auto sum = std::uint64_t{};
                for (auto k = 0uz; k < size.inner; k++) {
                    sum += static_cast<std::uint64_t>(result.left[(i * size.inner) + k]) *
                           static_cast<std::uint64_t>(result.right[first + (k * size.columns) + j]);
                }
                result.product[(i * size.columns) + j] = static_cast<std::int64_t>(sum);
            }
        }

        return result;
    }

    inline auto turned(const numbers& values, std::uint64_t rows, std::uint64_t columns) -> numbers {
        auto result = numbers(values.size());
        for (auto i = 0uz; i < values.size(); i++) {
            result[(i % columns * rows) + (i / columns)] = values[i];
        }

        return result;
    }

    inline auto tensor_of(ml::dtype dtype, const ml::shape& shape, const numbers& values) -> ml::tensor {
        switch (dtype) {
        case ml::dtype::float16:
        case ml::dtype::bfloat16:
        case ml::dtype::float32:
        case ml::dtype::float64: {
            const auto doubles = std::vector<double>(values.begin(), values.end());
            const auto view =
                ml::tensor_view::make(ml::dtype::float64, shape, std::as_bytes(std::span{doubles}));
            return *ml::convert(*view, dtype);
        }
        default:
            break;
        }

        auto tensor = *ml::tensor::make(dtype, shape);
        const auto width = tensor.bytes().size() / values.size();
        for (auto i = 0uz; i < values.size(); i++) {
            auto bits = static_cast<std::uint64_t>(values[i]);
            if (dtype == ml::dtype::float8_e4m3) {
                bits = std::array{0xC0U, 0xB8U, 0x00U, 0x38U, 0x40U}[bits + 2];
            } else if (dtype == ml::dtype::float8_e5m2) {
                bits = std::array{0xC0U, 0xBCU, 0x00U, 0x3CU, 0x40U}[bits + 2];
            }
            std::memcpy(&tensor.bytes()[i * width], &bits, width);
        }

        return tensor;
    }
} // namespace rei::ml::tests::products
