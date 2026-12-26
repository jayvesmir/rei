#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/ml/convert.hpp"
#include "rei/ml/detail/refusals.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::tests {
    inline auto tensor_of_words(ml::dtype dtype, ml::shape shape, const std::vector<std::uint64_t>& words)
        -> ml::tensor {
        auto tensor = *ml::tensor::make(dtype, std::move(shape));
        const auto width = ml::bits(dtype) / 8;
        for (auto i = 0uz; i < words.size(); i++) {
            std::memcpy(&tensor.bytes()[i * width], &words[i], width);
        }

        return tensor;
    }

    inline auto words_of(const ml::tensor& tensor) -> std::vector<std::uint64_t> {
        const auto width = ml::bits(tensor.dtype()) / 8;
        auto words = std::vector<std::uint64_t>(tensor.elements());
        for (auto i = 0uz; i < words.size(); i++) {
            std::memcpy(&words[i], &tensor.bytes()[i * width], width);
        }

        return words;
    }

    inline auto word_in_float8(ml::dtype dtype, std::int64_t number) -> std::uint64_t {
        constexpr auto in_e4m3 = std::array{0x00U, 0x38U, 0x40U, 0x44U, 0x48U, 0x4AU};
        constexpr auto in_e5m2 = std::array{0x00U, 0x3CU, 0x40U, 0x42U, 0x44U, 0x45U};
        const auto& up_to_five = dtype == ml::dtype::float8_e4m3 ? in_e4m3 : in_e5m2;
        const auto sign = number < 0 ? 0x80U : 0U;

        return up_to_five[static_cast<std::size_t>(std::abs(number))] | sign;
    }

    template <typename NumberType = std::int64_t>
    auto tensor_of(ml::dtype dtype, const ml::shape& shape, const std::vector<NumberType>& numbers)
        -> ml::tensor {
        if (std::ranges::contains(ml::detail::floating_dtypes, dtype)) {
            const auto doubles = std::vector<double>(numbers.begin(), numbers.end());
            const auto view =
                ml::tensor_view::make(ml::dtype::float64, shape, std::as_bytes(std::span{doubles}));
            return *ml::convert(*view, dtype);
        }

        const auto is_float8 = dtype == ml::dtype::float8_e4m3 || dtype == ml::dtype::float8_e5m2;
        const auto word_of = [&](NumberType number) -> std::uint64_t {
            const auto whole = static_cast<std::int64_t>(number);
            return is_float8 ? tests::word_in_float8(dtype, whole) : static_cast<std::uint64_t>(whole);
        };

        return tests::tensor_of_words(
            dtype, shape, numbers | std::views::transform(word_of) | std::ranges::to<std::vector>());
    }
} // namespace rei::ml::tests
