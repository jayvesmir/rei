#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/targets.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

#include "hwy/targets.h"

namespace rei::ml::backend::cpu::tests {
    enum class order : std::uint8_t { dense, turned, apart, in_rows };

    inline constexpr auto every_order = std::array{order::dense, order::turned, order::apart};

    class placed {
      private:
        static constexpr auto m_gap = std::byte{0xA5};

        ml::dtype m_dtype;
        std::vector<std::uint64_t> m_extents;
        std::vector<std::uint64_t> m_strides;
        std::vector<std::byte> m_bytes;

        [[nodiscard]] auto _width() const -> std::size_t { return ml::bits(m_dtype) / 8; }

        [[nodiscard]] auto _place_of(std::uint64_t element) const -> std::size_t {
            auto place = std::uint64_t{};
            for (auto axis = m_extents.size(); axis > 0; axis--) {
                place += element % m_extents[axis - 1] * m_strides[axis - 1];
                element /= m_extents[axis - 1];
            }

            return place * _width();
        }

      public:
        placed(ml::dtype dtype, const ml::shape& shape, tests::order order)
            : m_dtype(dtype), m_extents(std::ranges::to<std::vector>(shape.extents())),
              m_strides(m_extents.size()) {
            auto axes = std::views::iota(0uz, m_extents.size()) | std::ranges::to<std::vector>();
            if (order != tests::order::turned) {
                std::ranges::reverse(axes);
            }

            const auto has_gaps = order == tests::order::apart || order == tests::order::in_rows;
            auto stride = order == tests::order::apart ? std::uint64_t{2} : std::uint64_t{1};
            for (const auto axis : axes) {
                m_strides[axis] = stride;
                stride *= m_extents[axis] + (has_gaps ? 1 : 0);
            }
            m_bytes.assign(stride * _width(), m_gap);
        }

        explicit placed(const ml::tensor& values, tests::order order = tests::order::dense)
            : placed(values.dtype(), values.shape(), order) {
            for (auto i = 0uz; i < values.elements(); i++) {
                std::memcpy(&m_bytes[_place_of(i)], &values.bytes()[i * _width()], _width());
            }
        }

        [[nodiscard]] auto spread(std::size_t axis, std::uint64_t extent) const -> placed {
            auto result = *this;
            result.m_extents[axis] = extent;
            result.m_strides[axis] = 0;
            return result;
        }

        [[nodiscard]] auto view() const -> cpu::view {
            return {.dtype = m_dtype, .extents = m_extents, .strides = m_strides, .bytes = m_bytes};
        }

        [[nodiscard]] auto writable() -> cpu::writable_view {
            return {.dtype = m_dtype, .extents = m_extents, .strides = m_strides, .bytes = m_bytes};
        }

        [[nodiscard]] auto values() const -> ml::tensor {
            auto gaps = m_bytes;
            auto result = *ml::tensor::make(m_dtype, ml::shape{m_extents});
            for (auto i = 0uz; i < result.elements(); i++) {
                std::memcpy(&result.bytes()[i * _width()], &m_bytes[_place_of(i)], _width());
                std::ranges::fill(std::span{gaps}.subspan(_place_of(i), _width()), m_gap);
            }
            EXPECT_TRUE(std::ranges::all_of(gaps, [](std::byte byte) -> bool { return byte == m_gap; }))
                << "something was written between the elements";

            return result;
        }
    };

    template <ml::element ValueType>
    auto tensor_of(ml::dtype dtype, ml::shape shape, const std::vector<ValueType>& values) -> ml::tensor {
        auto tensor = *ml::tensor::make(dtype, std::move(shape));
        std::ranges::copy(values, tensor.template values<ValueType>()->begin());
        return tensor;
    }

    inline auto numbers(ml::dtype dtype, ml::shape shape, const std::vector<double>& values) -> ml::tensor {
        return *ml::convert(tensor_of(ml::dtype::float64, std::move(shape), values).view(), dtype);
    }

    class every_unit : public testing::Test {
      private:
        cpu::thread_pool m_pool{3};

      protected:
        auto TearDown() -> void override { hwy::SetSupportedTargetsForTest(0); }

        [[nodiscard]] auto pool() -> cpu::thread_pool& { return m_pool; }

        template <typename NodeType>
        auto computed(const NodeType& node, const std::vector<tests::placed>& inputs, ml::dtype dtype,
                      const ml::shape& shape, tests::order order = tests::order::dense) -> ml::tensor {
            const auto views =
                inputs | std::views::transform(&tests::placed::view) | std::ranges::to<std::vector>();
            auto result = tests::placed{dtype, shape, order};
            compute(node, views, result.writable(), m_pool);
            return result.values();
        }

        static auto expect_equal(const ml::tensor& found, const ml::tensor& expected) -> void {
            ASSERT_EQ(found.bytes().size(), expected.bytes().size());
            const auto width = ml::bits(found.dtype()) / 8;
            const auto wrong = std::ranges::mismatch(found.bytes(), expected.bytes()).in1;
            EXPECT_TRUE(wrong == found.bytes().end())
                << std::format("element {} of {} differs", (wrong - found.bytes().begin()) / width, found);
        }
    };
} // namespace rei::ml::backend::cpu::tests
