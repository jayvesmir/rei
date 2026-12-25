#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace nodes = ml::detail::nodes;

    struct factors {
        cpu::view left;
        cpu::view right;
    };

    struct matrix_units {
        bool sme2{false};
        bool accelerate{false};
        bool amx{false};
    };

    enum class sums : std::uint8_t { in_float32, in_float64 };
    enum class unit : std::uint8_t { vectors, accelerate, sme2, amx };

    [[nodiscard]] auto matrix_units_here() noexcept -> cpu::matrix_units;

    struct product_options {
        cpu::sums sums{cpu::sums::in_float32};
        cpu::matrix_units units{cpu::matrix_units_here()};
    };

    [[nodiscard]] auto to_string(cpu::unit unit) noexcept -> std::string_view;
    [[nodiscard]] auto unit_for(ml::dtype factors, std::uint64_t products, std::size_t pairs,
                                const cpu::product_options& options) noexcept -> cpu::unit;

    auto multiply(std::span<const cpu::factors> pairs, const cpu::writable_view& result,
                  const cpu::product_options& options, cpu::thread_pool& pool) -> void;

    auto compute(const nodes::matmul& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void;
} // namespace rei::ml::backend::cpu
