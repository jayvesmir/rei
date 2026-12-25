#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    class dtype_set {
      private:
        std::uint32_t m_bits{};

        [[nodiscard]] static constexpr auto _bit_of(ml::dtype dtype) noexcept -> std::uint32_t {
            return 1U << std::to_underlying(dtype);
        }

      public:
        constexpr dtype_set() = default;
        constexpr dtype_set(std::initializer_list<ml::dtype> dtypes) noexcept {
            for (const auto dtype : dtypes) {
                add(dtype);
            }
        }

        constexpr auto add(ml::dtype dtype) noexcept -> void { m_bits |= _bit_of(dtype); }
        constexpr auto remove(ml::dtype dtype) noexcept -> void { m_bits &= ~_bit_of(dtype); }

        [[nodiscard]] constexpr auto empty() const noexcept -> bool { return m_bits == 0; }
        [[nodiscard]] constexpr auto contains(ml::dtype dtype) const noexcept -> bool {
            return (m_bits & _bit_of(dtype)) != 0;
        }
    };

    struct matrix_unit {
        std::uint32_t rows;
        std::uint32_t columns;
        std::uint32_t inner;
        ml::dtype left;
        ml::dtype right;
        ml::dtype addend;
        ml::dtype result;
    };

    struct lane_range {
        std::uint32_t min{};
        std::uint32_t max{};
        bool selectable{false};
    };

    struct tuned_kernel {
        std::string kernel;
        std::uint32_t variant{};
        std::optional<std::uint32_t> lanes{};
    };

    struct facts {
        backend::dtype_set stored{};
        backend::dtype_set computed{};
        backend::dtype_set multiplied{};
        std::vector<backend::matrix_unit> matrices{};
        backend::lane_range lanes{};
        bool adds_int64{false};
        bool adds_float32{false};
        std::uint64_t largest_buffer{};
        std::uint64_t offset_alignment{1};
        std::uint64_t shared_memory{};
        std::uint32_t threads_of_a_group{};
        std::uint32_t subgroups_of_a_group{};
        std::array<std::uint32_t, 3> most_groups{};
        bool narrow_float64{false};
        ml::preference prefer{ml::preference::speed};
        backend::rules rules{};
        std::unordered_map<std::string, backend::tuned_kernel> tuned{};
    };
} // namespace rei::ml::backend
