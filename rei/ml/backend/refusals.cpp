#include "rei/ml/backend/refusals.hpp"

#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    namespace {
        constexpr auto longest_side = std::uint64_t{1} << 23U;
        constexpr auto most_rows = std::uint64_t{1} << 31U;
        constexpr auto most_elements = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
    } // namespace

    auto check_sides(const ml::array& pictures) -> std::expected<void, rei::error> {
        if (std::ranges::max(pictures.shape().extents().last<2>()) > longest_side) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a picture has at most {} pixels an axis, float32 places no half ones beyond",
                            longest_side),
            });
        }

        return {};
    }

    auto check_rows(const ml::array& table) -> std::expected<void, rei::error> {
        if (table.shape().extents().front() > most_rows) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a table has at most {} rows, as many as an int32 counts", most_rows),
            });
        }

        return {};
    }

    auto check_count(const ml::array& counted) -> std::expected<void, rei::error> {
        if (*counted.shape().elements() > most_elements) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("a kernel counts {} elements at most", most_elements),
            });
        }

        return {};
    }
} // namespace rei::ml::backend
