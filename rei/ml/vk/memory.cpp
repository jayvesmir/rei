#include "rei/ml/vk/detail/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <ranges>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::vk::detail {
    auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error> {
        const auto bytes = detail::elements(extents) * ml::bits(dtype) / 8;
        if (bytes > most) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} takes {} bytes, and the device binds {} at most", dtype, extents, bytes,
                            most),
            });
        }

        return bytes;
    }

    auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t {
        auto product = std::uint64_t{1};
        for (const auto extent : extents) {
            product *= extent;
        }

        return product;
    }

    auto dense_strides(std::span<const std::uint64_t> extents) -> detail::extents {
        auto strides = detail::extents(extents.size());
        auto stride = std::uint64_t{1};
        for (auto axis = extents.size(); axis > 0; axis--) {
            strides[axis - 1] = stride;
            stride *= extents[axis - 1];
        }

        return strides;
    }

    auto merged(std::span<const detail::tensor> operands) -> detail::layout {
        const auto& extents = operands.front().extents;
        auto result = detail::layout{.strides = std::vector<detail::extents>(operands.size())};

        for (auto axis = 0uz; axis < extents.size(); axis++) {
            if (extents[axis] == 1) {
                continue;
            }

            auto adjacent = !result.extents.empty();
            for (auto i = 0uz; adjacent && i < operands.size(); i++) {
                const auto stride = operands[i].storage.strides[axis];
                adjacent = result.strides[i].back() == stride * extents[axis];
            }

            if (adjacent) {
                result.extents.back() *= extents[axis];
            } else {
                result.extents.push_back(extents[axis]);
            }
            for (const auto [operand, strides] : std::views::zip(operands, result.strides)) {
                if (adjacent) {
                    strides.pop_back();
                }
                strides.push_back(operand.storage.strides[axis]);
            }
        }

        if (result.extents.empty()) {
            result.extents.push_back(1);
            for (auto& strides : result.strides) {
                strides.push_back(0);
            }
        }

        return result;
    }

    auto contiguous(const detail::tensor& tensor) -> bool {
        const auto layout = detail::merged({&tensor, 1});

        return layout.extents.size() == 1 &&
               (layout.strides.front().front() == 1 || layout.extents.front() == 1);
    }
} // namespace rei::ml::vk::detail
