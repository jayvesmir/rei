#include "rei/ml/backend/memory.hpp"

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend {
    auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error> {
        const auto bytes = backend::elements(extents) * ml::bits(dtype) / 8;
        if (bytes > most) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} takes {} bytes, and the device binds {} at most", dtype, extents, bytes,
                            most),
            });
        }

        return bytes;
    }

    auto rounded_to(ml::dtype dtype, double number) -> std::expected<double, rei::error> {
        if (number == 0) {
            return number;
        }

        const auto given =
            ml::tensor_view::make(ml::dtype::float64, {}, std::as_bytes(std::span{&number, 1}));

        return ml::convert(*given, dtype)
            .and_then([](const ml::tensor& rounded) -> std::expected<ml::tensor, rei::error> {
                return ml::convert(rounded.view(), ml::dtype::float64);
            })
            .transform([](const ml::tensor& wide) -> double { return wide.values<double>()->front(); });
    }

    auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t {
        auto product = std::uint64_t{1};
        for (const auto extent : extents) {
            product *= extent;
        }

        return product;
    }

    auto dense_strides(std::span<const std::uint64_t> extents) -> backend::extents {
        auto strides = backend::extents(extents.size());
        auto stride = std::uint64_t{1};
        for (auto axis = extents.size(); axis > 0; axis--) {
            strides[axis - 1] = stride;
            stride *= extents[axis - 1];
        }

        return strides;
    }

    auto strides_in_rows(ml::dtype dtype, std::span<const std::uint64_t> extents) -> backend::extents {
        constexpr auto bits_of_a_line = std::uint64_t{64 * 8};
        auto padded = std::ranges::to<backend::extents>(extents);
        padded.back() = backend::rounded_up(padded.back(), bits_of_a_line / ml::bits(dtype));

        return backend::dense_strides(padded);
    }

    auto bytes_in_rows(ml::dtype dtype, std::span<const std::uint64_t> extents) -> std::uint64_t {
        const auto strides = backend::strides_in_rows(dtype, extents);

        return backend::rounded_up(strides.front() * extents.front() * ml::bits(dtype) / 8,
                                   backend::bytes_of_a_page);
    }

    auto strides_over_source(const ml::detail::nodes::reduce& node, std::size_t source_rank,
                             std::span<const std::uint64_t> result_strides) -> backend::extents {
        const auto keeps_axes = result_strides.size() == source_rank;
        auto strides = backend::extents(source_rank);
        auto place = 0uz;
        for (auto axis = 0uz; axis < source_rank; axis++) {
            const auto is_folded = std::ranges::contains(node.axes, axis);
            if (!is_folded) {
                strides[axis] = result_strides[place];
            }
            if (keeps_axes || !is_folded) {
                place++;
            }
        }

        return strides;
    }

    auto merged(std::span<const backend::tensor> operands) -> backend::layout {
        const auto& extents = operands.front().extents;
        auto result = backend::layout{.strides = std::vector<backend::extents>(operands.size())};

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

    auto contiguous(const backend::tensor& tensor) -> bool {
        const auto layout = backend::merged({&tensor, 1});

        return layout.extents.size() == 1 &&
               (layout.strides.front().front() == 1 || layout.extents.front() == 1);
    }

    auto turned(backend::tensor stack) -> backend::tensor {
        const auto rows = stack.extents.size() - 2;
        std::swap(stack.extents[rows], stack.extents[rows + 1]);
        std::swap(stack.storage.strides[rows], stack.storage.strides[rows + 1]);

        return stack;
    }

    auto tensor_of(const ml::array& array) -> backend::tensor {
        return {
            .dtype = array.dtype(),
            .extents = std::ranges::to<backend::extents>(array.shape().extents()),
            .storage = std::any_cast<const backend::storage&>(ml::detail::operation::output_of(array).value),
        };
    }
} // namespace rei::ml::backend
