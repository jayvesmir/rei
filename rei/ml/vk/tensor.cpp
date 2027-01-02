#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <limits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/tensor.hpp"

namespace rei::ml::vk::experimental {
    tensor_view::tensor_view(ml::dtype dtype, ml::shape shape, const gpu::vk::buffer& buffer,
                             std::uint64_t offset, std::uint64_t size) noexcept
        : m_dtype(dtype), m_shape(std::move(shape)), m_buffer(buffer), m_offset(offset), m_size(size) {}

    auto tensor_view::dtype() const noexcept -> ml::dtype {
        return m_dtype;
    }

    auto tensor_view::shape() const noexcept -> const ml::shape& {
        return m_shape;
    }

    auto tensor_view::buffer() const noexcept -> const gpu::vk::buffer& {
        return m_buffer;
    }

    auto tensor_view::offset() const noexcept -> std::uint64_t {
        return m_offset;
    }

    auto tensor_view::size() const noexcept -> std::uint64_t {
        return m_size;
    }

    auto tensor_view::block() const -> std::expected<experimental::tensor_block, rei::error> {
        constexpr auto word_limit = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
        const auto extents = m_shape.extents();

        if (extents.size() > experimental::max_rank) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("{} {} has {} axes and a tensor_block holds {}", m_dtype, m_shape, extents.size(),
                            experimental::max_rank),
            });
        }
        if (const auto wide = std::ranges::find_if(
                extents, [](std::uint64_t extent) -> bool { return extent > word_limit; });
            wide != extents.end()) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("axis {} of {} {} does not fit a tensor_block's 32 bits",
                            std::distance(extents.begin(), wide), m_dtype, m_shape),
            });
        }
        if (*m_shape.elements() > word_limit) {
            return std::unexpected(rei::error{
                ml::error_code::too_large,
                std::format("the {} elements of {} {} do not fit a tensor_block's 32 bits",
                            *m_shape.elements(), m_dtype, m_shape),
            });
        }

        auto made = experimental::tensor_block{.rank = static_cast<std::uint32_t>(extents.size())};
        std::ranges::transform(extents, made.extents.begin(), [](std::uint64_t extent) -> std::uint32_t {
            return static_cast<std::uint32_t>(extent);
        });

        return made;
    }

    auto tensor_view::packed_block() const -> std::expected<experimental::tensor_block, rei::error> {
        return block().transform([this](experimental::tensor_block packed) -> experimental::tensor_block {
            packed.offset = static_cast<std::uint32_t>(m_offset / 4);
            return packed;
        });
    }

    tensor::tensor(ml::dtype dtype, ml::shape shape, gpu::vk::buffer buffer) noexcept
        : m_dtype(dtype), m_shape(std::move(shape)), m_buffer(std::move(buffer)) {}

    auto tensor::view() const -> experimental::tensor_view {
        return experimental::tensor_view{m_dtype, m_shape, m_buffer, 0,
                                         (*m_shape.elements() * ml::bits(m_dtype)) / 8};
    }
} // namespace rei::ml::vk::experimental
