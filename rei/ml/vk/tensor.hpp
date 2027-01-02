#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <string>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml::vk::experimental {
    constexpr auto max_rank = 8uz;

    struct tensor_block {
        std::uint32_t offset{};
        std::uint32_t rank{};
        std::array<std::uint32_t, experimental::max_rank> extents{};
    };

    static_assert(sizeof(experimental::tensor_block) == 40);

    struct tensor_options {
        ml::dtype dtype;
        ml::shape shape;
        std::string name{};
    };

    // MSVC takes an unqualified `friend class model;` for ml::model wherever that class is declared first.
    class model;
    class tensor;

    class tensor_view {
      private:
        friend class experimental::model;
        friend class experimental::tensor;

        ml::dtype m_dtype;
        ml::shape m_shape;
        std::reference_wrapper<const gpu::vk::buffer> m_buffer;
        std::uint64_t m_offset;
        std::uint64_t m_size;

        tensor_view(ml::dtype dtype, ml::shape shape, const gpu::vk::buffer& buffer, std::uint64_t offset,
                    std::uint64_t size) noexcept;

      public:
        [[nodiscard]] auto dtype() const noexcept -> ml::dtype;
        [[nodiscard]] auto shape() const noexcept -> const ml::shape&;
        [[nodiscard]] auto buffer() const noexcept -> const gpu::vk::buffer&;
        [[nodiscard]] auto offset() const noexcept -> std::uint64_t;
        [[nodiscard]] auto size() const noexcept -> std::uint64_t;

        [[nodiscard]] auto descriptor(std::uint32_t binding) const -> gpu::vk::descriptor;
        [[nodiscard]] auto block() const -> std::expected<experimental::tensor_block, rei::error>;
        [[nodiscard]] auto packed_block() const -> std::expected<experimental::tensor_block, rei::error>;
    };

    class tensor {
      private:
        ml::dtype m_dtype;
        ml::shape m_shape;
        gpu::vk::buffer m_buffer;

        tensor(ml::dtype dtype, ml::shape shape, gpu::vk::buffer buffer) noexcept;

      public:
        [[nodiscard]] static auto make(const gpu::vk::device& device,
                                       const experimental::tensor_options& options)
            -> std::expected<experimental::tensor, rei::error>;

        [[nodiscard]] auto view() const -> experimental::tensor_view;
    };
} // namespace rei::ml::vk::experimental
