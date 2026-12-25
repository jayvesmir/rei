#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    template <typename ByteType> struct basic_view {
        ml::dtype dtype;
        std::span<const std::uint64_t> extents;
        std::span<const std::uint64_t> strides;
        std::span<ByteType> bytes;
    };

    using view = cpu::basic_view<const std::byte>;
    using writable_view = cpu::basic_view<std::byte>;

    template <typename ElementType>
    [[nodiscard]] auto elements_in(std::span<const std::byte> bytes) noexcept
        -> std::span<const ElementType> {
        return {reinterpret_cast<const ElementType*>(bytes.data()), bytes.size() / sizeof(ElementType)};
    }

    template <typename ElementType>
    [[nodiscard]] auto elements_in(std::span<std::byte> bytes) noexcept -> std::span<ElementType> {
        return {reinterpret_cast<ElementType*>(bytes.data()), bytes.size() / sizeof(ElementType)};
    }
} // namespace rei::ml::backend::cpu
