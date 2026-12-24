#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace rei::ml::vk::detail {
    struct byte_range {
        std::uint64_t begin;
        std::uint64_t end;
    };

    class byte_ranges {
      private:
        std::vector<detail::byte_range> m_ranges{};

      public:
        auto add(detail::byte_range range) -> void;

        [[nodiscard]] auto meets(detail::byte_range range) const noexcept -> bool;
    };

    struct claim {
        std::uint64_t size;
        std::uint32_t first;
        std::uint32_t last;
    };

    struct placement {
        std::vector<std::uint64_t> offsets{};
        std::uint64_t size{};
    };

    [[nodiscard]] auto placed(std::span<const detail::claim> claims, std::uint64_t block)
        -> detail::placement;
} // namespace rei::ml::vk::detail
