#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/plan.hpp"

namespace rei::ml::vk::detail {
    constexpr auto memory_unit = std::uint64_t{256};
    constexpr auto smallest_planned = std::uint64_t{256 * 1024};
    constexpr auto region_of_numbers = 0uz;

    struct claim {
        std::uint64_t size;
        std::uint32_t first;
        std::uint32_t last;
    };

    struct taken {
        std::uint64_t begin;
        detail::claim claim;
    };

    struct placement {
        std::vector<std::uint64_t> offsets{};
        std::uint64_t size{};
    };

    struct region {
        std::uint64_t size{};
        detail::memory memory{};
        bool given{false};
        bool wrapped{false};
        std::optional<std::uint64_t> planned_at{};
        std::optional<std::size_t> freed_after{};
    };

    struct place {
        std::size_t region{};
        std::uint64_t offset{};
        detail::extents strides{};
    };

    struct memory_plan {
        std::vector<detail::region> regions{};
        std::vector<std::optional<detail::place>> places{};
        std::vector<std::size_t> computed{};
        std::vector<std::uint32_t> passes{};
        std::vector<detail::taken> taken{};
        std::vector<std::uint64_t> numbers{};
        std::uint64_t workspace{};
    };

    struct buffer_limits {
        std::uint64_t bound;
        std::uint64_t allocated;
    };

    [[nodiscard]] auto lowest_free(std::span<const detail::taken> places, const detail::claim& claim,
                                   std::uint64_t block) -> std::uint64_t;
    auto take(std::vector<detail::taken>& places, const detail::taken& place) -> void;
    [[nodiscard]] auto placed(std::span<const detail::claim> claims, std::uint64_t block)
        -> detail::placement;
    [[nodiscard]] auto plan_memory(const detail::plan& plan, const detail::buffer_limits& limits)
        -> std::expected<detail::memory_plan, rei::error>;
} // namespace rei::ml::vk::detail
