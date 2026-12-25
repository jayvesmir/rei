#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend {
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
        backend::claim claim;
    };

    struct placement {
        std::vector<std::uint64_t> offsets{};
        std::uint64_t size{};
    };

    struct region {
        std::uint64_t size{};
        backend::memory memory{};
        bool given{false};
        bool wrapped{false};
        std::optional<std::uint64_t> planned_at{};
        std::optional<std::size_t> freed_after{};
    };

    struct place {
        std::size_t region{};
        std::uint64_t offset{};
        backend::extents strides{};
    };

    struct memory_plan {
        std::vector<backend::region> regions{};
        std::vector<std::optional<backend::place>> places{};
        std::vector<std::size_t> computed{};
        std::vector<std::uint32_t> passes{};
        std::vector<backend::taken> taken{};
        std::vector<std::uint64_t> numbers{};
        std::uint64_t workspace{};
    };

    struct buffer_limits {
        std::uint64_t bound;
        std::uint64_t allocated;
    };

    [[nodiscard]] auto lowest_free(std::span<const backend::taken> places, const backend::claim& claim,
                                   std::uint64_t block) -> std::uint64_t;
    auto take(std::vector<backend::taken>& places, const backend::taken& place) -> void;
    [[nodiscard]] auto placed(std::span<const backend::claim> claims, std::uint64_t block)
        -> backend::placement;
    [[nodiscard]] auto plan_memory(const backend::plan& plan, const backend::buffer_limits& limits)
        -> std::expected<backend::memory_plan, rei::error>;
} // namespace rei::ml::backend
