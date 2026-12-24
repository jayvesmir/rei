#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/folding.hpp"
#include "rei/ml/vk/detail/kernels.hpp"

namespace rei::ml::vk::detail {
    constexpr auto memory_unit = std::uint64_t{256};
    constexpr auto smallest_planned = std::uint64_t{256 * 1024};
    constexpr auto region_of_constants = 0uz;

    template <typename NodeType>
    concept value_node = std::same_as<NodeType, nodes::leaf> || std::same_as<NodeType, nodes::full>;

    template <typename NodeType>
    concept view_node = std::same_as<NodeType, nodes::broadcast> || std::same_as<NodeType, nodes::reshape> ||
                        std::same_as<NodeType, nodes::transpose> || std::same_as<NodeType, nodes::slice> ||
                        std::same_as<NodeType, nodes::detach>;

    [[nodiscard]] constexpr auto rounded_up(std::uint64_t value, std::uint64_t unit) noexcept
        -> std::uint64_t {
        return ((value + unit - 1) / unit) * unit;
    }

    struct byte_range {
        std::uint64_t begin;
        std::uint64_t end;
    };

    class byte_ranges {
      private:
        std::vector<detail::byte_range> m_ranges{};

      public:
        auto add(detail::byte_range range) -> void;
        auto clear() noexcept -> void;

        [[nodiscard]] auto meets(detail::byte_range range) const noexcept -> bool;
    };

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

    struct step {
        std::vector<std::size_t> reads{};
        std::size_t readers{};
        std::size_t results{1};
        bool kept{false};
        bool is_replaced{false};
        detail::choice choice{};
        std::optional<detail::folded> folded{};
        std::optional<detail::chain> chain{};
    };

    struct plan {
        std::vector<ml::array> order{};
        ml::detail::places places{};
        std::vector<detail::step> steps{};

        [[nodiscard]] auto index_of(const ml::array& array) const -> std::size_t;
    };

    struct region {
        std::uint64_t size{};
        std::shared_ptr<const gpu::vk::buffer> buffer{};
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
        std::vector<std::uint64_t> constants{};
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
    [[nodiscard]] auto plan_of(std::span<const ml::array> arrays) -> detail::plan;
    [[nodiscard]] auto plan_memory(const detail::plan& plan, const detail::buffer_limits& limits)
        -> std::expected<detail::memory_plan, rei::error>;
} // namespace rei::ml::vk::detail
