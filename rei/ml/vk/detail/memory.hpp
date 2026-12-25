#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/detail/places.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/dispatch.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/tail.hpp"

namespace rei::ml::vk::detail {
    constexpr auto memory_unit = std::uint64_t{256};
    constexpr auto smallest_planned = std::uint64_t{256 * 1024};
    constexpr auto region_of_numbers = 0uz;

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

    using hole_source = std::function<auto(std::uint64_t size)->std::optional<detail::lent_memory>>;

    struct arrival {
        std::uint64_t number;
        gpu::vk::ticket ticket;
    };

    class buffer_pool : public std::enable_shared_from_this<detail::buffer_pool> {
      private:
        enum class shelf : std::uint8_t { arrays, numbers, workspaces };

        struct lease;

        struct spare_buffer {
            detail::memory memory;
            buffer_pool::shelf shelf;
            std::uint64_t submission;
            std::uint64_t evaluation;
            std::optional<gpu::vk::ticket> held_until;
        };

        struct hold_on_memory {
            gpu::vk::ticket until;
            std::optional<std::uint64_t> arrival{};
        };

        using sized_buffers = std::multimap<std::uint64_t, buffer_pool::spare_buffer>;

        gpu::vk::device m_device;
        std::string m_name;
        std::uint64_t m_block;
        std::optional<std::uint64_t> m_limit;

        mutable std::mutex m_mutex{};
        std::map<buffer_pool::shelf, buffer_pool::sized_buffers> m_spare{};
        std::vector<buffer_pool::spare_buffer> m_returned{};
        std::unordered_map<std::uintptr_t, buffer_pool::hold_on_memory> m_held{};
        ml::engine_memory m_memory{};
        std::uint64_t m_evaluation{};
        std::uint64_t m_arrivals{};
        std::uint64_t m_submitted{};
        std::uint64_t m_finished{};

        auto _lend(std::uint64_t size, buffer_pool::shelf shelf)
            -> std::expected<std::shared_ptr<buffer_pool::lease>, rei::error>;
        auto _take_back(buffer_pool::lease& lease) -> void;
        [[nodiscard]] static auto _memory_of(const std::shared_ptr<buffer_pool::lease>& lease)
            -> detail::memory;

      public:
        buffer_pool(gpu::vk::device device, std::string_view name, std::optional<std::uint64_t> limit);

        auto lend(std::uint64_t size) -> std::expected<detail::memory, rei::error>;
        auto lend(std::span<const std::byte> content) -> std::expected<detail::memory, rei::error>;
        auto workspace(std::uint64_t size) -> std::expected<std::vector<detail::memory>, rei::error>;
        auto hold(const detail::memory& memory, gpu::vk::ticket until) -> void;
        auto arrives(const detail::memory& memory, gpu::vk::ticket ticket) -> void;

        auto next_evaluation() -> void;
        auto next_pass() -> void;
        auto submitted(gpu::vk::ticket ticket) -> void;
        auto finished(gpu::vk::ticket ticket) -> void;

        [[nodiscard]] auto block() const noexcept -> std::uint64_t;
        [[nodiscard]] auto is_held(const detail::memory& memory) const -> bool;
        [[nodiscard]] auto arrival_of(const detail::memory& memory) const -> std::optional<detail::arrival>;
        [[nodiscard]] auto memory() const -> ml::engine_memory;
        auto trim() -> void;
    };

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
        bool held{false};
        bool is_replaced{false};
        detail::choice choice{};
        std::optional<detail::tail_steps> tail{};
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

    [[nodiscard]] auto limits_of(const gpu::vk::device& device) -> detail::buffer_limits;
    [[nodiscard]] auto lowest_free(std::span<const detail::taken> places, const detail::claim& claim,
                                   std::uint64_t block) -> std::uint64_t;
    auto take(std::vector<detail::taken>& places, const detail::taken& place) -> void;
    [[nodiscard]] auto placed(std::span<const detail::claim> claims, std::uint64_t block)
        -> detail::placement;
    [[nodiscard]] auto plan_of(std::span<const ml::array> arrays) -> detail::plan;
    [[nodiscard]] auto plan_memory(const detail::plan& plan, const detail::buffer_limits& limits)
        -> std::expected<detail::memory_plan, rei::error>;
} // namespace rei::ml::vk::detail
