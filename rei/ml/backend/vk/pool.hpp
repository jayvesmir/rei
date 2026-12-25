#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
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
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend::vk {
    struct arrival {
        std::uint64_t number;
        gpu::vk::ticket ticket;
    };

    class buffer_pool : public std::enable_shared_from_this<vk::buffer_pool> {
      private:
        enum class shelf : std::uint8_t { arrays, numbers, workspaces };

        struct lease;

        struct spare_buffer {
            backend::memory memory;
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
            -> backend::memory;

      public:
        buffer_pool(gpu::vk::device device, std::string_view name, std::optional<std::uint64_t> limit);

        auto lend(std::uint64_t size) -> std::expected<backend::memory, rei::error>;
        auto lend(std::span<const std::byte> content) -> std::expected<backend::memory, rei::error>;
        auto workspace(std::uint64_t size) -> std::expected<std::vector<backend::memory>, rei::error>;
        auto hold(const backend::memory& memory, gpu::vk::ticket until) -> void;
        auto arrives(const backend::memory& memory, gpu::vk::ticket ticket) -> void;

        auto next_evaluation() -> void;
        auto next_pass() -> void;
        auto submitted(gpu::vk::ticket ticket) -> void;
        auto finished(gpu::vk::ticket ticket) -> void;

        [[nodiscard]] auto block() const noexcept -> std::uint64_t;
        [[nodiscard]] auto is_held(const backend::memory& memory) const -> bool;
        [[nodiscard]] auto arrival_of(const backend::memory& memory) const -> std::optional<vk::arrival>;
        [[nodiscard]] auto memory() const -> ml::engine_memory;
        auto trim() -> void;
    };
} // namespace rei::ml::backend::vk
