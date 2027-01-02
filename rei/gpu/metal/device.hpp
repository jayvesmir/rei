#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "rei/core/error.hpp"

namespace rei::gpu::metal {
    class buffer;
    class commands;
    class compute_pipeline;
    class device;

    using ticket = std::uint64_t;

    namespace detail {
        struct outside_work;

        [[nodiscard]] auto submit(const metal::device& device,
                                  const std::function<auto(const detail::outside_work& work)->void>& start)
            -> std::expected<metal::ticket, rei::error>;
    } // namespace detail

    struct limits {
        std::uint64_t largest_buffer;
        std::uint64_t shared_memory;
        std::uint32_t threads_of_a_group;
        std::uint32_t lanes;
        std::optional<std::uint64_t> working_set;
    };

    struct record_options {
        bool concurrent{false};
        std::string name{};
    };

    class device {
      private:
        friend class buffer;
        friend class commands;
        friend class compute_pipeline;
        friend auto detail::submit(const metal::device& device,
                                   const std::function<auto(const detail::outside_work& work)->void>& start)
            -> std::expected<metal::ticket, rei::error>;

        struct state;

        std::shared_ptr<device::state> m_state;

        explicit device(std::shared_ptr<device::state> state) noexcept;

      public:
        [[nodiscard]] static auto make() -> std::expected<metal::device, rei::error>;
        [[nodiscard]] static auto adopt(void* handle) -> std::expected<metal::device, rei::error>;

        [[nodiscard]] auto name() const noexcept -> std::string_view;
        [[nodiscard]] auto limits() const noexcept -> const metal::limits&;

        [[nodiscard]] auto record(const metal::record_options& options = {}) const -> metal::commands;
        [[nodiscard]] auto submit(metal::commands commands,
                                  std::initializer_list<metal::ticket> after = {}) const
            -> std::expected<metal::ticket, rei::error>;
        [[nodiscard]] auto submit(metal::commands commands, std::span<const metal::ticket> after) const
            -> std::expected<metal::ticket, rei::error>;

        [[nodiscard]] auto wait(metal::ticket ticket,
                                std::optional<std::chrono::nanoseconds> timeout = {}) const
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto done(metal::ticket ticket) const noexcept -> bool;

        [[nodiscard]] auto handle() const noexcept -> void*;
    };
} // namespace rei::gpu::metal
