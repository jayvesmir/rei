#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/device.hpp"

namespace rei::gpu::metal {
    struct buffer_options {
        std::uint64_t size;
        std::string name{};
    };

    class buffer {
      private:
        friend class commands;

        struct state;

        std::shared_ptr<buffer::state> m_state;

        explicit buffer(std::shared_ptr<buffer::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const metal::device& device, const metal::buffer_options& options)
            -> std::expected<metal::buffer, rei::error>;
        [[nodiscard]] static auto adopt(const metal::device& device, std::span<std::byte> pages,
                                        std::shared_ptr<const void> owner)
            -> std::expected<metal::buffer, rei::error>;

        buffer(buffer&& other) noexcept = default;
        auto operator=(buffer&& other) noexcept -> buffer& = default;

        [[nodiscard]] auto bytes() const noexcept -> std::span<std::byte>;
        [[nodiscard]] auto size() const noexcept -> std::uint64_t;
        [[nodiscard]] auto handle() const noexcept -> void*;
    };
} // namespace rei::gpu::metal
