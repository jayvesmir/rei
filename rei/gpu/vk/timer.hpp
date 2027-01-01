#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"

namespace rei::gpu::vk {
    struct timer_options {
        std::uint32_t marks;
        std::string name{};
    };

    class timer {
      private:
        friend class commands;

        struct state;

        std::shared_ptr<timer::state> m_state;

        explicit timer(std::shared_ptr<timer::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const vk::device& device, const vk::timer_options& options)
            -> std::expected<vk::timer, rei::error>;

        [[nodiscard]] auto read() -> std::expected<std::vector<std::chrono::nanoseconds>, rei::error>;
    };
} // namespace rei::gpu::vk
