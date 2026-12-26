#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    class commands {
      private:
        friend class device;

        struct state;

        std::unique_ptr<commands::state> m_state;

        explicit commands(std::unique_ptr<commands::state> state) noexcept;

      public:
        commands(commands&& other) noexcept;
        auto operator=(commands&& other) noexcept -> commands&;
        ~commands();

        auto bind(const metal::compute_pipeline& pipeline) -> void;
        auto bind(std::uint32_t index, const metal::buffer& buffer, std::uint64_t offset = 0) -> void;
        auto push(std::uint32_t index, std::span<const std::byte> bytes) -> void;
        auto dispatch(std::uint32_t groups_x, std::uint32_t groups_y = 1, std::uint32_t groups_z = 1) -> void;
        auto barrier() -> void;
    };
} // namespace rei::gpu::metal
