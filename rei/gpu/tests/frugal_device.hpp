#pragma once

#include <cstdint>
#include <memory>

namespace rei::gpu::tests {
    class frugal_device {
      private:
        std::shared_ptr<void> m_handle;

      public:
        explicit frugal_device(std::uint32_t threads_of_a_group_unless_asked);

        [[nodiscard]] auto handle() const noexcept -> void*;
    };
} // namespace rei::gpu::tests
