#pragma once

#include <cstdint>
#include <memory>

namespace rei::gpu::tests {
    class frugal_device {
      private:
        std::shared_ptr<void> m_handle;

      public:
        frugal_device(std::uint32_t threads_of_a_group_unless_asked, std::uint64_t working_set);

        [[nodiscard]] auto handle() const noexcept -> void*;
    };
} // namespace rei::gpu::tests
