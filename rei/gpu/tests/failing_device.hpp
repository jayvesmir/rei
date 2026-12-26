#pragma once

#include <cstdint>
#include <memory>

namespace rei::gpu::tests {
    enum class last_signal {
        missing,
        early,
    };

    struct planned_failure;

    class failing_device {
      private:
        std::shared_ptr<tests::planned_failure> m_failure;
        std::shared_ptr<void> m_handle;

      public:
        failing_device(std::uint32_t failing_submission, tests::last_signal signal);

        auto fail() const -> void;

        [[nodiscard]] auto handle() const noexcept -> void*;
    };
} // namespace rei::gpu::tests
