#pragma once

#include <cstdint>

namespace rei::log::detail {
    [[nodiscard]] auto thread_id() noexcept -> std::uint64_t;
} // namespace rei::log::detail
