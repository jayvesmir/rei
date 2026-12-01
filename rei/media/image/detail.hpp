#pragma once

#include <cstddef>
#include <optional>

#include "rei/media/image/core.hpp"

namespace rei::media::detail {
    [[nodiscard]] auto required_bytes(const media::image_info& info,
                                      std::optional<std::size_t> stride) noexcept
        -> std::optional<std::size_t>;
    auto transfer(const media::const_pixels& source, const media::pixels& destination,
                  media::orientation orientation) noexcept -> void;
} // namespace rei::media::detail
