#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media::detail {
    template <typename ValueType>
    [[nodiscard]] auto big_endian(std::span<const std::byte> bytes, std::size_t offset) noexcept
        -> ValueType {
        auto value = ValueType{};
        for (const auto byte : bytes.subspan(offset, sizeof(ValueType))) {
            value = static_cast<ValueType>((value << 8) | std::to_integer<ValueType>(byte));
        }

        return value;
    }

    [[nodiscard]] auto printable(std::span<const std::byte> bytes) -> std::string;
    [[nodiscard]] auto with_colour(const media::frame_info& frames, std::array<std::uint64_t, 3> points,
                                   bool full) noexcept -> std::optional<media::frame_info>;
    [[nodiscard]] auto frame_format_of(std::string_view codec, std::span<const std::byte> record)
        -> std::expected<media::frame_format, rei::error>;
} // namespace rei::media::detail
