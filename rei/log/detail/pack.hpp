#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "rei/log/record.hpp"

namespace rei::log::detail {
    struct unpacked {
        log::record record;
        std::size_t size;
    };

    [[nodiscard]] auto packed_size(const log::record& record) noexcept -> std::size_t;
    auto pack(const log::record& record, std::span<std::byte> out) noexcept -> void;
    [[nodiscard]] auto unpack(std::span<const std::byte> bytes, std::vector<log::named_value>& fields)
        -> detail::unpacked;
} // namespace rei::log::detail
