#pragma once

#include <cstdint>
#include <format>

#include "rei/core/detail/formatters.hpp"

namespace rei::net {
    enum class transport_protocol : std::int32_t {
        tcp = 1,
        udp,
        sctp,
    };

    enum class communication_domain : std::int32_t {
        ipv4 = 1,
        ipv6,
    };

    enum class shutdown_mode : std::int32_t {
        receive,
        send,
        both,
    };
} // namespace rei::net

template <> struct std::formatter<rei::net::transport_protocol> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::net::communication_domain> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::net::shutdown_mode> : rei::core::detail::enum_formatter {};
