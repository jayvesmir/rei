#pragma once

#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>

namespace rei::net {
    struct ip_endpoint {
        std::string address;
        std::uint16_t port{};

        auto operator==(const ip_endpoint&) const -> bool = default;
    };

    struct datagram_result {
        std::size_t size{};
        net::ip_endpoint origin;
    };
} // namespace rei::net

template <> struct std::formatter<rei::net::ip_endpoint> : std::formatter<std::string_view> {
    template <typename Context>
    auto format(const rei::net::ip_endpoint& endpoint, Context& context) const -> typename Context::iterator {
        const auto text = endpoint.address.contains(':')
                              ? std::format("[{}]:{}", endpoint.address, endpoint.port)
                              : std::format("{}:{}", endpoint.address, endpoint.port);
        return std::formatter<std::string_view>::format(text, context);
    }
};
