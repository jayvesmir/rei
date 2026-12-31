#pragma once

#include <algorithm>
#include <chrono>
#include <expected>
#include <format>
#include <future>
#include <optional>
#include <stop_token>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/error_code.hpp"

namespace rei::net::backend::detail {
    inline constexpr std::chrono::milliseconds lookup_slice{250};

    template <typename Lookup>
    auto look_up_until(const net::ip_endpoint& endpoint, Lookup lookup,
                       std::optional<std::chrono::steady_clock::time_point> until,
                       const std::stop_token& stop) -> std::invoke_result_t<Lookup, const net::ip_endpoint&> {
        using result = std::invoke_result_t<Lookup, const net::ip_endpoint&>;

        std::packaged_task<auto()->result> task{
            [endpoint, lookup = std::move(lookup)] -> result { return lookup(endpoint); }};
        auto found = task.get_future();

#if defined(__cpp_exceptions)
        try {
#endif
            std::thread{std::move(task)}.detach();
#if defined(__cpp_exceptions)
        } catch (const std::system_error& error) {
            return std::unexpected(rei::error{error.code(), "failed to start a name lookup"});
        }
#endif

        const auto end = until.value_or(std::chrono::steady_clock::time_point::max());
        while (!stop.stop_requested()) {
            const auto wake = std::min(end, std::chrono::steady_clock::now() + detail::lookup_slice);
            if (found.wait_until(wake) == std::future_status::ready) {
                return found.get();
            }
            if (wake == end) {
                return std::unexpected(
                    rei::error{net::make_error_code(net::error_code::timed_out),
                               std::format("failed to resolve [{}]:{}", endpoint.address, endpoint.port)});
            }
        }

        return std::unexpected(
            rei::error{std::make_error_code(std::errc::operation_canceled),
                       std::format("failed to resolve [{}]:{}", endpoint.address, endpoint.port)});
    }
} // namespace rei::net::backend::detail
