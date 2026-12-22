#include "rei/log/detail/report.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <tuple>

#include "rei/core/error.hpp"
#include "rei/log/console.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/record.hpp"

namespace rei::log::detail {
    namespace {
        using time_point = std::chrono::steady_clock::time_point;

        constexpr auto quiet_time = std::chrono::seconds{5};

        constinit auto next_error = std::atomic<time_point>{time_point::min()};
        constinit auto skipped_errors = std::atomic<std::uint64_t>{};
    } // namespace

    auto report(const rei::error& error) noexcept -> void {
        const auto now = std::chrono::steady_clock::now();
        auto next = next_error.load(std::memory_order_relaxed);
        if (now < next ||
            !next_error.compare_exchange_strong(next, now + quiet_time, std::memory_order_relaxed)) {
            skipped_errors.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        const auto skipped = skipped_errors.exchange(0, std::memory_order_relaxed);
        std::ignore = detail::guarded([&] -> std::expected<void, rei::error> {
            auto message = std::string{};
            detail::append_value_text(message,
                                      log::error_value{.code = error.code(), .detail = error.detail()});
            const auto fields = std::array{log::named_value{.name = "skipped", .value = skipped}};

            return log::console{}.write({
                .level = log::level::error,
                .logger = "rei::log",
                .message = message,
                .fields = std::span{fields}.first(skipped == 0 ? 0 : 1),
                .location = error.location(),
            });
        });
    }

    auto report(const log::record& record) noexcept -> void {
        std::ignore =
            detail::guarded([&] -> std::expected<void, rei::error> { return log::console{}.write(record); });
    }
} // namespace rei::log::detail
