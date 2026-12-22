#include "rei/log/detail/deliver.hpp"

#include <expected>
#include <span>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/log/detail/report.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::detail {
    namespace {
        thread_local auto inside = false;
    } // namespace

    inside_sink::inside_sink() noexcept : m_outer(std::exchange(inside, true)) {}

    inside_sink::~inside_sink() {
        inside = m_outer;
    }

    auto inside_sink::active() noexcept -> bool {
        return inside;
    }

    auto fail(const rei::error& error, const detail::error_handler& on_error) noexcept -> void {
        if (!on_error) {
            detail::report(error);
            return;
        }

        [[maybe_unused]] const auto told = detail::guarded([&] -> std::expected<void, rei::error> {
            on_error(error);
            return {};
        });
    }

    auto deliver(std::span<const log::any_sink> sinks, const log::record& record,
                 const detail::error_handler& on_error) noexcept -> void {
        if (detail::inside_sink::active()) {
            detail::report(record);
            return;
        }

        for (const auto& sink : sinks) {
            const auto written =
                detail::guarded([&] -> std::expected<void, rei::error> { return sink.write(record); });
            if (!written) {
                detail::fail(written.error(), on_error);
            }
        }
    }

    auto flush(std::span<const log::any_sink> sinks, const detail::error_handler& on_error) noexcept
        -> std::expected<void, rei::error> {
        if (detail::inside_sink::active()) {
            return {};
        }

        auto flushed = std::expected<void, rei::error>{};
        for (const auto& sink : sinks) {
            auto each = detail::guarded([&] -> std::expected<void, rei::error> { return sink.flush(); });
            if (each) {
                continue;
            }

            detail::fail(each.error(), on_error);
            if (flushed) {
                flushed = std::move(each);
            }
        }

        return flushed;
    }
} // namespace rei::log::detail
