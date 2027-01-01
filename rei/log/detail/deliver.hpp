#pragma once

#include <exception>
#include <expected>
#include <functional>
#include <span>
#include <system_error>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::detail {
    using error_handler = std::function<auto(const rei::error&)->void>;

    class inside_sink {
      private:
        bool m_outer;

      public:
        inside_sink() noexcept;
        inside_sink(const inside_sink&) = delete;
        inside_sink(inside_sink&&) = delete;
        auto operator=(const inside_sink&) -> inside_sink& = delete;
        auto operator=(inside_sink&&) -> inside_sink& = delete;
        ~inside_sink();

        [[nodiscard]] static auto active() noexcept -> bool;
    };

    template <typename Call>
    [[nodiscard]] auto guarded(Call&& call) noexcept -> std::expected<void, rei::error> {
        const auto inside = detail::inside_sink{};

#if defined(__cpp_exceptions)
        try {
            return std::invoke(std::forward<Call>(call));
        } catch (const std::system_error& failed) {
            return std::unexpected(rei::error{failed.code(), failed.what()});
        } catch (const std::exception& failed) {
            return std::unexpected(rei::error{core::error_code::unknown, failed.what()});
        } catch (...) {
            return std::unexpected(
                rei::error{core::error_code::unknown, "an exception that is no std::exception"});
        }
#else
        return std::invoke(std::forward<Call>(call));
#endif
    }

    auto fail(const rei::error& error, const detail::error_handler& on_error) noexcept -> void;
    auto deliver(std::span<const log::any_sink> sinks, const log::record& record,
                 const detail::error_handler& on_error) noexcept -> void;
    [[nodiscard]] auto flush(std::span<const log::any_sink> sinks,
                             const detail::error_handler& on_error) noexcept
        -> std::expected<void, rei::error>;
} // namespace rei::log::detail
