#pragma once

#include <concepts>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log {
    struct async_options {
        std::size_t capacity_bytes{1024uz * 1024};
        std::function<auto(const rei::error&)->void> on_error{};
    };

    namespace detail {
#if defined(__wasm__)
        template <typename> inline constexpr auto has_threads = false;
#else
        template <typename> inline constexpr auto has_threads = true;
#endif
    } // namespace detail

    class async {
      private:
        struct worker;

        std::shared_ptr<async::worker> m_worker;

        static auto _start(log::async_options options, std::vector<log::any_sink> sinks)
            -> std::shared_ptr<async::worker>;

      public:
        template <log::sink... Sinks>
        explicit async(log::async_options options, Sinks... sinks)
            : async(std::move(options), std::vector<log::any_sink>{log::any_sink{std::move(sinks)}...}) {}

        template <std::same_as<log::any_sink> Sink>
        explicit async(log::async_options options, std::vector<Sink> sinks)
            : m_worker(_start(std::move(options), std::move(sinks))) {
            static_assert(detail::has_threads<Sink>, "rei::log::async needs a thread and this target has "
                                                     "none: give the logger the sinks themselves");
        }

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error>;
        [[nodiscard]] auto flush() const -> std::expected<void, rei::error>;
    };
} // namespace rei::log
