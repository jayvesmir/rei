#pragma once

#include <concepts>
#include <expected>
#include <memory>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    template <typename Sink>
    concept sink = std::movable<Sink> && requires(Sink& sink, const log::record& record) {
        { sink.write(record) } -> std::same_as<std::expected<void, rei::error>>;
        { sink.flush() } -> std::same_as<std::expected<void, rei::error>>;
    };

    namespace detail {
        class erased_sink {
          private:
          public:
            erased_sink() = default;
            erased_sink(const erased_sink&) = delete;
            erased_sink(erased_sink&&) = delete;
            auto operator=(const erased_sink&) -> erased_sink& = delete;
            auto operator=(erased_sink&&) -> erased_sink& = delete;
            virtual ~erased_sink() = default;

            [[nodiscard]] virtual auto write(const log::record& record)
                -> std::expected<void, rei::error> = 0;
            [[nodiscard]] virtual auto flush() -> std::expected<void, rei::error> = 0;
        };

        template <typename Sink> class held_sink final : public detail::erased_sink {
          private:
            Sink m_sink;

          public:
            explicit held_sink(Sink sink) : m_sink(std::move(sink)) {}

            [[nodiscard]] auto write(const log::record& record) -> std::expected<void, rei::error> override {
                return m_sink.write(record);
            }

            [[nodiscard]] auto flush() -> std::expected<void, rei::error> override { return m_sink.flush(); }
        };
    } // namespace detail

    class any_sink {
      private:
        std::shared_ptr<detail::erased_sink> m_sink;

      public:
        template <typename Sink>
            requires(!std::same_as<Sink, any_sink>) && log::sink<Sink>
        any_sink(Sink sink) : m_sink(std::make_shared<detail::held_sink<Sink>>(std::move(sink))) {}

        [[nodiscard]] auto write(const log::record& record) const -> std::expected<void, rei::error> {
            return m_sink->write(record);
        }

        [[nodiscard]] auto flush() const -> std::expected<void, rei::error> { return m_sink->flush(); }
    };
} // namespace rei::log
