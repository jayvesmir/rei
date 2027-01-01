#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <list>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/url.hpp"
#include "rei/core/version.hpp"
#include "rei/log/otlp.hpp"
#include "rei/log/record.hpp"
#include "rei/net/http/client.hpp"

namespace rei::log::detail {
    inline constexpr auto protobuf_type = std::string_view{"application/x-protobuf"};
    inline constexpr auto json_type = std::string_view{"application/json"};
    inline constexpr auto wait_past_the_end = std::chrono::milliseconds{1000};

    [[nodiscard]] inline auto rei_version() -> std::string {
        return std::format("{}.{}.{}", REI_VERSION_MAJOR, REI_VERSION_MINOR, REI_VERSION_PATCH);
    }

    namespace wire {
        struct field {
            std::uint32_t number;
            std::string_view name;
        };

        inline constexpr auto resource_logs = field{.number = 1, .name = "resourceLogs"};
        inline constexpr auto resource = field{.number = 1, .name = "resource"};
        inline constexpr auto scope_logs = field{.number = 2, .name = "scopeLogs"};
        inline constexpr auto resource_attributes = field{.number = 1, .name = "attributes"};
        inline constexpr auto scope = field{.number = 1, .name = "scope"};
        inline constexpr auto log_records = field{.number = 2, .name = "logRecords"};
        inline constexpr auto scope_name = field{.number = 1, .name = "name"};

        inline constexpr auto time_unix_nano = field{.number = 1, .name = "timeUnixNano"};
        inline constexpr auto severity_number = field{.number = 2, .name = "severityNumber"};
        inline constexpr auto severity_text = field{.number = 3, .name = "severityText"};
        inline constexpr auto body = field{.number = 5, .name = "body"};
        inline constexpr auto record_attributes = field{.number = 6, .name = "attributes"};
        inline constexpr auto observed_time_unix_nano = field{.number = 11, .name = "observedTimeUnixNano"};

        inline constexpr auto key = field{.number = 1, .name = "key"};
        inline constexpr auto value = field{.number = 2, .name = "value"};
        inline constexpr auto string_value = field{.number = 1, .name = "stringValue"};
        inline constexpr auto bool_value = field{.number = 2, .name = "boolValue"};
        inline constexpr auto int_value = field{.number = 3, .name = "intValue"};
        inline constexpr auto double_value = field{.number = 4, .name = "doubleValue"};

        inline constexpr auto partial_success = field{.number = 1, .name = "partialSuccess"};
        inline constexpr auto rejected_log_records = field{.number = 1, .name = "rejectedLogRecords"};
    } // namespace wire

    class protobuf_writer {
      private:
        std::string m_out;

        auto _open(wire::field field) -> std::size_t;
        auto _close(std::size_t begin) -> void;

      public:
        protobuf_writer();

        auto text(wire::field field, std::string_view text) -> void;
        auto boolean(wire::field field, bool flag) -> void;
        auto integer(wire::field field, std::int64_t number) -> void;
        auto enumerator(wire::field field, std::uint32_t number) -> void;
        auto fixed(wire::field field, std::uint64_t number) -> void;
        auto floating(wire::field field, double number) -> void;
        auto encoded_message(wire::field field, std::string_view encoded) -> void;
        auto encoded_item(wire::field field, std::string_view encoded) -> void;

        template <typename Fill> auto message(wire::field field, const Fill& fill) -> void {
            const auto begin = _open(field);
            fill();
            _close(begin);
        }

        template <typename Fill> auto item(wire::field field, const Fill& fill) -> void {
            message(field, fill);
        }

        template <typename Fill> auto list(wire::field /*field*/, const Fill& fill) -> void { fill(); }

        auto finish() && -> std::string;
    };

    class json_writer {
      private:
        std::string m_out;

        auto _separate() -> void;
        auto _name(wire::field field) -> void;

      public:
        json_writer();

        auto text(wire::field field, std::string_view text) -> void;
        auto boolean(wire::field field, bool flag) -> void;
        auto integer(wire::field field, std::int64_t number) -> void;
        auto enumerator(wire::field field, std::uint32_t number) -> void;
        auto fixed(wire::field field, std::uint64_t number) -> void;
        auto floating(wire::field field, double number) -> void;
        auto encoded_message(wire::field field, std::string_view encoded) -> void;
        auto encoded_item(wire::field field, std::string_view encoded) -> void;

        template <typename Fill> auto message(wire::field field, const Fill& fill) -> void {
            _name(field);
            m_out += '{';
            fill();
            m_out += '}';
        }

        template <typename Fill> auto item(wire::field /*field*/, const Fill& fill) -> void {
            _separate();
            m_out += '{';
            fill();
            m_out += '}';
        }

        template <typename Fill> auto list(wire::field field, const Fill& fill) -> void {
            _name(field);
            m_out += '[';
            fill();
            m_out += ']';
        }

        auto finish() && -> std::string;
    };

    [[nodiscard]] auto read_protobuf_rejections(std::string_view answer) -> std::optional<std::int64_t>;
    [[nodiscard]] auto read_json_rejections(std::string_view answer) -> std::optional<std::int64_t>;

    [[nodiscard]] auto check_endpoint(std::string_view text) -> std::expected<core::url, rei::error>;

    struct queued_record {
        std::optional<std::string> logger;
        std::string encoded;
    };

    class exporter {
      private:
        struct flush_call {
            std::uint64_t until;
            std::expected<void, rei::error> result;
        };

        log::otlp_options m_options;
        std::string m_resource;
        net::http::client m_client;
        std::atomic<log::level> m_level;
        std::minstd_rand m_random{std::random_device{}()};

        std::mutex m_mutex;
        std::condition_variable m_woken;
        std::condition_variable m_settling;
        std::deque<detail::queued_record> m_queue;
        std::list<exporter::flush_call> m_flushes;
        std::uint64_t m_accepted{};
        std::uint64_t m_settled{};
        std::uint64_t m_due{};
        std::uint64_t m_dropped{};
        std::optional<std::chrono::steady_clock::time_point> m_end;
        std::thread::id m_thread;
        bool m_telling{};
        bool m_abandoned{};
        bool m_ended{};

        [[nodiscard]] auto _is_due() const noexcept -> bool;
        auto _tell(const rei::error& error) -> void;
        [[nodiscard]] auto _export(std::vector<detail::queued_record>& records)
            -> std::expected<void, rei::error>;
        [[nodiscard]] auto _send(const net::http::client_request& request, std::size_t records)
            -> std::expected<void, rei::error>;
        auto _pause(std::chrono::nanoseconds time) -> std::optional<std::chrono::steady_clock::time_point>;

      public:
        explicit exporter(log::otlp_options options);

        [[nodiscard]] auto level() const noexcept -> log::level;
        auto level(log::level level) noexcept -> void;

        auto write(const log::record& record) -> void;
        [[nodiscard]] auto flush() -> std::expected<void, rei::error>;

        auto run() -> void;
        auto end() -> bool;
    };
} // namespace rei::log::detail
