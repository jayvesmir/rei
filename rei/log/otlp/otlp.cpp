#include "rei/log/otlp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/url.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/program_name.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/otlp/detail.hpp"
#include "rei/log/record.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/client.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/tls.hpp"

namespace rei::log {
    namespace detail {
        namespace {
            using namespace std::chrono_literals;

            inline constexpr auto wait_past_the_end = 1s;
            inline constexpr auto largest_answer = std::uint64_t{4} * 1024 * 1024;
            inline constexpr auto severity_numbers = std::to_array<std::uint32_t>({1, 5, 9, 13, 17, 21});

            template <typename Writer>
            auto write_value(Writer& out, wire::field field, const log::value& value) -> void {
                out.message(field, [&] -> void {
                    std::visit(
                        [&out](const auto& held) -> void {
                            using type = std::remove_cvref_t<decltype(held)>;
                            if constexpr (std::same_as<type, bool>) {
                                out.boolean(wire::bool_value, held);
                            } else if constexpr (std::floating_point<type>) {
                                out.floating(wire::double_value, held);
                            } else if constexpr (std::same_as<type, std::string_view>) {
                                out.text(wire::string_value, held);
                            } else {
                                if constexpr (std::integral<type>) {
                                    if (std::in_range<std::int64_t>(held)) {
                                        out.integer(wire::int_value, static_cast<std::int64_t>(held));
                                        return;
                                    }
                                }

                                auto text = std::string{};
                                detail::append_value_text(text, held);
                                out.text(wire::string_value, text);
                            }
                        },
                        value);
                });
            }

            template <typename Writer>
            auto write_attribute(Writer& out, wire::field attributes, std::string_view name,
                                 const log::value& value) -> void {
                out.item(attributes, [&] -> void {
                    out.text(wire::key, name);
                    write_value(out, wire::value, value);
                });
            }

            template <typename Writer> auto write_record(Writer& out, const log::record& record) -> void {
                const auto time =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(record.time.time_since_epoch());
                const auto unix_time = static_cast<std::uint64_t>(std::max(time, 0ns).count());

                out.fixed(wire::time_unix_nano, unix_time);
                out.enumerator(wire::severity_number, severity_numbers[std::to_underlying(record.level)]);
                out.text(wire::severity_text, to_string(record.level));
                write_value(out, wire::body, record.message);
                out.list(wire::record_attributes, [&] -> void {
                    for (const auto& field : record.fields) {
                        write_attribute(out, wire::record_attributes, field.name, field.value);
                    }

                    const auto add = [&](std::string_view name, const log::value& value) -> void {
                        if (!std::ranges::contains(record.fields, name, &log::named_value::name)) {
                            write_attribute(out, wire::record_attributes, name, value);
                        }
                    };
                    add("thread.id", record.thread);
                    if (record.location) {
                        add("code.file.path", std::string_view{record.location->file_name()});
                        add("code.line.number", std::uint64_t{record.location->line()});

                        const auto function = detail::function_name(record.location->function_name());
                        if (!function.empty()) {
                            add("code.function.name", function);
                        }
                    }

                    const auto failed = std::ranges::find_if(record.fields, [](const auto& field) -> bool {
                        return std::holds_alternative<log::error_value>(field.value);
                    });
                    if (failed != record.fields.end()) {
                        const auto& code = std::get<log::error_value>(failed->value).code;
                        const auto type = std::format("{}:{}", code.category().name(), code.value());
                        auto message = std::string{};
                        detail::append_value_text(message, failed->value);

                        add("exception.type", std::string_view{type});
                        add("exception.message", std::string_view{message});
                    }
                });
                out.fixed(wire::observed_time_unix_nano, unix_time);
            }

            template <typename Writer>
            auto write_resource(Writer& out, const log::otlp_options& options) -> void {
                const auto program = detail::program_name();
                auto attributes = std::vector<std::pair<std::string, std::string>>{
                    {"service.name", program ? "unknown_service:" + *program : "unknown_service"},
                    {"telemetry.sdk.language", "cpp"},
                    {"telemetry.sdk.name", "rei"},
                    {"telemetry.sdk.version", std::string{rei_version}},
                };
                const auto put = [&attributes](const std::string& name, const std::string& text) -> void {
                    const auto same =
                        std::ranges::find(attributes, name, &std::pair<std::string, std::string>::first);
                    if (same == attributes.end()) {
                        attributes.emplace_back(name, text);
                    } else {
                        same->second = text;
                    }
                };
                for (const auto& [name, text] : options.resource) {
                    put(name, text);
                }
                if (options.service) {
                    put("service.name", *options.service);
                }

                out.list(wire::resource_attributes, [&] -> void {
                    for (const auto& [name, text] : attributes) {
                        write_attribute(out, wire::resource_attributes, name, std::string_view{text});
                    }
                });
            }

            template <typename Writer>
            auto write_request(Writer& out, std::string_view resource,
                               std::span<const detail::queued_record> records) -> void {
                const auto same_logger = [](const auto& left, const auto& right) -> bool {
                    return left.logger == right.logger;
                };
                const auto write_scope = [&out](const auto& scope) -> void {
                    if (const auto& logger = scope.front().logger) {
                        out.message(wire::scope, [&] -> void { out.text(wire::scope_name, *logger); });
                    }
                    out.list(wire::log_records, [&] -> void {
                        for (const auto& record : scope) {
                            out.encoded_item(wire::log_records, record.encoded);
                        }
                    });
                };

                out.list(wire::resource_logs, [&] -> void {
                    out.item(wire::resource_logs, [&] -> void {
                        out.encoded_message(wire::resource, resource);
                        out.list(wire::scope_logs, [&] -> void {
                            for (const auto& scope : records | std::views::chunk_by(same_logger)) {
                                out.item(wire::scope_logs, [&] -> void { write_scope(scope); });
                            }
                        });
                    });
                });
            }

            template <typename Write>
            auto encode(log::otlp_encoding encoding, const Write& write) -> std::string {
                if (encoding == otlp_encoding::json) {
                    auto out = detail::json_writer{};
                    write(out);
                    return std::move(out).finish();
                }

                auto out = detail::protobuf_writer{};
                write(out);
                return std::move(out).finish();
            }
        } // namespace

        auto check_endpoint(std::string_view text) -> std::expected<core::url, rei::error> {
            auto url = core::url::make(text);
            if (!url) {
                return url;
            }
            if (url->scheme() != "http" && url->scheme() != "https") {
                return std::unexpected(
                    rei::error{core::error_code::not_supported, "neither an http nor an https URL"});
            }
            if (!url->username().empty() || !url->password().empty()) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a URL with credentials, use a header"});
            }

            return url;
        }

        exporter::exporter(log::otlp_options options)
            : m_options(std::move(options)),
              m_resource(
                  encode(m_options.encoding, [this](auto& out) -> void { write_resource(out, m_options); })),
              m_client(m_options.client), m_level(m_options.level) {}

        auto exporter::level() const noexcept -> log::level {
            return m_level.load(std::memory_order_relaxed);
        }

        auto exporter::level(log::level level) noexcept -> void {
            m_level.store(level, std::memory_order_relaxed);
        }

        auto exporter::write(const log::record& record) -> void {
            auto queued = detail::queued_record{
                .logger = record.logger.transform(
                    [](std::string_view name) -> std::string { return std::string{name}; }),
                .encoded =
                    encode(m_options.encoding, [&record](auto& out) -> void { write_record(out, record); }),
            };

            {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_queue.size() >= m_options.queue) {
                    m_dropped++;
                    return;
                }

                m_queue.push_back(std::move(queued));
                m_accepted++;
                if (record.level >= log::level::error) {
                    m_due = m_accepted;
                }
                if (m_queue.size() > 1 && !_is_due()) {
                    return;
                }
            }
            m_woken.notify_one();
        }

        auto exporter::flush() -> std::expected<void, rei::error> {
            auto lock = std::unique_lock{m_mutex};
            if (m_settled == m_accepted || m_thread == std::this_thread::get_id()) {
                return {};
            }

            m_due = m_accepted;
            const auto call =
                m_flushes.insert(m_flushes.end(), exporter::flush_call{.until = m_accepted, .result = {}});
            m_woken.notify_one();
            m_settling.wait(lock, [this, &call] -> bool { return m_settled >= call->until; });

            auto result = std::move(call->result);
            m_flushes.erase(call);
            return result;
        }

        auto exporter::run() -> void {
            auto lock = std::unique_lock{m_mutex};
            m_thread = std::this_thread::get_id();

            while (true) {
                m_woken.wait(lock, [this] -> bool { return !m_queue.empty() || m_end; });
                m_woken.wait_until(lock, net::http::deadline_after(m_options.delay),
                                   [this] -> bool { return _is_due(); });
                if (m_queue.empty()) {
                    break;
                }

                const auto size = std::min(m_queue.size(), m_options.batch);
                const auto end = std::next(m_queue.begin(), static_cast<std::ptrdiff_t>(size));
                auto records = std::vector<detail::queued_record>{std::make_move_iterator(m_queue.begin()),
                                                                  std::make_move_iterator(end)};
                m_queue.erase(m_queue.begin(), end);
                const auto dropped = std::exchange(m_dropped, 0);
                lock.unlock();

                if (dropped > 0) {
                    _tell(rei::error{log::error_code::lines_dropped,
                                     std::format("{}, the queue was full", dropped)});
                }
                const auto sent =
                    detail::guarded([&] -> std::expected<void, rei::error> { return _export(records); });
                if (!sent) {
                    _tell(sent.error());
                }

                lock.lock();
                for (auto& call : m_flushes) {
                    if (call.result && call.until > m_settled) {
                        call.result = sent;
                    }
                }
                m_settled += size;
                m_settling.notify_all();
            }

            m_ended = true;
            m_settling.notify_all();
        }

        auto exporter::end() -> bool {
            auto lock = std::unique_lock{m_mutex};
            m_end = net::http::deadline_after(m_options.timeout);
            m_woken.notify_one();
            if (m_thread == std::this_thread::get_id()) {
                m_abandoned = true;
                return false;
            }

            const auto ended = [this] -> bool { return m_ended; };
            if (m_settling.wait_until(lock, *m_end, ended) ||
                m_settling.wait_for(lock, wait_past_the_end, ended)) {
                return true;
            }

            m_abandoned = true;
            m_settling.wait(lock, [this] -> bool { return !m_telling; });
            const auto unsettled = m_accepted - m_settled;
            lock.unlock();
            detail::fail(rei::error{log::error_code::export_failed,
                                    std::format("{0} of {0} records, not sent before the end", unsettled)},
                         m_options.on_error);
            m_options.on_error = nullptr;
            return false;
        }

        auto exporter::_is_due() const noexcept -> bool {
            return m_end || m_due > m_settled || m_queue.size() >= std::min(m_options.batch, m_options.queue);
        }

        auto exporter::_tell(const rei::error& error) -> void {
            {
                const auto lock = std::scoped_lock{m_mutex};
                if (m_abandoned) {
                    return;
                }
                m_telling = true;
            }
            detail::fail(error, m_options.on_error);
            {
                const auto lock = std::scoped_lock{m_mutex};
                m_telling = false;
            }
            m_settling.notify_all();
        }

        auto exporter::_export(std::vector<detail::queued_record>& records)
            -> std::expected<void, rei::error> {
            std::ranges::stable_sort(records, {}, &detail::queued_record::logger);
            const auto body = encode(m_options.encoding,
                                     [&](auto& out) -> void { write_request(out, m_resource, records); });

            auto request = net::http::client_request{
                .method = "POST",
                .url = m_options.endpoint,
                .headers = {},
                .body = {},
            };
            request.headers.add("Content-Type",
                                m_options.encoding == otlp_encoding::json ? json_type : protobuf_type);
            if (m_options.gzip) {
                auto packed =
                    crypto::compress<crypto::compression_format::gzip>(std::as_bytes(std::span{body}));
                if (!packed) {
                    return std::unexpected(std::move(packed).error());
                }

                request.headers.add("Content-Encoding", "gzip");
                request.body = std::move(*packed);
            } else {
                request.body = body;
            }

            return _send(request, records.size());
        }

        auto exporter::_pause(std::chrono::nanoseconds time)
            -> std::optional<std::chrono::steady_clock::time_point> {
            auto lock = std::unique_lock{m_mutex};
            m_woken.wait_for(lock, time, [this] -> bool { return m_end.has_value(); });
            return m_end;
        }
    } // namespace detail

    struct otlp::state {
        std::shared_ptr<detail::exporter> exporter;
        std::thread thread;

        ~state() {
            if (!thread.joinable()) {
                return;
            }

            if (exporter->end()) {
                thread.join();
            } else {
                thread.detach();
            }
        }
    };

    otlp::otlp(std::shared_ptr<otlp::state> state) noexcept : m_state(std::move(state)) {}

    auto otlp::make(log::otlp_options options) -> std::expected<log::otlp, rei::error> {
        const auto endpoint = detail::check_endpoint(options.endpoint);
        if (!endpoint) {
            return std::unexpected(
                rei::error{endpoint.error().code(), "endpoint: " + endpoint.error().detail()});
        }
        if (options.queue == 0 || options.batch == 0 || options.timeout.count() <= 0) {
            return std::unexpected(rei::error{core::error_code::invalid_argument,
                                              "queue, batch and timeout have to be above zero"});
        }

        auto& client = options.client;
        if (client.timeout) {
            return std::unexpected(rei::error{core::error_code::invalid_argument,
                                              "client.timeout has to be unset, timeout takes its place"});
        }
        if (client.max_redirects != 0) {
            return std::unexpected(
                rei::error{core::error_code::invalid_argument,
                           "client.max_redirects has to be 0, a redirected request loses its records"});
        }

        client.timeout = options.timeout;
        client.max_body_size =
            std::min(client.max_body_size.value_or(detail::largest_answer), detail::largest_answer);
        if (!client.headers.find("User-Agent")) {
            client.headers.add("User-Agent", std::format("rei-OTLP-Exporter-Cpp/{}", detail::rei_version));
        }
        if (endpoint->scheme() == "https" && !client.tls) {
            auto connector = net::tls::roots::system().and_then(
                [](const net::tls::roots& roots) -> std::expected<net::tls::connector, rei::error> {
                    return net::tls::connector::make({.roots = roots, .application_protocols = {"http/1.1"}});
                });
            if (!connector) {
                return std::unexpected(std::move(connector).error());
            }

            client.tls = std::move(*connector);
        }

        auto state = std::make_shared<otlp::state>(std::make_shared<detail::exporter>(std::move(options)),
                                                   std::thread{});
        const auto started = detail::guarded([&state] -> std::expected<void, rei::error> {
            state->thread = std::thread{[exporter = state->exporter] -> void { exporter->run(); }};
            return {};
        });
        if (!started) {
            return std::unexpected(started.error());
        }

        return otlp{std::move(state)};
    }

    auto otlp::write(const log::record& record) const -> std::expected<void, rei::error> {
        if (record.level >= level()) {
            m_state->exporter->write(record);
        }

        return {};
    }

    auto otlp::flush() const -> std::expected<void, rei::error> {
        return m_state->exporter->flush();
    }

    auto otlp::level() const noexcept -> log::level {
        return m_state->exporter->level();
    }

    auto otlp::level(log::level level) const noexcept -> void {
        m_state->exporter->level(level);
    }
} // namespace rei::log
