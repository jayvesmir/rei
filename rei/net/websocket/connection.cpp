#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include <openssl/rand.h>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/utf8.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/transport.hpp"
#include "rei/net/websocket.hpp"
#include "rei/net/websocket/connection.hpp"
#include "rei/net/websocket/error_code.hpp"
#include "rei/net/websocket/protocol.hpp"

namespace rei::net::websocket {
    namespace {
        using namespace std::chrono_literals;
        using time_point = std::chrono::steady_clock::time_point;

        constexpr auto input_size = 16uz * 1024;
        constexpr auto frame_size = 64uz * 1024;
        constexpr auto stop_slice = 250ms;
        constexpr auto kept_message_capacity = 1024uz * 1024;

        auto later(time_point from, std::optional<std::chrono::milliseconds> delay)
            -> std::optional<time_point> {
            if (!delay) {
                return std::nullopt;
            }

            const auto latest = time_point::max();
            return *delay < std::chrono::floor<std::chrono::milliseconds>(latest - from) ? from + *delay
                                                                                         : latest;
        }

        auto earliest(std::optional<time_point> first, std::optional<time_point> second)
            -> std::optional<time_point> {
            if (!first || !second) {
                return first ? first : second;
            }

            return std::min(*first, *second);
        }
    } // namespace

    struct connection::state {
        net::any_stream stream;
        websocket::role role;
        websocket::connection_options options;
        std::optional<std::string> subprotocol;

        std::mutex read_mutex;
        std::vector<std::byte> input;
        std::size_t input_begin{};
        std::size_t input_end{};
        std::vector<std::byte> reply;
        std::vector<std::byte> message;
        bool assembled{};
        std::optional<websocket::data> leftover;
        std::optional<websocket::kind> chunked_read;
        time_point last_heard{std::chrono::steady_clock::now()};
        std::optional<time_point> ping_written;
        std::optional<std::chrono::milliseconds> timeout;
        std::optional<time_point> deadline;

        std::mutex mutex;
        std::condition_variable changed;
        websocket::protocol protocol;
        std::vector<std::byte> frame;
        bool frame_busy{};
        std::uint32_t control_waiting{};
        std::optional<std::thread::id> sender;
        std::optional<websocket::kind> chunked_send;
        std::optional<time_point> close_sent_at;
        std::optional<websocket::close_status> peer_close;
        bool stopping{};
        bool ended{};

        state(net::any_stream stream, websocket::role role, const websocket::connection_options& options,
              std::optional<std::string> subprotocol, std::optional<websocket::compression> compression)
            : stream(std::move(stream)), role(role), options(options), subprotocol(std::move(subprotocol)),
              protocol(role, options.max_message_size, compression) {}

        template <typename Generate>
        auto write_frame(bool control, Generate generate, std::optional<time_point> until = std::nullopt)
            -> std::expected<void, rei::error>;
        template <typename Ready>
        auto wait_changed(std::unique_lock<std::mutex>& lock, std::optional<time_point> until, Ready ready)
            -> bool;
        auto start_closing(const websocket::close_status& status,
                           std::optional<time_point> until = std::nullopt) -> std::expected<void, rei::error>;
        auto stop_sending(std::optional<time_point> until = std::nullopt) -> std::expected<void, rei::error>;
        auto take_slot(std::unique_lock<std::mutex>& lock, std::optional<time_point> until = std::nullopt)
            -> std::expected<void, rei::error>;
        auto release_slot() -> void;
        auto send_message(websocket::kind kind, std::span<const std::byte> bytes,
                          std::optional<std::chrono::milliseconds> timeout)
            -> std::expected<void, rei::error>;
        auto pull(std::optional<time_point> until) -> std::expected<websocket::data, rei::error>;
        auto finish() -> void;
        auto end() -> void;
    };

    template <typename Ready>
    auto connection::state::wait_changed(std::unique_lock<std::mutex>& lock, std::optional<time_point> until,
                                         Ready ready) -> bool {
        if (until) {
            return changed.wait_until(lock, *until, ready);
        }

        changed.wait(lock, ready);
        return true;
    }

    template <typename Generate>
    auto connection::state::write_frame(bool control, Generate generate, std::optional<time_point> until)
        -> std::expected<void, rei::error> {
        std::unique_lock lock{mutex};
        control_waiting += control ? 1 : 0;
        auto writable = wait_changed(
            lock, until, [&] -> bool { return ended || (!frame_busy && (control || control_waiting == 0)); });
        control_waiting -= control ? 1 : 0;

        if (writable && !ended && until) {
            frame_busy = true;
            lock.unlock();
            const auto ready = stream.socket().wait_writable(until);
            writable = ready || ready.error().code() != net::error_code::timed_out;
            lock.lock();
            frame_busy = false;
        }

        if (ended) {
            changed.notify_all();
            return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
        }
        if (!writable) {
            changed.notify_all();
            return std::unexpected(rei::error{std::make_error_code(std::errc::resource_unavailable_try_again),
                                              "the peer is behind, nothing was sent"});
        }

        frame.clear();
        auto generated = generate(frame);
        if (protocol.close_sent() && !close_sent_at) {
            close_sent_at = std::chrono::steady_clock::now();
        }
        if (!generated || frame.empty()) {
            changed.notify_all();
            return generated;
        }

        frame_busy = true;
        lock.unlock();

        std::expected<void, rei::error> sent;
        for (auto rest = std::span<const std::byte>{frame}; sent && !rest.empty();) {
            const auto written = until ? stream.send(rest, *until) : stream.send(rest);
            if (!written) {
                sent = std::unexpected(written.error());
            } else {
                rest = rest.subspan(*written);
            }
        }

        lock.lock();
        frame_busy = false;
        changed.notify_all();
        lock.unlock();

        if (!sent) {
            end();
        }

        return sent;
    }

    auto connection::state::start_closing(const websocket::close_status& status,
                                          std::optional<time_point> until)
        -> std::expected<void, rei::error> {
        return write_frame(
            true,
            [&](std::vector<std::byte>& out) -> std::expected<void, rei::error> {
                if (protocol.close_sent()) {
                    return {};
                }

                return protocol.write_close(status, out);
            },
            until);
    }

    auto connection::state::stop_sending(std::optional<time_point> until) -> std::expected<void, rei::error> {
        if (!options.stop.stop_requested()) {
            return {};
        }

        {
            const std::scoped_lock lock{mutex};
            stopping = true;
        }

        if (!start_closing({.code = close_code::going_away}, until)) {
            const std::scoped_lock lock{mutex};
            stopping = false;
        }

        return std::unexpected(rei::error{error_code::closed, "a stop was requested"});
    }

    auto connection::state::take_slot(std::unique_lock<std::mutex>& lock, std::optional<time_point> until)
        -> std::expected<void, rei::error> {
        const auto self = std::this_thread::get_id();
        if (sender == self) {
            return std::unexpected(rei::error{core::error_code::invalid_argument,
                                              "the calling thread has a chunked message open"});
        }

        const auto free =
            wait_changed(lock, until, [&] -> bool { return ended || protocol.close_sent() || !sender; });
        if (ended || protocol.close_sent()) {
            return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
        }
        if (!free) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::resource_unavailable_try_again),
                                              "another message is still being sent, nothing was sent"});
        }

        sender = self;
        return {};
    }

    auto connection::state::release_slot() -> void {
        const std::scoped_lock lock{mutex};
        sender.reset();
        chunked_send.reset();
        changed.notify_all();
    }

    auto connection::state::send_message(websocket::kind kind, std::span<const std::byte> bytes,
                                         std::optional<std::chrono::milliseconds> timeout)
        -> std::expected<void, rei::error> {
        const auto until = later(std::chrono::steady_clock::now(), timeout);
        if (auto stopped = stop_sending(until); !stopped) {
            return stopped;
        }

        {
            std::unique_lock lock{mutex};
            if (auto taken = take_slot(lock, until); !taken) {
                return taken;
            }
        }

        const auto& compression = protocol.compression();
        const auto compress = compression && bytes.size() >= compression->threshold;
        auto rest = bytes;
        auto first = true;
        do {
            const auto piece = rest.first(std::min(rest.size(), frame_size));
            rest = rest.subspan(piece.size());

            auto written = write_frame(
                false,
                [&](std::vector<std::byte>& out) -> std::expected<void, rei::error> {
                    if (protocol.close_sent()) {
                        return std::unexpected(rei::error{error_code::closed, "the connection is closing"});
                    }

                    return protocol.write(kind, piece, rest.empty(), out, compress);
                },
                until);
            if (!written) {
                if (!first && written.error().code() == std::errc::resource_unavailable_try_again) {
                    end();
                    written = std::unexpected(rei::error{net::error_code::timed_out,
                                                         "the peer took only a part of the message in time"});
                } else if (!first && written.error().code() != error_code::closed) {
                    (void)start_closing({.code = close_code::internal_error});
                    end();
                }

                release_slot();
                return written;
            }

            first = false;
        } while (!rest.empty());

        release_slot();
        return {};
    }

    auto connection::state::end() -> void {
        {
            const std::scoped_lock lock{mutex};
            ended = true;
            changed.notify_all();
        }

        (void)stream.socket().shutdown(net::shutdown_mode::both);
    }

    auto connection::state::finish() -> void {
        std::optional<time_point> until;
        {
            const std::scoped_lock lock{mutex};
            until = later(close_sent_at.value_or(std::chrono::steady_clock::now()), options.close_timeout);
        }

        if (role == websocket::role::server) {
            (void)stream.shutdown(net::shutdown_mode::send);
        }

        leftover.reset();
        input_begin = 0;
        input_end = 0;
        while (!until || std::chrono::steady_clock::now() < *until) {
            if (!stream.wait_readable(until) || !stream.receive(input)) {
                break;
            }
        }

        end();
    }

    auto connection::state::pull(std::optional<time_point> until)
        -> std::expected<websocket::data, rei::error> {
        while (true) {
            auto dropping = false;
            {
                std::unique_lock lock{mutex};
                if (ended) {
                    return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
                }

                const auto stop = options.stop.stop_requested() && !stopping;
                stopping = stopping || stop;
                dropping = stopping;
                lock.unlock();

                if (stop) {
                    (void)start_closing({.code = close_code::going_away});
                    continue;
                }
            }

            if (input_begin < input_end) {
                std::unique_lock lock{mutex};
                auto read =
                    protocol.read(std::span{input}.subspan(input_begin, input_end - input_begin), reply);
                if (protocol.close_sent() && !close_sent_at) {
                    close_sent_at = std::chrono::steady_clock::now();
                }

                const auto closing =
                    read && read->event && std::holds_alternative<websocket::close_status>(*read->event);
                if (closing) {
                    peer_close = std::get<websocket::close_status>(*read->event);
                    changed.notify_all();
                }
                lock.unlock();

                if (!reply.empty()) {
                    auto sent = write_frame(
                        true, [&](std::vector<std::byte>& out) -> std::expected<void, rei::error> {
                            out.swap(reply);
                            return {};
                        });
                    reply.clear();

                    if (!sent && read && !closing) {
                        return std::unexpected(sent.error());
                    }
                }

                if (!read) {
                    finish();
                    return std::unexpected(read.error());
                }

                input_begin += read->consumed;
                if (closing) {
                    finish();
                    return std::unexpected(rei::error{error_code::closed, "the closing handshake is over"});
                }
                if (read->event && !dropping) {
                    return std::get<websocket::data>(*read->event);
                }

                continue;
            }

            const auto now = std::chrono::steady_clock::now();
            std::optional<time_point> close_deadline;
            auto close_sent = false;
            {
                const std::scoped_lock lock{mutex};
                close_sent = protocol.close_sent();
                if (close_sent_at) {
                    close_deadline = later(*close_sent_at, options.close_timeout);
                }
            }

            if (close_deadline && now >= *close_deadline) {
                end();
                return std::unexpected(
                    rei::error{error_code::closed, "no close frame from the peer within close_timeout"});
            }

            if (until && now >= *until) {
                return std::unexpected(
                    rei::error{net::error_code::timed_out, "no message before the receive deadline"});
            }

            const auto pong_deadline =
                ping_written ? later(*ping_written, options.ping_timeout) : std::nullopt;
            std::optional<time_point> ping_due;
            if (!close_sent && !pong_deadline) {
                ping_due = later(ping_written.value_or(last_heard), options.ping_interval);
            }

            const auto silent = (pong_deadline && now >= *pong_deadline) || (ping_due && now >= *ping_due);
            auto wake = earliest(earliest(until, close_deadline), earliest(pong_deadline, ping_due));
            if (options.stop.stop_possible() && !close_sent) {
                wake = earliest(wake, now + stop_slice);
            }

            auto ready = stream.wait_readable(silent ? now : wake);
            if (!ready && ready.error().code() == net::error_code::timed_out) {
                if (!silent) {
                    continue;
                }

                if (pong_deadline) {
                    (void)start_closing({.code = close_code::internal_error});
                    end();
                    return std::unexpected(rei::error{
                        error_code::ping_timeout, "nothing arrived within ping_timeout of a keepalive ping"});
                }

                std::array<std::byte, 4> payload{};
                RAND_bytes(reinterpret_cast<std::uint8_t*>(payload.data()), payload.size());

                auto sent =
                    write_frame(true, [&](std::vector<std::byte>& out) -> std::expected<void, rei::error> {
                        if (protocol.close_sent()) {
                            return {};
                        }

                        return protocol.write_ping(payload, out);
                    });
                if (!sent) {
                    return std::unexpected(sent.error());
                }

                ping_written = std::chrono::steady_clock::now();
                continue;
            }

            input_begin = 0;
            input_end = 0;
            auto received = ready.and_then(
                [&] -> std::expected<std::size_t, rei::error> { return stream.receive(input); });
            if (!received) {
                {
                    const std::scoped_lock lock{mutex};
                    if (ended) {
                        return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
                    }
                }

                end();
                return std::unexpected(received.error());
            }

            input_end = *received;
            last_heard = std::chrono::steady_clock::now();
            ping_written.reset();
        }
    }

    connection::connection(std::unique_ptr<connection::state> state) noexcept : m_state(std::move(state)) {}

    connection::connection(connection&& other) noexcept = default;

    auto connection::operator=(connection&& other) noexcept -> connection& = default;

    connection::~connection() = default;

    auto connection::make(net::any_stream stream, std::vector<std::byte> buffered, websocket::role role,
                          const websocket::connection_options& options,
                          std::optional<std::string> subprotocol,
                          std::optional<websocket::compression> compression)
        -> std::expected<websocket::connection, rei::error> {
        if (compression) {
            if (auto checked = websocket::check_compression(*compression); !checked) {
                return std::unexpected(checked.error());
            }
        }

        if (auto limited = stream.set_timeout(options.io_timeout); !limited) {
            return std::unexpected(limited.error());
        }
        stream.set_deadline(std::nullopt);

        auto made = std::make_unique<connection::state>(std::move(stream), role, options,
                                                        std::move(subprotocol), compression);
        made->input = std::move(buffered);
        made->input_end = made->input.size();
        made->input.resize(std::max(made->input.size(), input_size));

        return connection{std::move(made)};
    }

    auto connection::receive() -> std::expected<websocket::message, rei::error> {
        auto& state = *m_state;
        std::unique_lock reading{state.read_mutex};

        auto received = [&] -> std::expected<websocket::message, rei::error> {
            {
                const std::scoped_lock lock{state.mutex};
                if (state.ended) {
                    return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
                }
            }

            if (state.chunked_read || state.leftover) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument,
                               "receive() while receive_chunk() has a message partly read"});
            }

            if (state.assembled) {
                state.assembled = false;
                state.message.clear();
                if (state.message.capacity() > kept_message_capacity) {
                    state.message.shrink_to_fit();
                }
            }

            const auto until =
                earliest(state.deadline, later(std::chrono::steady_clock::now(), state.timeout));
            while (true) {
                auto run = state.pull(until);
                if (!run) {
                    return std::unexpected(run.error());
                }

                state.message.insert(state.message.end(), run->bytes.begin(), run->bytes.end());
                if (run->last) {
                    state.assembled = true;
                    return websocket::message{.kind = run->kind, .bytes = state.message};
                }
            }
        }();

        reading.unlock();
        const std::scoped_lock lock{state.mutex};
        state.changed.notify_all();

        return received;
    }

    auto connection::send(std::string_view text, std::optional<std::chrono::milliseconds> timeout)
        -> std::expected<void, rei::error> {
        if (!core::utf8::is_valid(text)) {
            return std::unexpected(rei::error{core::error_code::invalid_argument, "text that isn't UTF-8"});
        }

        return m_state->send_message(websocket::kind::text, std::as_bytes(std::span{text}), timeout);
    }

    auto connection::send(std::span<const std::byte> bytes, std::optional<std::chrono::milliseconds> timeout)
        -> std::expected<void, rei::error> {
        return m_state->send_message(websocket::kind::binary, bytes, timeout);
    }

    auto connection::send(websocket::kind kind, const websocket::reader& reader)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        if (auto stopped = state.stop_sending(); !stopped) {
            return stopped;
        }

        {
            std::unique_lock lock{state.mutex};
            if (auto taken = state.take_slot(lock); !taken) {
                return taken;
            }
        }

        std::vector<std::byte> fill(frame_size);
        for (auto first = true;; first = false) {
            auto filled = reader(fill);
            if (filled && *filled > fill.size()) {
                filled = std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a reader returned more than its span"});
            }

            const auto last = filled && *filled < fill.size();
            auto written = filled.and_then([&](std::size_t size) -> std::expected<void, rei::error> {
                return state.write_frame(
                    false, [&](std::vector<std::byte>& out) -> std::expected<void, rei::error> {
                        if (state.protocol.close_sent()) {
                            return std::unexpected(
                                rei::error{error_code::closed, "the connection is closing"});
                        }

                        return state.protocol.write(kind, std::span{fill}.first(size), last, out, true);
                    });
            });

            if (!written) {
                const auto own_failure = !filled || written.error().code() != error_code::closed;
                if (!first && own_failure) {
                    (void)state.start_closing({.code = close_code::internal_error});
                    state.end();
                }

                state.release_slot();
                return written;
            }

            if (last) {
                state.release_slot();
                return {};
            }
        }
    }

    auto connection::receive_chunk(std::span<std::byte> out) -> std::expected<websocket::chunk, rei::error> {
        auto& state = *m_state;
        std::unique_lock reading{state.read_mutex};

        auto received = [&] -> std::expected<websocket::chunk, rei::error> {
            {
                const std::scoped_lock lock{state.mutex};
                if (state.ended) {
                    return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
                }
            }

            if (out.empty()) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "an empty buffer for receive_chunk()"});
            }
            if (!state.assembled && !state.message.empty()) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument,
                               "receive_chunk() while receive() has a message partly read"});
            }

            if (!state.leftover) {
                const auto until =
                    earliest(state.deadline, later(std::chrono::steady_clock::now(), state.timeout));
                auto run = state.pull(until);
                if (!run) {
                    return std::unexpected(run.error());
                }

                state.leftover = *run;
            }

            auto& run = *state.leftover;
            const auto size = std::min(out.size(), run.bytes.size());
            std::ranges::copy(run.bytes.first(size), out.begin());
            run.bytes = run.bytes.subspan(size);

            const websocket::chunk piece{
                .kind = run.kind,
                .size = size,
                .last = run.last && run.bytes.empty(),
            };
            if (run.bytes.empty()) {
                state.leftover.reset();
            }

            state.chunked_read = piece.last ? std::nullopt : std::optional{piece.kind};
            return piece;
        }();

        reading.unlock();
        const std::scoped_lock lock{state.mutex};
        state.changed.notify_all();

        return received;
    }

    auto connection::send_chunk(websocket::kind kind, std::span<const std::byte> bytes, bool last)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        if (auto stopped = state.stop_sending(); !stopped) {
            return stopped;
        }

        auto opening = false;
        {
            std::unique_lock lock{state.mutex};
            if (state.sender != std::this_thread::get_id()) {
                if (auto taken = state.take_slot(lock); !taken) {
                    return taken;
                }

                state.chunked_send = kind;
                opening = true;
            } else if (state.chunked_send != kind) {
                return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                  "a chunk of another kind than its message"});
            }
        }

        const auto piece_size = state.protocol.compression() ? frame_size : bytes.size();
        auto rest = bytes;
        auto first = opening;
        do {
            const auto piece = rest.first(std::min(rest.size(), piece_size));
            rest = rest.subspan(piece.size());

            auto written =
                state.write_frame(false, [&](std::vector<std::byte>& out) -> std::expected<void, rei::error> {
                    if (state.protocol.close_sent()) {
                        return std::unexpected(rei::error{error_code::closed, "the connection is closing"});
                    }

                    return state.protocol.write(kind, piece, last && rest.empty(), out, true);
                });
            if (!written) {
                if (!first && written.error().code() != error_code::closed) {
                    (void)state.start_closing({.code = close_code::internal_error});
                    state.end();
                }

                state.release_slot();
                return written;
            }

            first = false;
        } while (!rest.empty());

        if (last) {
            state.release_slot();
        }

        return {};
    }

    auto connection::close(websocket::close_code code, std::string_view reason)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        {
            const std::scoped_lock lock{state.mutex};
            if (state.ended) {
                return std::unexpected(rei::error{error_code::closed, "the connection is closed"});
            }
        }

        if (auto sent = state.start_closing({.code = code, .reason = std::string{reason}}); !sent) {
            return sent;
        }

        std::unique_lock lock{state.mutex};
        const auto deadline = later(state.close_sent_at.value_or(std::chrono::steady_clock::now()),
                                    state.options.close_timeout);

        auto reading = false;
        const auto ready = [&] -> bool {
            return state.ended || state.peer_close.has_value() || (reading = state.read_mutex.try_lock());
        };

        if (!state.wait_changed(lock, deadline, ready)) {
            lock.unlock();
            state.end();
            return std::unexpected(
                rei::error{net::error_code::timed_out, "no close frame from the peer within close_timeout"});
        }

        std::optional<rei::error> ending;
        if (reading) {
            lock.unlock();
            state.leftover.reset();
            state.chunked_read.reset();

            auto pulled = state.pull(std::nullopt);
            while (pulled) {
                pulled = state.pull(std::nullopt);
            }
            ending = pulled.error();

            state.read_mutex.unlock();
            lock.lock();
            state.changed.notify_all();
        }

        if (state.peer_close) {
            return {};
        }
        if (deadline && std::chrono::steady_clock::now() >= *deadline) {
            return std::unexpected(
                rei::error{net::error_code::timed_out, "no close frame from the peer within close_timeout"});
        }

        return std::unexpected(ending.value_or(rei::error{error_code::closed, "the connection is closed"}));
    }

    auto connection::close_status() const -> std::optional<websocket::close_status> {
        const std::scoped_lock lock{m_state->mutex};
        return m_state->peer_close;
    }

    auto connection::subprotocol() const noexcept -> std::optional<std::string_view> {
        if (!m_state->subprotocol) {
            return std::nullopt;
        }

        return *m_state->subprotocol;
    }

    auto connection::compression() const noexcept -> std::optional<websocket::compression> {
        return m_state->protocol.compression();
    }

    auto connection::timeout() const noexcept -> std::optional<std::chrono::milliseconds> {
        return m_state->timeout;
    }

    auto connection::timeout(std::optional<std::chrono::milliseconds> timeout) noexcept -> void {
        m_state->timeout = timeout;
    }

    auto connection::deadline() const noexcept -> std::optional<std::chrono::steady_clock::time_point> {
        return m_state->deadline;
    }

    auto connection::deadline(std::optional<std::chrono::steady_clock::time_point> deadline) noexcept
        -> void {
        m_state->deadline = deadline;
    }
} // namespace rei::net::websocket
