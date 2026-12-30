#include "rei/log/async.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/pack.hpp"
#include "rei/log/detail/report.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace rei::log {
    namespace {
        inline constexpr auto gathering_time = std::chrono::milliseconds{10};
        inline constexpr auto exit_limit = std::chrono::seconds{10};

        auto process_id() noexcept -> std::int64_t {
#if defined(_WIN32)
            return _getpid();
#else
            return getpid();
#endif
        }

        struct async_state {
            std::int64_t process{process_id()};
            std::size_t capacity;
            detail::error_handler on_error;
            std::vector<log::any_sink> sinks;

            std::mutex mutex;
            std::condition_variable work;
            std::condition_variable room;
            std::vector<std::byte> waiting;
            std::vector<std::promise<std::expected<void, rei::error>>> flushes;
            std::uint64_t dropped{};
            bool due{};
            bool ending{};

            explicit async_state(log::async_options options, std::vector<log::any_sink> inner)
                : capacity(options.capacity_bytes), on_error(std::move(options.on_error)),
                  sinks(std::move(inner)) {
                waiting.reserve(capacity);
            }
        };

        auto serve(async_state& state) -> void {
            auto taken = std::vector<std::byte>{};
            auto fields = std::vector<log::named_value>{};
            taken.reserve(state.capacity);

            for (auto ending = false; !ending;) {
                auto lock = std::unique_lock{state.mutex};
                state.work.wait(lock, [&state] -> bool { return state.due || !state.waiting.empty(); });
                state.work.wait_for(lock, gathering_time, [&state] -> bool { return state.due; });

                std::swap(taken, state.waiting);
                auto flushes = std::exchange(state.flushes, {});
                const auto dropped = std::exchange(state.dropped, 0);
                state.due = false;
                ending = state.ending;
                lock.unlock();
                state.room.notify_all();

                for (auto rest = std::span<const std::byte>{taken}; !rest.empty();) {
                    const auto [record, size] = detail::unpack(rest, fields);
                    detail::deliver(state.sinks, record, state.on_error);
                    rest = rest.subspan(size);
                }

                if (dropped > 0) {
                    const auto message = std::format("dropped {} lines, the buffer was full", dropped);
                    const auto count = std::array{
                        log::named_value{.name = "dropped", .value = dropped, .in_message = true},
                    };
                    detail::deliver(state.sinks,
                                    {
                                        .level = log::level::warning,
                                        .logger = "rei::log",
                                        .message = message,
                                        .fields = count,
                                    },
                                    state.on_error);
                }

                if (!flushes.empty()) {
                    const auto left_to_the_caller = [](const rei::error& /*error*/) -> void {};
                    const auto flushed = detail::flush(state.sinks, left_to_the_caller);
                    for (auto& each : flushes) {
                        each.set_value(flushed);
                    }
                }

                if (taken.size() > state.capacity) {
                    taken = std::vector<std::byte>{};
                    taken.reserve(state.capacity);
                }
                taken.clear();
            }
        }

        auto request_flush(async_state& state) -> std::future<std::expected<void, rei::error>> {
            auto served = std::promise<std::expected<void, rei::error>>{};
            auto flushed = served.get_future();
            {
                const auto lock = std::scoped_lock{state.mutex};
                state.flushes.push_back(std::move(served));
                state.due = true;
            }
            state.work.notify_one();

            return flushed;
        }

        struct running_asyncs {
            std::mutex mutex;
            std::vector<std::reference_wrapper<async_state>> states;
        };

        auto flush_before_exit() -> void;

        auto running() -> running_asyncs& {
            static auto& asyncs = *new running_asyncs{};
            [[maybe_unused]] static const auto registered = std::atexit(flush_before_exit);
            return asyncs;
        }

        auto flush_before_exit() -> void {
            if (detail::inside_sink::active()) {
                return;
            }

            auto flushes = std::vector<std::future<std::expected<void, rei::error>>>{};
            {
                auto& asyncs = running();
                const auto lock = std::scoped_lock{asyncs.mutex};
                for (async_state& state : asyncs.states) {
                    if (state.process == process_id()) {
                        flushes.push_back(request_flush(state));
                    }
                }
            }

            const auto deadline = std::chrono::steady_clock::now() + exit_limit;
            for (auto& each : flushes) {
                if (each.wait_until(deadline) != std::future_status::ready) {
                    detail::report(rei::error{
                        std::make_error_code(std::errc::timed_out),
                        std::format("log::async: lines were still waiting {} s after the call of exit",
                                    exit_limit.count()),
                    });
                    return;
                }
                if (const auto flushed = each.get(); !flushed) {
                    detail::report(flushed.error());
                }
            }
        }
    } // namespace

    struct async::worker {
        std::shared_ptr<async_state> state;
        std::jthread thread;

        explicit worker(log::async_options options, std::vector<log::any_sink> sinks)
            : state(std::make_shared<async_state>(std::move(options), std::move(sinks))),
              thread([shared = state] -> void { serve(*shared); }) {}

        ~worker() {
            {
                auto& asyncs = running();
                const auto lock = std::scoped_lock{asyncs.mutex};
                std::erase_if(asyncs.states,
                              [this](const async_state& each) -> bool { return &each == state.get(); });
            }
            {
                const auto lock = std::scoped_lock{state->mutex};
                state->ending = true;
                state->due = true;
            }
            state->work.notify_one();

            if (thread.get_id() == std::this_thread::get_id()) {
                thread.detach();
            }
        }
    };

    auto async::_start(log::async_options options, std::vector<log::any_sink> sinks)
        -> std::shared_ptr<async::worker> {
        auto started = std::make_shared<async::worker>(std::move(options), std::move(sinks));
        auto& asyncs = running();
        const auto lock = std::scoped_lock{asyncs.mutex};
        asyncs.states.emplace_back(*started->state);

        return started;
    }

    auto async::write(const log::record& record) const -> std::expected<void, rei::error> {
        auto& state = *m_worker->state;
        const auto size = detail::packed_size(record);
        const auto fits = [&state, size] -> bool {
            return state.waiting.empty() || state.waiting.size() + size <= state.capacity;
        };

        auto lock = std::unique_lock{state.mutex};
        if (!fits()) {
            if (record.when_full == log::when_full::drop ||
                std::this_thread::get_id() == m_worker->thread.get_id()) {
                state.dropped++;
                return {};
            }

            state.due = true;
            state.work.notify_one();
            state.room.wait(lock, fits);
        }

        const auto before = state.waiting.size();
        state.waiting.resize(before + size);
        detail::pack(record, std::span{state.waiting}.subspan(before));

        const auto was_due = state.due;
        state.due = was_due || record.level >= log::level::error || before + size >= state.capacity / 2;
        const auto wakes = before == 0 || state.due != was_due;
        lock.unlock();
        if (wakes) {
            state.work.notify_one();
        }

        return {};
    }

    auto async::flush() const -> std::expected<void, rei::error> {
        if (std::this_thread::get_id() == m_worker->thread.get_id()) {
            return {};
        }

        return request_flush(*m_worker->state).get();
    }
} // namespace rei::log
