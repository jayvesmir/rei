#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/async.hpp"
#include "rei/log/detail/pack.hpp"
#include "rei/log/logger.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    namespace {
        using outcome = std::expected<void, rei::error>;

        constexpr auto much_too_long = std::chrono::seconds{20};

        struct called_sink {
            std::function<auto(const log::record&)->outcome> on_write;
            std::function<auto()->outcome> on_flush{[] -> outcome { return {}; }};

            auto write(const log::record& record) const -> outcome { return on_write(record); }
            auto flush() const -> outcome { return on_flush(); }
        };

        static_assert(log::sink<log::async>);
        static_assert(std::copyable<log::async>);

        auto expect_lines(const log::memory& kept, std::string_view logger, std::size_t lines) -> void {
            auto next = 0uz;
            for (const auto& record : kept.records()) {
                if (record.logger == logger) {
                    ASSERT_EQ(record.message, std::format("{:05}", next));
                    next++;
                }
            }
            EXPECT_EQ(next, lines);
        }
    } // namespace

    TEST(log_async, keeps_the_order_and_empties_itself_at_the_end) {
        constexpr auto lines = 20'000uz;
        const auto kept = log::memory{};
        {
            const auto last = log::async{{}, kept};
            auto first = std::optional{last};
            for (auto i = 0uz; i < lines; i++) {
                EXPECT_TRUE((first ? *first : last)
                                .write({.logger = "main", .message = std::format("{:05}", i)})
                                .has_value());
                if (i == lines / 2) {
                    first.reset();
                }
            }
        }
        expect_lines(kept, "main", lines);

        auto alive = std::make_shared<std::promise<void>>();
        const auto ended = alive->get_future();
        auto last = std::optional<log::async>{};
        auto is_last = std::binary_semaphore{0};
        {
            const auto first = log::async{
                {},
                called_sink{
                    .on_write = [&, held = std::move(alive)](const log::record& record) -> outcome {
                        if (last) {
                            is_last.acquire();
                            EXPECT_TRUE(last->write({.logger = "own", .message = "00001"}).has_value());
                            EXPECT_TRUE(last->write({.logger = "own", .message = "00002"}).has_value());
                            last.reset();
                        }
                        return kept.write(record);
                    },
                },
            };
            last = first;
            EXPECT_TRUE(first.write({.logger = "own", .message = "00000"}).has_value());
        }
        is_last.release();
        ASSERT_EQ(ended.wait_for(much_too_long), std::future_status::ready);
        expect_lines(kept, "own", 3);
    }

    TEST(log_async, a_waiting_call_loses_nothing) {
        constexpr auto lines = 500uz;
        constexpr auto room = 4uz;
        const auto loggers = std::vector<std::string>{"a", "b", "c", "d"};
        const auto size = detail::packed_size({.logger = "a", .message = "00000"});

        const auto kept = log::memory{};
        auto written = std::atomic<std::size_t>{};
        auto given = 0uz;
        const auto inner = called_sink{
            .on_write = [&](const log::record& record) -> outcome {
                if (given == 0) {
                    for (auto seen = written.load(); seen <= room; seen = written.load()) {
                        written.wait(seen);
                    }
                }
                given++;
                EXPECT_LT(written.load(), given + (2 * room));
                return kept.write(record);
            },
        };
        {
            const auto sink = log::async{{.capacity_bytes = room * size}, inner};
            auto writers = std::vector<std::jthread>{};
            for (const auto& logger : loggers) {
                writers.emplace_back([&] -> void {
                    for (auto i = 0uz; i < lines; i++) {
                        EXPECT_TRUE(
                            sink.write({.logger = logger, .message = std::format("{:05}", i)}).has_value());
                        written++;
                        written.notify_one();
                    }
                });
            }
        }

        for (const auto& logger : loggers) {
            expect_lines(kept, logger, lines);
        }
    }

    TEST(log_async, a_dropping_call_returns) {
        const auto waiting = log::record{.message = "line"};
        auto dropping = waiting;
        dropping.when_full = log::when_full::drop;

        const auto kept = log::memory{};
        auto own = std::optional<log::async>{};
        auto is_full = std::binary_semaphore{0};
        auto goes_on = std::binary_semaphore{0};
        {
            const auto sink = log::async{
                {.capacity_bytes = 3 * detail::packed_size(waiting)},
                called_sink{
                    .on_write = [&](const log::record& record) -> outcome {
                        if (own) {
                            for (auto i = 0; i < 5; i++) {
                                EXPECT_TRUE(own->write(waiting).has_value());
                            }
                            own.reset();
                            is_full.release();
                            goes_on.acquire();
                        }
                        return kept.write(record);
                    },
                },
            };
            own = sink;
            EXPECT_TRUE(sink.write(dropping).has_value());
            ASSERT_TRUE(is_full.try_acquire_for(much_too_long));

            const auto calls = std::async(std::launch::async, [&] -> void {
                for (auto i = 0; i < 4; i++) {
                    EXPECT_TRUE(sink.write(dropping).has_value());
                }
            });
            EXPECT_EQ(calls.wait_for(much_too_long), std::future_status::ready);
            goes_on.release();
            calls.wait();

            EXPECT_TRUE(sink.flush().has_value());
            EXPECT_TRUE(sink.write({.message = "later"}).has_value());
        }

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 6);
        EXPECT_EQ(records[3].message, "line");
        EXPECT_EQ(records[4].level, log::level::warning);
        EXPECT_EQ(records[4].logger, "rei::log");
        EXPECT_EQ(records[4].message, "dropped 6 lines, the buffer was full");
        ASSERT_EQ(records[4].fields.size(), 1);
        EXPECT_EQ(records[4].fields[0].name, "dropped");
        EXPECT_EQ(records[4].fields[0].value, log::value{std::uint64_t{6}});
        EXPECT_EQ(records[5].message, "later");
    }

    TEST(log_async, flush_returns_after_the_sinks_have_it) {
        auto mutex = std::mutex{};
        auto given = std::set<std::string>{};
        auto flushed = std::set<std::string>{};
        auto flushes = 0uz;
        auto threads = std::set<std::thread::id>{};
        auto own = std::optional<log::async>{};
        const auto sink = log::async{
            {},
            called_sink{
                .on_write = [&](const log::record& record) -> outcome {
                    if (own) {
                        EXPECT_TRUE(own->flush().has_value());
                        own.reset();
                    }
                    const auto lock = std::scoped_lock{mutex};
                    given.emplace(record.message);
                    threads.insert(std::this_thread::get_id());
                    return {};
                },
                .on_flush = [&] -> outcome {
                    const auto lock = std::scoped_lock{mutex};
                    flushed.merge(given);
                    flushes++;
                    threads.insert(std::this_thread::get_id());
                    return {};
                },
            },
        };
        const auto writes_and_flushes = [&](std::string_view line) -> void {
            EXPECT_TRUE(sink.write({.message = line}).has_value());
            EXPECT_TRUE(sink.flush().has_value());
            const auto lock = std::scoped_lock{mutex};
            EXPECT_TRUE(flushed.contains(std::string{line})) << line;
        };

        EXPECT_TRUE(sink.flush().has_value());
        EXPECT_EQ(flushes, 1);

        own = sink;
        const auto first = std::async(std::launch::async, writes_and_flushes, "first");
        ASSERT_EQ(first.wait_for(much_too_long), std::future_status::ready);
        {
            auto callers = std::vector<std::jthread>{};
            for (auto i = 0; i < 4; i++) {
                callers.emplace_back([&, i] -> void {
                    for (auto j = 0; j < 200; j++) {
                        writes_and_flushes(std::format("{} {}", i, j));
                    }
                });
            }
        }
        EXPECT_EQ(threads.size(), 1);
        EXPECT_FALSE(threads.contains(std::this_thread::get_id()));

        auto heard = std::vector<std::error_code>{};
        const auto kept = log::memory{};
        const auto failing = log::async{
            {.on_error = [&](const rei::error& error) -> void { heard.push_back(error.code()); }},
            called_sink{
                .on_write = [](const log::record& /*record*/) -> outcome {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::io_error)});
                },
                .on_flush = [] -> outcome {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::no_space_on_device)});
                },
            },
            kept,
        };
        EXPECT_TRUE(failing.write({.message = "line"}).has_value());
        const auto failed = failing.flush();
        ASSERT_FALSE(failed.has_value());
        EXPECT_EQ(failed.error().code(), std::errc::no_space_on_device);
        auto told = std::vector<std::error_code>{};
        const auto out = log::logger{
            "net",
            {.on_error = [&](const rei::error& error) -> void { told.push_back(error.code()); }},
            failing,
        };
        EXPECT_FALSE(out.flush().has_value());
        EXPECT_EQ(told, std::vector{std::make_error_code(std::errc::no_space_on_device)});
        EXPECT_EQ(heard, std::vector{std::make_error_code(std::errc::io_error)});
        EXPECT_EQ(kept.records().size(), 1);
    }

    TEST(log_async, takes_a_record_larger_than_its_buffer) {
        const auto large = std::string(100'000, 'x');
        const auto kept = log::memory{};
        const auto sink = log::async{{.capacity_bytes = 1'024}, kept};

        const auto calls = std::async(std::launch::async, [&] -> void {
            EXPECT_TRUE(sink.write({.message = "before"}).has_value());
            EXPECT_TRUE(sink.write({.message = large}).has_value());
            EXPECT_TRUE(sink.flush().has_value());
            EXPECT_TRUE(sink.write({.message = large, .when_full = log::when_full::drop}).has_value());
            EXPECT_TRUE(sink.write({.message = "after"}).has_value());
            EXPECT_TRUE(sink.flush().has_value());
        });
        ASSERT_EQ(calls.wait_for(much_too_long), std::future_status::ready);

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 4);
        EXPECT_EQ(records[0].message, "before");
        EXPECT_EQ(records[1].message, large);
        EXPECT_EQ(records[2].message, large);
        EXPECT_EQ(records[3].message, "after");
    }

    TEST(log_async, serves_two_loggers_with_one_thread) {
        constexpr auto lines = 2'000uz;
        const auto kept = log::memory{};
        auto threads = std::set<std::thread::id>{};
        auto callers = std::set{std::this_thread::get_id()};
        {
            const auto shared = log::async{
                {},
                called_sink{
                    .on_write = [&](const log::record& record) -> outcome {
                        threads.insert(std::this_thread::get_id());
                        return kept.write(record);
                    },
                },
            };
            auto loggers = std::vector<std::jthread>{};
            for (const std::string_view logger : {"net", "disk"}) {
                loggers.emplace_back([logger, sink = log::any_sink{shared}] -> void {
                    for (auto i = 0uz; i < lines; i++) {
                        EXPECT_TRUE(
                            sink.write({.logger = logger, .message = std::format("{:05}", i)}).has_value());
                    }
                });
                callers.insert(loggers.back().get_id());
            }
        }

        ASSERT_EQ(threads.size(), 1);
        EXPECT_FALSE(callers.contains(*threads.begin()));
        expect_lines(kept, "net", lines);
        expect_lines(kept, "disk", lines);
    }

    TEST(log_async, an_urgent_line_ends_the_gathering) {
        constexpr auto gathering = std::chrono::milliseconds{10};
        const auto line = log::record{.message = "line"};
        auto urgent = line;
        urgent.level = log::level::error;

        auto arrived = std::counting_semaphore{0};
        const auto inner = called_sink{
            .on_write = [&](const log::record& /*record*/) -> outcome {
                arrived.release();
                return {};
            },
        };
        const auto fastest = [&](const log::async& sink, const std::vector<log::record>& records) -> auto {
            auto least = std::chrono::steady_clock::duration::max();
            for (auto i = 0; i < 10; i++) {
                const auto start = std::chrono::steady_clock::now();
                for (const auto& record : records) {
                    EXPECT_TRUE(sink.write(record).has_value());
                }
                for (auto j = 0uz; j < records.size(); j++) {
                    arrived.acquire();
                }
                least = std::min(least, std::chrono::steady_clock::now() - start);
            }
            return least;
        };

        const auto roomy = log::async{{}, inner};
        EXPECT_GE(fastest(roomy, {line}), gathering);
        EXPECT_LT(fastest(roomy, {urgent}), gathering);

        const auto half_full = log::async{{.capacity_bytes = 2 * detail::packed_size(line)}, inner};
        EXPECT_LT(fastest(half_full, {line}), gathering);

        const auto waits_for_room = std::string(3 * detail::packed_size(line), 'x');
        const auto crowded = log::async{{.capacity_bytes = 4 * detail::packed_size(line)}, inner};
        EXPECT_LT(fastest(crowded, {line, {.message = waits_for_room}}), gathering);
    }
} // namespace rei::log::tests
