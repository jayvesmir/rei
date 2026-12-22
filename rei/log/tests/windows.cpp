#include <chrono>
#include <cstddef>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <windows.h>

#include "gtest/gtest.h"

#include "rei/log/debugger.hpp"
#include "rei/log/event_log.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;

    namespace {
        static_assert(log::sink<log::debugger>);
        static_assert(log::sink<log::event_log>);

        using handle = std::unique_ptr<void, decltype(&::CloseHandle)>;
    } // namespace

    TEST(log_event_log, the_application_log_gives_the_entry_back) {
        const auto source = std::format("rei-log-tests-{}", ::GetCurrentProcessId());
        const auto wide_source = std::wstring{source.begin(), source.end()};
        const auto sink = log::event_log::open(source, {.format = log::pattern{"{message}"}});
        ASSERT_TRUE(sink.has_value()) << sink.error().code().message();

        auto large = std::string(29'999, 'x');
        for (auto i = 0; i < 1'000; i++) {
            large += "\U0001F600";
        }
        EXPECT_TRUE(sink->write({.level = log::level::info, .message = "below the level"}).has_value());
        EXPECT_TRUE(sink->write({.level = log::level::warning, .message = large}).has_value());
        EXPECT_TRUE(sink->write({.level = log::level::critical, .message = "caf\u00E9 100%1 \U0001F600"})
                        .has_value());

        constexpr auto most_bytes = DWORD{0x7'FFFF};
        auto kept = std::vector<std::pair<WORD, std::wstring>>{};
        auto bytes = std::vector<std::byte>(most_bytes);
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (kept.size() < 2 && std::chrono::steady_clock::now() < until) {
            const auto entries = std::unique_ptr<void, decltype(&::CloseEventLog)>{
                ::OpenEventLogW(nullptr, L"Application"),
                &::CloseEventLog,
            };
            ASSERT_NE(entries, nullptr);
            kept.clear();
            auto size = DWORD{};
            auto needed = DWORD{};
            while (kept.size() < 2 &&
                   ::ReadEventLogW(entries.get(), EVENTLOG_SEQUENTIAL_READ | EVENTLOG_BACKWARDS_READ, 0,
                                   bytes.data(), most_bytes, &size, &needed) != 0) {
                for (auto offset = 0uz; offset < size;) {
                    const auto* const begin = bytes.data() + offset;
                    auto entry = EVENTLOGRECORD{};
                    std::memcpy(&entry, begin, sizeof(entry));
                    if (reinterpret_cast<const wchar_t*>(begin + sizeof(entry)) == wide_source) {
                        EXPECT_EQ(entry.NumStrings, 1);
                        kept.emplace_back(entry.EventType,
                                          reinterpret_cast<const wchar_t*>(begin + entry.StringOffset));
                    }
                    offset += entry.Length;
                }
            }
        }

        ASSERT_EQ(kept.size(), 2) << "the type of the only one is " << (kept.empty() ? 0 : kept[0].first);
        EXPECT_EQ(kept[0].first, EVENTLOG_ERROR_TYPE);
        EXPECT_EQ(kept[0].second, L"caf\u00E9 100%1 \U0001F600");
        EXPECT_EQ(kept[1].first, EVENTLOG_WARNING_TYPE);
        EXPECT_EQ(kept[1].second, std::wstring(29'999, L'x'));
    }

    TEST(log_debugger, a_monitor_receives_the_line) {
        constexpr auto buffer_size = DWORD{4'096};
        const auto section = handle{
            ::CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, buffer_size,
                                 L"DBWIN_BUFFER"),
            &::CloseHandle,
        };
        const auto is_free =
            handle{::CreateEventW(nullptr, FALSE, FALSE, L"DBWIN_BUFFER_READY"), &::CloseHandle};
        const auto is_filled =
            handle{::CreateEventW(nullptr, FALSE, FALSE, L"DBWIN_DATA_READY"), &::CloseHandle};
        ASSERT_TRUE(section && is_free && is_filled);
        const auto view = std::unique_ptr<const void, decltype(&::UnmapViewOfFile)>{
            ::MapViewOfFile(section.get(), FILE_MAP_READ, 0, 0, buffer_size),
            &::UnmapViewOfFile,
        };
        ASSERT_NE(view, nullptr);

        const auto sink = log::debugger{{.format = log::pattern{"{level}: {message}"}}};
        log::debugger{sink}.level(log::level::error);
        EXPECT_EQ(sink.level(), log::level::error);
        const auto writer = std::jthread{[&] -> void {
            EXPECT_TRUE(sink.write({.level = log::level::warning, .message = "below the level"}).has_value());
            EXPECT_TRUE(sink.write({.level = log::level::error, .message = "a line"}).has_value());
        }};

        auto received = std::string{};
        while (received.empty()) {
            ::SetEvent(is_free.get());
            ASSERT_EQ(::WaitForSingleObject(is_filled.get(), 20'000), WAIT_OBJECT_0);

            auto process = DWORD{};
            std::memcpy(&process, view.get(), sizeof(process));
            if (process == ::GetCurrentProcessId()) {
                received = static_cast<const char*>(view.get()) + sizeof(process);
            }
        }
        EXPECT_EQ(received, "error: a line\n");
    }
} // namespace rei::log::tests
