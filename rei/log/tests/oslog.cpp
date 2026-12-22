#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

#include <objc/message.h>
#include <objc/runtime.h>
#include <unistd.h>

#include "gtest/gtest.h"

#include "rei/log/oslog.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    namespace {
        static_assert(log::sink<log::oslog>);

        struct kept_line {
            std::string category;
            std::string text;
            std::intptr_t level;

            auto operator==(const kept_line&) const -> bool = default;
        };

        template <typename Result, typename... Args>
        auto send(id target, const char* name, Args... args) -> Result {
            return reinterpret_cast<Result (*)(id, SEL, Args...)>(objc_msgSend)(
                target, sel_registerName(name), args...);
        }
    } // namespace

    TEST(log_oslog, macos_keeps_its_lines_under_the_name_of_the_logger) {
        const auto subsystem = std::format("rei.log.tests.{}", ::getpid());
        const auto location = std::source_location::current();
        const auto place = std::format(" (oslog.cpp:{})", location.line());
        const auto attempt = log::named_value{.name = "attempt", .value = std::int64_t{3}};

        const auto sink = log::oslog{subsystem};
        const auto writes = [&](log::level level, std::optional<std::string_view> logger,
                                std::string_view message) -> void {
            EXPECT_TRUE(sink.write({
                                       .level = level,
                                       .logger = logger,
                                       .message = message,
                                       .fields = {&attempt, 1},
                                       .location = location,
                                   })
                            .has_value());
        };
        writes(log::level::trace, "net", "trace");
        writes(log::level::debug, "net", "debug");
        writes(log::level::info, "net", "info");
        writes(log::level::warning, "disk", "a warning at 100%s");
        writes(log::level::error, "net", "error");
        writes(log::level::critical, std::nullopt, "critical");

        log::oslog{sink}.level(log::level::error);
        EXPECT_EQ(sink.level(), log::level::error);
        writes(log::level::warning, "net", "below the level");

        constexpr auto this_process = std::intptr_t{1};
        constexpr auto debug_level = std::intptr_t{1};
        auto* const pools = reinterpret_cast<id>(objc_getClass("NSAutoreleasePool"));
        auto* const pool = send<id>(send<id>(pools, "alloc"), "init");
        auto* const stores = reinterpret_cast<id>(objc_getClass("OSLogStore"));
        auto* const store =
            send<id>(stores, "storeWithScope:error:", this_process, static_cast<id*>(nullptr));
        ASSERT_NE(store, nullptr);
        auto* const entries =
            send<id>(store, "entriesEnumeratorWithOptions:position:predicate:error:", std::uintptr_t{0},
                     static_cast<id>(nullptr), static_cast<id>(nullptr), static_cast<id*>(nullptr));
        ASSERT_NE(entries, nullptr);

        auto kept = std::vector<kept_line>{};
        while (auto* const entry = send<id>(entries, "nextObject")) {
            const auto text_of = [entry](const char* name) -> std::string {
                const auto* const text = send<const char*>(send<id>(entry, name), "UTF8String");
                return text == nullptr ? "" : text;
            };
            if (send<bool>(entry, "respondsToSelector:", sel_registerName("subsystem")) &&
                text_of("subsystem") == subsystem && send<std::intptr_t>(entry, "level") != debug_level) {
                kept.push_back({
                    .category = text_of("category"),
                    .text = text_of("composedMessage"),
                    .level = send<std::intptr_t>(entry, "level"),
                });
            }
        }
        send<void>(pool, "drain");

        EXPECT_EQ(kept, (std::vector<kept_line>{
                            {.category = "net", .text = "info attempt=3" + place, .level = 2},
                            {.category = "disk", .text = "a warning at 100%s attempt=3" + place, .level = 3},
                            {.category = "net", .text = "error attempt=3" + place, .level = 4},
                            {.category = "", .text = "critical attempt=3" + place, .level = 5},
                        }));
    }
} // namespace rei::log::tests
