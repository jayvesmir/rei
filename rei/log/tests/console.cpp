#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <csignal>

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/console.hpp"
#include "rei/log/detail/report.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_literals;

    namespace {
        static_assert(log::sink<log::console>);

        const auto message_only = [](const log::record& record) -> std::string {
            return std::string{record.message};
        };

#if !defined(_WIN32)
        class redirected_error {
          private:
            std::int32_t m_kept{::dup(STDERR_FILENO)};

          public:
            explicit redirected_error(std::int32_t descriptor) { ::dup2(descriptor, STDERR_FILENO); }
            redirected_error(const redirected_error&) = delete;
            auto operator=(const redirected_error&) -> redirected_error& = delete;
            ~redirected_error() {
                ::dup2(m_kept, STDERR_FILENO);
                ::close(m_kept);
            }
        };

        auto read_some(std::int32_t descriptor) -> std::string {
            auto ready = pollfd{.fd = descriptor, .events = POLLIN, .revents = 0};
            if (::poll(&ready, 1, 20'000) != 1) {
                return {};
            }

            auto piece = std::string(4'096, '\0');
            const auto size = ::read(descriptor, piece.data(), piece.size());
            piece.resize(size > 0 ? static_cast<std::size_t>(size) : 0);
            return piece;
        }
#endif
    } // namespace

    TEST(log_console, writes_to_its_stream_from_its_level_on) {
        struct last_words {
            ~last_words() { EXPECT_TRUE(log::console{}.write({.message = "last words"}).has_value()); }
        };
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                static const auto last = last_words{};
                EXPECT_TRUE(log::console{}.write({.message = "first words"}).has_value());
                std::exit(0);
            },
            ::testing::ExitedWithCode(0), "last words");

        ::testing::internal::CaptureStdout();
        ::testing::internal::CaptureStderr();
        const auto on_error = log::console{};
        const auto on_output = log::console{{
            .level = log::level::warning,
            .format = message_only,
            .stream = log::stream::output,
        }};
        const auto record = log::record{.level = log::level::info, .message = "one"};
        EXPECT_TRUE(on_error.write(record).has_value());
        EXPECT_TRUE(on_output.write(record).has_value());

        const auto copy = log::console{on_output};
        copy.level(log::level::info);
        EXPECT_EQ(on_output.level(), log::level::info);
        std::fputs("printed before ", stdout);
        EXPECT_TRUE(on_output.write({.level = log::level::info, .message = "two"}).has_value());
        EXPECT_TRUE(on_output.write({.level = log::level::debug, .message = "three"}).has_value());
        EXPECT_TRUE(on_output.flush().has_value());
        EXPECT_EQ(::testing::internal::GetCapturedStdout(), "printed before two\n");
        EXPECT_EQ(::testing::internal::GetCapturedStderr(), log::text{}(record) + "\n");

#if defined(_WIN32)
        auto* const kept = ::GetStdHandle(STD_ERROR_HANDLE);
        ::SetStdHandle(STD_ERROR_HANDLE, nullptr);
        const auto refused = on_error.write(record);
        ::SetStdHandle(STD_ERROR_HANDLE, kept);
        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().code(), (std::error_code{ERROR_INVALID_HANDLE, std::system_category()}));
#else
        const auto kept = ::dup(STDERR_FILENO);
        ASSERT_NE(kept, -1);
        ::close(STDERR_FILENO);
        const auto refused = on_error.write(record);
        ::dup2(kept, STDERR_FILENO);
        ::close(kept);
        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().code(), std::errc::bad_file_descriptor);
#endif
    }

    TEST(log_console, reports_one_error_in_five_seconds_and_counts_the_rest) {
        const auto error = rei::error{std::make_error_code(std::errc::no_space_on_device), "app.log"};
        const auto printed = [](const auto& call) -> std::string {
            ::testing::internal::CaptureStderr();
            call();
            return ::testing::internal::GetCapturedStderr();
        };
        const auto report = [&error] -> void { detail::report(error); };
        const auto text = " error    rei::log: " + error.code().message() + ": app.log";

        const auto began = std::chrono::steady_clock::now();
        const auto first = printed(report);
        EXPECT_NE(first.find(text + " (console.cpp:"), std::string::npos) << first;
        EXPECT_EQ(std::ranges::count(first, '\n'), 1);

        EXPECT_EQ(printed([&] -> void {
                      auto threads = std::vector<std::jthread>{};
                      for (auto i = 0uz; i < 4; i++) {
                          threads.emplace_back([&] -> void {
                              for (auto each = 0uz; each < 25; each++) {
                                  report();
                              }
                          });
                      }
                  }),
                  "");

        auto skipped = 100uz;
        auto second = printed(report);
        while (second.empty() && std::chrono::steady_clock::now() < began + 30s) {
            skipped++;
            std::this_thread::sleep_for(20ms);
            second = printed(report);
        }
        EXPECT_GE(std::chrono::steady_clock::now(), began + 5s);
        EXPECT_NE(second.find(text + " skipped=" + std::to_string(skipped) + " (console.cpp:"),
                  std::string::npos)
            << second;

        const auto record = log::record{.logger = "net", .message = "from a sink"};
        EXPECT_EQ(printed([&record] -> void { detail::report(record); }), log::text{}(record) + "\n");
    }

#if !defined(_WIN32)
    TEST(log_console, writes_whole_lines_from_several_threads_into_a_pipe) {
        constexpr auto lines = 200uz;
        constexpr auto line_size = 6'000uz;
        constexpr auto letters = std::string_view{"abcdef"};

        auto ends = std::array<std::int32_t, 2>{};
        ASSERT_EQ(::pipe(ends.data()), 0);
        struct sigaction interrupts{};
        struct sigaction before{};
        interrupts.sa_handler = [](std::int32_t) -> void {};
        ASSERT_EQ(::sigaction(SIGUSR1, &interrupts, &before), 0);

        auto failures = std::atomic<std::uint32_t>{};
        auto received = std::string{};
        {
            const auto redirected = redirected_error{ends[1]};
            ::close(ends[1]);

            const auto shared = log::console{{.format = message_only}};
            auto writers = std::vector<std::jthread>{};
            for (const auto letter : letters) {
                writers.emplace_back([&, letter] -> void {
                    const auto own = log::console{{.format = message_only}};
                    const auto text = std::string(line_size, letter);
                    const auto& console = letter < 'd' ? own : shared;
                    for (auto i = 0uz; i < lines; i++) {
                        if (letter == 'a') {
                            detail::report({.message = text});
                        } else if (!console.write({.message = text})) {
                            failures++;
                        }
                    }
                });
            }

            auto ended = 0uz;
            for (auto piece = read_some(ends[0]); !piece.empty(); piece = read_some(ends[0])) {
                ended += static_cast<std::size_t>(std::ranges::count(piece, '\n'));
                received += piece;
                if (ended == lines * letters.size()) {
                    break;
                }
                if (ended >= lines * letters.size() / 2) {
                    ::fcntl(STDERR_FILENO, F_SETFL, O_NONBLOCK);
                }
                for (auto i = 0uz; i < 3; i++) {
                    for (auto& writer : writers) {
                        ::pthread_kill(writer.native_handle(), SIGUSR1);
                    }
                    std::this_thread::sleep_for(20us);
                }
            }
        }
        ::close(ends[0]);
        ::sigaction(SIGUSR1, &before, nullptr);

        auto whole = std::map<char, std::size_t>{};
        for (const auto part : received | std::views::split('\n')) {
            const auto line = std::string_view{part};
            const auto text = line.substr(line.size() - std::min(line.size(), line_size));
            const auto head = line.substr(0, line.size() - text.size());
            if (text.size() == line_size && text.find_first_not_of(text.front()) == std::string_view::npos &&
                head.ends_with(text.front() == 'a' ? " info     " : "")) {
                whole[text.front()]++;
            }
        }
        for (const auto letter : letters) {
            EXPECT_EQ(whole[letter], lines) << letter;
        }
        EXPECT_EQ(failures, 0);
    }

    TEST(log_console, colors_a_terminal_unless_the_environment_refuses) {
        const auto main_end = ::posix_openpt(O_RDWR | O_NOCTTY);
        ASSERT_NE(main_end, -1) << std::generic_category().message(errno);
        ASSERT_EQ(::grantpt(main_end), 0);
        ASSERT_EQ(::unlockpt(main_end), 0);
        const auto terminal = ::open(::ptsname(main_end), O_RDWR | O_NOCTTY);
        ASSERT_NE(terminal, -1) << std::generic_category().message(errno);

        const auto colored = [&](std::optional<bool> color = std::nullopt) -> bool {
            {
                const auto redirected = redirected_error{terminal};
                EXPECT_TRUE(log::console{{.color = color}}.write({.message = "hello"}).has_value());
            }
            auto line = std::string{};
            while (!line.ends_with('\n')) {
                const auto piece = read_some(main_end);
                if (piece.empty()) {
                    break;
                }
                line += piece;
            }
            EXPECT_NE(line.find("hello"), std::string::npos) << line;
            return line.contains("\x1b[32minfo\x1b[0m");
        };

        ::unsetenv("NO_COLOR");
        ::setenv("TERM", "xterm-256color", 1);
        EXPECT_TRUE(colored());
        EXPECT_FALSE(colored(false));

        ::setenv("NO_COLOR", "1", 1);
        EXPECT_FALSE(colored());
        EXPECT_TRUE(colored(true));
        ::setenv("NO_COLOR", "", 1);
        EXPECT_TRUE(colored());
        ::unsetenv("NO_COLOR");

        ::setenv("TERM", "dumb", 1);
        EXPECT_FALSE(colored());
        ::unsetenv("TERM");
        EXPECT_TRUE(colored());

        ::close(terminal);
        ::close(main_end);
    }
#else
    TEST(log_console, colors_a_terminal_unless_the_environment_refuses) {
        const auto kept = std::array{
            std::pair{STD_INPUT_HANDLE, ::GetStdHandle(STD_INPUT_HANDLE)},
            std::pair{STD_OUTPUT_HANDLE, ::GetStdHandle(STD_OUTPUT_HANDLE)},
            std::pair{STD_ERROR_HANDLE, ::GetStdHandle(STD_ERROR_HANDLE)},
        };
        ::AllocConsole();
        auto* const screen =
            ::CreateConsoleScreenBuffer(GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                        nullptr, CONSOLE_TEXTMODE_BUFFER, nullptr);
        ASSERT_NE(screen, INVALID_HANDLE_VALUE) << ::GetLastError();
        ::SetStdHandle(STD_ERROR_HANDLE, screen);

        auto row = SHORT{0};
        const auto colored = [&](std::optional<bool> color = std::nullopt) -> bool {
            const auto console = log::console{{.format = log::pattern{"{level} {message}"}, .color = color}};
            EXPECT_TRUE(console.write({.message = "gr\u00fc\u00df \u20ac"}).has_value());

            auto line = std::wstring(11, L'\0');
            auto attributes = WORD{};
            auto read = DWORD{};
            ::ReadConsoleOutputCharacterW(screen, line.data(), 11, COORD{0, row}, &read);
            ::ReadConsoleOutputAttribute(screen, &attributes, 1, COORD{0, row}, &read);
            row++;
            EXPECT_EQ(line, L"info gr\u00fc\u00df \u20ac");
            return attributes == FOREGROUND_GREEN;
        };

        ::_putenv_s("NO_COLOR", "");
        ::_putenv_s("TERM", "");
        EXPECT_TRUE(colored());
        EXPECT_FALSE(colored(false));

        ::_putenv_s("NO_COLOR", "1");
        EXPECT_FALSE(colored());
        EXPECT_TRUE(colored(true));
        ::_putenv_s("NO_COLOR", "");

        ::_putenv_s("TERM", "dumb");
        EXPECT_FALSE(colored());
        ::_putenv_s("TERM", "");

        for (const auto& [number, handle] : kept) {
            ::SetStdHandle(number, handle);
        }
        ::CloseHandle(screen);
    }
#endif
} // namespace rei::log::tests
