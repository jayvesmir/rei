#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <csignal>

#include <sys/resource.h>
#include <unistd.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/file.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_literals;
    using namespace std::string_view_literals;

    namespace {
        using record_time = std::chrono::system_clock::time_point;

        static_assert(log::sink<log::file>);

        constexpr auto midnight = record_time{std::chrono::sys_days{std::chrono::December / 21 / 2026} + 23h};

        const auto message_only = [](const log::record& record) -> std::string {
            return std::string{record.message};
        };

        class log_file : public ::testing::Test {
          private:
            std::filesystem::path m_folder{
                std::filesystem::path{::testing::TempDir()} / u8"log_file_\u017c\u00f3\u0142w",
            };

          public:
            log_file() {
                std::filesystem::remove_all(m_folder);
                std::filesystem::create_directories(m_folder);
            }
            ~log_file() override { std::filesystem::remove_all(m_folder); }

            [[nodiscard]] auto folder() const -> const std::filesystem::path& { return m_folder; }

            [[nodiscard]] auto names() const -> std::vector<std::string> {
                auto found = std::filesystem::directory_iterator{m_folder} |
                             std::views::transform([](const auto& entry) -> std::string {
                                 return entry.path().filename().string();
                             }) |
                             std::ranges::to<std::vector>();
                std::ranges::sort(found);
                return found;
            }

            [[nodiscard]] auto content(std::string_view name) const -> std::string {
                auto input = std::ifstream{m_folder / name, std::ios::binary};
                return {std::istreambuf_iterator<char>{input}, {}};
            }
        };
    } // namespace

    TEST_F(log_file, a_line_is_there_when_the_call_returns) {
        std::ofstream{folder() / "app.log", std::ios::binary} << "before\n";
        const auto file = log::file::open(folder() / "app.log", {.level = log::level::info});
        ASSERT_TRUE(file.has_value()) << file.error().detail();

        const auto first = log::record{.logger = "net", .message = "one"};
        const auto debug = log::record{.level = log::level::debug, .message = "two"};
        const auto lines = "before\n" + log::text{}(first) + "\n";
        EXPECT_TRUE(file->write(first).has_value());
        EXPECT_EQ(content("app.log"), lines);
        EXPECT_TRUE(file->write(debug).has_value());
        EXPECT_EQ(content("app.log"), lines);

        const auto copy = log::file{*file};
        copy.level(log::level::debug);
        EXPECT_EQ(file->level(), log::level::debug);
        EXPECT_TRUE(file->write(debug).has_value());
        EXPECT_EQ(content("app.log"), lines + log::text{}(debug) + "\n");

        const auto missing = folder() / "missing" / "app.log";
        const auto refused = log::file::open(missing);
        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().code(), std::errc::no_such_file_or_directory);
        const auto text = missing.u8string();
        EXPECT_TRUE(refused.error().detail().contains(std::string{text.begin(), text.end()}))
            << refused.error().detail();
    }

    TEST_F(log_file, a_buffer_writes_when_it_must) {
        {
            const auto file = log::file::open(folder() / "app.log", {.format = message_only, .buffer = 12});
            ASSERT_TRUE(file.has_value()) << file.error().detail();
            EXPECT_TRUE(file->write({.message = "one"}).has_value());
            EXPECT_TRUE(file->write({.message = "two"}).has_value());
            EXPECT_EQ(content("app.log"), "");
            EXPECT_TRUE(file->write({.message = "three"}).has_value());
            EXPECT_EQ(content("app.log"), "one\ntwo\n");
            EXPECT_TRUE(file->flush().has_value());
            EXPECT_EQ(content("app.log"), "one\ntwo\nthree\n");

            EXPECT_TRUE(file->write({.message = "four"}).has_value());
            EXPECT_TRUE(file->write({.level = log::level::error, .message = "five"}).has_value());
            EXPECT_EQ(content("app.log"), "one\ntwo\nthree\nfour\nfive\n");
            EXPECT_TRUE(file->write({.message = "more than twelve"}).has_value());
            EXPECT_EQ(content("app.log"), "one\ntwo\nthree\nfour\nfive\nmore than twelve\n");
            EXPECT_TRUE(file->write({.message = "last"}).has_value());
            EXPECT_EQ(content("app.log"), "one\ntwo\nthree\nfour\nfive\nmore than twelve\n");
        }
        EXPECT_EQ(content("app.log"), "one\ntwo\nthree\nfour\nfive\nmore than twelve\nlast\n");
    }

#if !defined(_WIN32)
    TEST_F(log_file, a_write_that_is_cut_short_goes_on_with_the_rest) {
        constexpr auto limit = 1uz << 20;
        const auto before = std::string(limit - 8, 'b') + "\nx\n";
        std::ofstream{folder() / "app.log"} << before.substr(0, before.size() - 2);
        auto errors = std::vector<std::error_code>{};
        auto opened = log::file::open(
            folder() / "app.log",
            {
                .format = message_only,
                .on_error = [&](const rei::error& error) -> void { errors.push_back(error.code()); },
            });
        ASSERT_TRUE(opened.has_value()) << opened.error().detail();
        auto file = std::optional{std::move(*opened)};
        EXPECT_TRUE(file->write({.message = "x"}).has_value());

        auto allowed = rlimit{};
        ASSERT_EQ(::getrlimit(RLIMIT_FSIZE, &allowed), 0);
        auto lowered = allowed;
        lowered.rlim_cur = limit;
        auto* const handled = std::signal(SIGXFSZ, SIG_IGN);
        ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &lowered), 0);
        const auto refused = file->write({.message = "one two three"});
        const auto lost = file->write({.message = "lost"});
        ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &allowed), 0);

        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().code(), std::errc::file_too_large);
        EXPECT_FALSE(lost.has_value());
        EXPECT_EQ(content("app.log"), before + "one t");
        EXPECT_TRUE(file->write({.message = "next"}).has_value());
        EXPECT_EQ(content("app.log"), before + "one two three\nnext\n");

        ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &lowered), 0);
        EXPECT_FALSE(file->write({.message = "at the end"}).has_value());
        EXPECT_TRUE(errors.empty());
        file.reset();
        ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &allowed), 0);
        std::signal(SIGXFSZ, handled);
        EXPECT_EQ(errors, std::vector{std::make_error_code(std::errc::file_too_large)});
    }
#endif

    TEST_F(log_file, rotates_by_size_and_keeps_the_newest) {
        for (const auto& [live, stem, extension] : {
                 std::tuple{"app.log"s, "app"s, ".log"s},
                 std::tuple{"worker.3"s, "worker"s, ".3"s},
                 std::tuple{"server"s, "server"s, ""s},
             }) {
            const auto rotated = [&](std::uint32_t number) -> std::string {
                return std::format("{}.20261221T230000Z{}{}", stem,
                                   number == 1 ? "" : std::format(".{}", number), extension);
            };
            const auto options = log::file_options{
                .format = message_only,
                .rotate = {.size = 20, .keep = 3},
            };
            std::ofstream{folder() / live, std::ios::binary} << "from before\n";
            auto file = std::optional<log::file>{};
            const auto open = [&] -> void {
                file.reset();
                auto opened = log::file::open(folder() / live, options);
                ASSERT_TRUE(opened.has_value()) << opened.error().detail();
                file = std::move(*opened);
            };
            const auto write = [&](std::string_view message, record_time time = midnight) -> void {
                EXPECT_TRUE(file->write({.time = time, .message = message}).has_value());
            };

            open();
            write("line 0000");
            EXPECT_EQ(content(rotated(1)), "from before\n");
            write("longer than twenty bytes");
            write("line 0001");
            write("line 0002");
            EXPECT_EQ(content(rotated(3)), "longer than twenty bytes\n");
            EXPECT_EQ(content(live), "line 0001\nline 0002\n");

            const auto others = {
                std::format("{}.20261221T230000Z{}.bak", stem, extension),
                std::format("{}.20261221T230000Z.02{}", stem, extension),
                std::format("{}.20261221T230000Z.1{}", stem, extension),
                std::format("{}.20261221-230000Z{}", stem, extension),
                std::format("{}.20261221T230000{}", stem, extension),
                std::format("{}2.20261221T230000Z{}", stem, extension),
                std::format("{}.old{}", stem, extension),
            };
            for (const auto& other : others) {
                std::ofstream{folder() / other, std::ios::binary} << "not mine\n";
            }
            const auto other_folder = folder() / std::format("{}.20261220T230000Z{}", stem, extension);
            std::filesystem::create_directory(other_folder);
            for (auto i = 3uz; i <= 23; i++) {
                write(std::format("line {:04}", i));
            }
            EXPECT_EQ(content(live), "line 0023\n");
            EXPECT_EQ(content(rotated(14)), "line 0021\nline 0022\n");
            EXPECT_EQ(content(rotated(13)), "line 0019\nline 0020\n");
            EXPECT_EQ(content(rotated(12)), "line 0017\nline 0018\n");
            EXPECT_EQ(names().size(), 1 + 3 + others.size() + 1);

            open();
            write("line 0024", midnight - 1h);
            write("line 0025", midnight - 1h);
            write("late", midnight + 48h);
            EXPECT_EQ(content(live), "line 0025\nlate\n");
            EXPECT_EQ(content(rotated(15)), "line 0023\nline 0024\n");
            EXPECT_FALSE(std::filesystem::exists(folder() / rotated(12)));
            for (const auto& other : others) {
                EXPECT_EQ(content(other), "not mine\n");
            }
            EXPECT_TRUE(std::filesystem::is_directory(other_folder));

            for (const auto& name : names()) {
                std::filesystem::remove(folder() / name);
            }
        }
    }

#if !defined(_WIN32)
    TEST_F(log_file, a_rotation_follows_links_and_relative_paths) {
        const auto started_in = std::filesystem::current_path();
        std::filesystem::current_path(folder());
        std::filesystem::create_directory("elsewhere");
        std::filesystem::create_symlink("elsewhere/real.log", "link.log");
        const auto options = log::file_options{.format = message_only, .rotate = {.size = 1}};
        const auto relative = log::file::open("app.log", options);
        const auto link = log::file::open("link.log", options);
        std::filesystem::current_path(started_in);
        for (const auto* const file : {&relative, &link}) {
            ASSERT_TRUE(file->has_value()) << file->error().detail();
            EXPECT_TRUE((*file)->write({.time = midnight, .message = "one"}).has_value());
            EXPECT_TRUE((*file)->write({.time = midnight, .message = "two"}).has_value());
        }
        EXPECT_EQ(content("app.20261221T230000Z.log"), "one\n");
        EXPECT_EQ(content("elsewhere/real.20261221T230000Z.log"), "one\n");
        EXPECT_EQ(content("link.log"), "two\n");
    }
#endif

    TEST_F(log_file, open_refuses_a_rotation_that_cannot_work) {
        const auto pack = [](const std::filesystem::path& /*from*/,
                             const std::filesystem::path& /*into*/) -> std::expected<void, rei::error> {
            return {};
        };
        const auto complete = log::archiver{.extension = ".zst", .pack = pack};
        const auto packs_nothing = log::archiver{.extension = ".zst", .pack = {}};
        const auto has_no_name = log::archiver{.extension = {}, .pack = pack};
        constexpr auto incomplete = "an archiver needs"sv;
        constexpr auto never_rotates = "keep and compress need"sv;
        for (const auto& [rotate, reason] : {
                 std::pair{log::rotation{.size = 1, .compress = packs_nothing}, incomplete},
                 std::pair{log::rotation{.daily = true, .compress = has_no_name}, incomplete},
                 std::pair{log::rotation{.compress = packs_nothing}, incomplete},
                 std::pair{log::rotation{.compress = complete}, never_rotates},
                 std::pair{log::rotation{.keep = 7}, never_rotates},
             }) {
            const auto refused = log::file::open(folder() / "app.log", {.rotate = rotate});
            ASSERT_FALSE(refused.has_value()) << reason;
            EXPECT_EQ(refused.error().code(), std::errc::invalid_argument);
            EXPECT_TRUE(refused.error().detail().starts_with(reason)) << refused.error().detail();
        }
        EXPECT_TRUE(names().empty());

#if !defined(_WIN32)
        EXPECT_TRUE(log::file::open("/dev/null").has_value());
        const auto device = log::file::open("/dev/null", {.rotate = {.size = 1}});
        ASSERT_FALSE(device.has_value());
        EXPECT_EQ(device.error().code(), std::errc::not_supported);
#endif
    }

    TEST_F(log_file, a_rotation_makes_a_live_file_that_is_gone_again) {
        auto errors = std::vector<std::string>{};
        const auto file = log::file::open(
            folder() / "app.log",
            {
                .format = message_only,
                .rotate = {.size = 8},
                .on_error = [&](const rei::error& error) -> void { errors.push_back(error.detail()); },
            });
        ASSERT_TRUE(file.has_value()) << file.error().detail();
        EXPECT_TRUE(file->write({.time = midnight, .message = "one two"}).has_value());
        std::filesystem::rename(folder() / "app.log", folder() / "moved.log");
        EXPECT_TRUE(file->write({.time = midnight, .message = "three"}).has_value());
        EXPECT_EQ(names(), (std::vector{"app.log"s, "moved.log"s}));
        EXPECT_TRUE(file->write({.time = midnight, .message = "four"}).has_value());

        EXPECT_EQ(errors, std::vector<std::string>{});
        EXPECT_EQ(content("moved.log"), "one two\n");
        EXPECT_EQ(content("app.20261221T230000Z.log"), "three\n");
        EXPECT_EQ(content("app.log"), "four\n");
    }

    TEST_F(log_file, rotates_at_local_midnight_and_takes_an_older_file_along) {
        const auto options = log::file_options{.format = message_only, .rotate = {.daily = true}};
        const auto day_length = [](record_time start) -> std::chrono::seconds {
            const auto second = std::chrono::floor<std::chrono::seconds>(start);
            return 24h + detail::local_offset(second) - detail::local_offset(second + 25h);
        };
        ASSERT_EQ(detail::local_offset(std::chrono::floor<std::chrono::seconds>(midnight)), 1h);

        {
            const auto file = log::file::open(folder() / "app.log", options);
            ASSERT_TRUE(file.has_value()) << file.error().detail();
            for (const auto& [time, message] : {
                     std::pair{midnight - 24h, "early"},
                     std::pair{midnight - 1us, "late"},
                     std::pair{midnight, "next day"},
                     std::pair{midnight - 1us, "late on another thread"},
                     std::pair{midnight + 1us, "next day too"},
                 }) {
                EXPECT_TRUE(file->write({.time = time, .message = message}).has_value());
            }
        }
        EXPECT_EQ(names(), (std::vector{"app.20261221T230000Z.log"s, "app.log"s}));
        EXPECT_EQ(content("app.20261221T230000Z.log"), "early\nlate\n");
        EXPECT_EQ(content("app.log"), "next day\nlate on another thread\nnext day too\n");

        auto changes = 0uz;
        auto day = midnight;
        for (auto i = 0uz; i < 366; i++) {
            const auto length = day_length(day);
            if (length != 24h) {
                changes++;
                const auto name = std::format("change{}.log", changes);
                const auto file = log::file::open(folder() / name, options);
                ASSERT_TRUE(file.has_value()) << file.error().detail();
                EXPECT_TRUE(file->write({.time = day + 1min, .message = "first"}).has_value());
                EXPECT_TRUE(file->write({.time = day + length - 1min, .message = "last"}).has_value());
                EXPECT_EQ(content(name), "first\nlast\n");
                EXPECT_TRUE(file->write({.time = day + length, .message = "next day"}).has_value());
                EXPECT_EQ(content(name), "next day\n");
            }
            day += length;
        }
        EXPECT_EQ(changes, 2);

        std::ofstream{folder() / "old.log", std::ios::binary} << "before\n";
        std::filesystem::last_write_time(folder() / "old.log",
                                         std::filesystem::file_time_type::clock::now() -
                                             (std::chrono::system_clock::now() - (midnight - 12h)));
        const auto file = log::file::open(folder() / "old.log", options);
        ASSERT_TRUE(file.has_value()) << file.error().detail();
        EXPECT_TRUE(file->write({.time = midnight - 1min, .message = "same day"}).has_value());
        EXPECT_EQ(content("old.log"), "before\nsame day\n");
        EXPECT_TRUE(file->write({.time = midnight + 9h, .message = "next day"}).has_value());
        EXPECT_EQ(content("old.log"), "next day\n");
        EXPECT_EQ(content("old.20261222T080000Z.log"), "before\nsame day\n");
    }

    TEST_F(log_file, eight_threads_lose_and_split_no_line_across_rotations) {
        constexpr auto lines = 400uz;
        for (const auto buffer : {std::optional<std::size_t>{}, std::optional{1'000uz}}) {
            {
                const auto file = log::file::open(folder() / "app.log", {
                                                                            .format = message_only,
                                                                            .buffer = buffer,
                                                                            .rotate = {.size = 4'096},
                                                                        });
                ASSERT_TRUE(file.has_value()) << file.error().detail();
                auto threads = std::vector<std::jthread>{};
                for (auto i = 0uz; i < 8; i++) {
                    threads.emplace_back([&file, i] -> void {
                        for (auto line = 0uz; line < lines; line++) {
                            const auto text = std::format("{} {} {}", i, line, std::string(line % 90, 'x'));
                            EXPECT_TRUE(file->write({.message = text}).has_value());
                            file->level(line % 2 == 0 ? log::level::trace : log::level::debug);
                        }
                    });
                }
            }

            auto found = std::map<std::string, std::size_t>{};
            for (const auto& name : names()) {
                const auto text = content(name);
                EXPECT_LE(text.size(), 4'096) << name;
                EXPECT_TRUE(text.ends_with('\n')) << name;
                for (const auto line : text | std::views::split('\n')) {
                    found[std::string{std::string_view{line}}]++;
                }
                std::filesystem::remove(folder() / name);
            }
            found.erase("");
            EXPECT_EQ(found.size(), 8 * lines);
            for (auto i = 0uz; i < 8; i++) {
                for (auto line = 0uz; line < lines; line++) {
                    const auto text = std::format("{} {} {}", i, line, std::string(line % 90, 'x'));
                    ASSERT_EQ(found[text], 1) << text;
                }
            }
        }

        auto formatting = std::promise<void>{};
        auto written = std::promise<void>{};
        const auto waits_for_another_line = [&](const log::record& record) -> std::string {
            if (record.message == "slow") {
                formatting.set_value();
                EXPECT_EQ(written.get_future().wait_for(10s), std::future_status::ready);
            }
            return std::string{record.message};
        };
        const auto file = log::file::open(folder() / "app.log", {.format = waits_for_another_line});
        ASSERT_TRUE(file.has_value()) << file.error().detail();
        {
            const auto slow =
                std::jthread{[&] -> void { EXPECT_TRUE(file->write({.message = "slow"}).has_value()); }};
            ASSERT_EQ(formatting.get_future().wait_for(10s), std::future_status::ready);
            EXPECT_TRUE(file->write({.message = "quick"}).has_value());
            written.set_value();
        }
        EXPECT_EQ(content("app.log"), "quick\nslow\n");
    }

    TEST_F(log_file, a_failed_rotation_keeps_writing_and_tries_again_a_minute_later) {
        auto errors = std::vector<rei::error>{};
        auto file = std::optional<log::file>{};
        auto others = std::vector<std::jthread>{};
        const auto on_error = [&](const rei::error& error) -> void {
            errors.push_back(error);
            auto flushed = std::promise<void>{};
            auto done = flushed.get_future();
            others.emplace_back([&file, flushed = std::move(flushed)] mutable -> void {
                EXPECT_TRUE(file->flush().has_value());
                flushed.set_value();
            });
            EXPECT_EQ(done.wait_for(10s), std::future_status::ready);
        };
        auto opened = log::file::open(folder() / "app.log", {
                                                                .format = message_only,
                                                                .rotate = {.size = 8},
                                                                .on_error = on_error,
                                                            });
        ASSERT_TRUE(opened.has_value()) << opened.error().detail();
        file = std::move(*opened);
        const auto write = [&](std::string_view message, record_time time) -> void {
            EXPECT_TRUE(file->write({.time = time, .message = message}).has_value());
        };

        std::filesystem::create_directory(folder() / "app.20261221T230000Z.log");
        write("one two", midnight);
        write("three", midnight);
        ASSERT_EQ(errors.size(), 1);
        EXPECT_TRUE(errors.front().detail().contains("app.log")) << errors.front().detail();
        write("four", midnight + 59s);
        EXPECT_EQ(content("app.log"), "one two\nthree\nfour\n");
        write("five", midnight + 60s);
        EXPECT_EQ(content("app.log"), "five\n");
        EXPECT_EQ(content("app.20261221T230100Z.log"), "one two\nthree\nfour\n");
        EXPECT_EQ(errors.size(), 1);

#if !defined(_WIN32)
        auto allowed = rlimit{};
        ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &allowed), 0);
        const auto next_descriptor = ::dup(STDIN_FILENO);
        ::close(next_descriptor);
        auto lowered = allowed;
        lowered.rlim_cur = static_cast<rlim_t>(next_descriptor);
        ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &lowered), 0);
        write("six seven", midnight + 2h);
        ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &allowed), 0);

        ASSERT_EQ(errors.size(), 2);
        EXPECT_EQ(errors.back().code(), std::errc::too_many_files_open);
        EXPECT_EQ(content("app.log"), "five\nsix seven\n");
        write("eight", midnight + 1h);
        EXPECT_EQ(content("app.log"), "eight\n");
        EXPECT_EQ(content("app.20261222T000000Z.log"), "five\nsix seven\n");
#endif
    }
} // namespace rei::log::tests
