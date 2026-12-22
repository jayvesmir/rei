#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <set>
#include <source_location>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/detail/program_name.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/journald.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"
#include "rei/log/syslog.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_literals;

    namespace {
        static_assert(log::sink<log::journald>);
        static_assert(log::sink<log::syslog>);

        struct datagram {
            std::string text;
            bool in_sealed_file{};
        };

        class service {
          private:
            std::filesystem::path m_folder;
            std::int32_t m_descriptor{-1};

          public:
            service() {
                auto folder = "/tmp/rei-log-XXXXXX"s;
                EXPECT_NE(::mkdtemp(folder.data()), nullptr);
                m_folder = folder;
                start();
            }
            service(const service&) = delete;
            auto operator=(const service&) -> service& = delete;
            ~service() {
                stop();
                std::filesystem::remove_all(m_folder);
            }

            [[nodiscard]] auto path() const -> std::filesystem::path { return m_folder / "socket"; }

            auto start() -> void {
                auto address = sockaddr_un{};
                address.sun_family = AF_UNIX;
                path().native().copy(address.sun_path, sizeof(address.sun_path) - 1);
                m_descriptor = ::socket(AF_UNIX, SOCK_DGRAM, 0);
                EXPECT_EQ(::bind(m_descriptor, reinterpret_cast<const sockaddr*>(&address), sizeof(address)),
                          0);
            }

            auto stop() -> void {
                ::close(std::exchange(m_descriptor, -1));
                std::filesystem::remove(path());
            }

            [[nodiscard]] auto receive() const -> std::optional<datagram> {
                auto text = std::string(1uz << 18, '\0');
                auto data = iovec{.iov_base = text.data(), .iov_len = text.size()};
                alignas(cmsghdr) auto control = std::array<std::byte, CMSG_SPACE(sizeof(std::int32_t))>{};
                auto message = msghdr{};
                message.msg_iov = &data;
                message.msg_iovlen = 1;
                message.msg_control = control.data();
                message.msg_controllen = control.size();

                const auto size = ::recvmsg(m_descriptor, &message, MSG_DONTWAIT);
                if (size == -1) {
                    return std::nullopt;
                }
                text.resize(static_cast<std::size_t>(size));

                const auto* const header = CMSG_FIRSTHDR(&message);
                if (header == nullptr) {
                    return datagram{.text = std::move(text)};
                }

                EXPECT_EQ(size, 0);
                auto file = std::int32_t{};
                std::memcpy(&file, CMSG_DATA(header), sizeof(file));
                auto sealed = false;
#if defined(__linux__)
                constexpr auto seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;
                sealed = (::fcntl(file, F_GET_SEALS) & seals) == seals;
#endif
                text.resize(static_cast<std::size_t>(::lseek(file, 0, SEEK_END)));
                EXPECT_EQ(::pread(file, text.data(), text.size(), 0), std::ssize(text));
                ::close(file);
                return datagram{.text = std::move(text), .in_sealed_file = sealed};
            }
        };
    } // namespace

    TEST(log_datagram, a_service_that_went_is_an_error_until_it_is_back) {
        const auto open_descriptors = [] -> std::set<std::int32_t> {
            auto open = std::set<std::int32_t>{};
            for (auto i = 0; i < 1'024; i++) {
                if (::fcntl(i, F_GETFD) != -1) {
                    open.insert(i);
                }
            }
            return open;
        };

        auto daemon = service{};
        const auto before = open_descriptors();
        {
            const auto journald = log::journald::open({.socket = daemon.path()});
            const auto syslog = log::syslog::open({.socket = daemon.path()});
            ASSERT_TRUE(journald.has_value() && syslog.has_value());

            auto opened = open_descriptors();
            std::erase_if(opened, [&](std::int32_t each) -> bool { return before.contains(each); });
            EXPECT_EQ(opened.size(), 2);
            for (const auto each : opened) {
                EXPECT_EQ(::fcntl(each, F_GETFD) & FD_CLOEXEC, FD_CLOEXEC);
            }

            daemon.stop();
            const auto missing = log::journald::open({.socket = daemon.path()});
            ASSERT_FALSE(missing.has_value());
            EXPECT_EQ(missing.error().code(), std::errc::no_such_file_or_directory);
            const auto too_long = log::syslog::open({.socket = std::string(200, 'x')});
            ASSERT_FALSE(too_long.has_value());
            EXPECT_EQ(too_long.error().code(), std::errc::filename_too_long);
            for (const auto& sink : {log::any_sink{*journald}, log::any_sink{*syslog}}) {
                const auto lost = sink.write({.message = "lost"});
                ASSERT_FALSE(lost.has_value());
                EXPECT_EQ(lost.error().code(), std::errc::no_such_file_or_directory);
            }

            daemon.start();
            for (const auto& sink : {log::any_sink{*journald}, log::any_sink{*syslog}}) {
                EXPECT_TRUE(sink.write({.message = "found"}).has_value());
                const auto received = daemon.receive();
                ASSERT_TRUE(received.has_value());
                EXPECT_TRUE(received->text.contains("found"));
            }
        }
        daemon.stop();
        daemon.start();
        EXPECT_EQ(open_descriptors(), before);
    }

    TEST(log_journald, sends_every_part_of_a_record) {
        const auto journal = service{};
        const auto sink = log::journald::open({.socket = journal.path(), .identifier = "app"});
        ASSERT_TRUE(sink.has_value());

        const auto time = std::chrono::sys_days{2026y / 12 / 22} + 12h + 4min + 31s + 208'123us;
        const auto location = std::source_location::current();
        const auto refused = log::error_value{
            .code = std::make_error_code(std::errc::connection_refused),
            .detail = "10.0.0.1:80",
        };
        const auto long_name = std::string(80, 'n');
        const auto fields = std::to_array<log::named_value>({
            {.name = "user.id", .value = std::int64_t{-7}, .in_message = true},
            {.name = "Query2", .value = std::string_view{"a\nb"}},
            {.name = "error", .value = refused},
            {.name = "later", .value = log::error_value{.code = std::make_error_code(std::errc::timed_out)}},
            {.name = "message", .value = true},
            {.name = "1st", .value = 0.1F},
            {.name = "_private", .value = 2.5},
            {.name = "", .value = std::string_view{}},
            {.name = long_name, .value = std::uint64_t{1}},
        });
        EXPECT_TRUE(sink->write({
                                    .time = time,
                                    .level = log::level::error,
                                    .logger = "net",
                                    .message = "first\nsecond",
                                    .fields = fields,
                                    .location = location,
                                    .thread = 7,
                                })
                        .has_value());

        const auto received = journal.receive();
        ASSERT_TRUE(received.has_value());
        EXPECT_EQ(received->text,
                  "MESSAGE\n\x0C\0\0\0\0\0\0\0first\nsecond\n"s +
                      "PRIORITY=3\n"
                      "SYSLOG_IDENTIFIER=app\n"
                      "LOGGER=net\n" +
                      std::format("CODE_FILE={}\nCODE_LINE={}\nCODE_FUNC={}\n", location.file_name(),
                                  location.line(), detail::function_name(location.function_name())) +
                      "TID=7\n"
                      "TIMESTAMP=2026-12-22T12:04:31.208123Z\n"
                      "USER_ID=-7\n" +
                      "QUERY2\n\x03\0\0\0\0\0\0\0a\nb\n"s + "ERROR=" + refused.code.message() +
                      ": 10.0.0.1:80\n"
                      "LATER=" +
                      std::make_error_code(std::errc::timed_out).message() +
                      "\n"
                      "FIELD_MESSAGE=true\n"
                      "FIELD_1ST=0.1\n"
                      "FIELD__PRIVATE=2.5\n"
                      "FIELD_=\n" +
                      std::string(64, 'N') + "=1\n" + std::format("ERRNO={}\n", ECONNREFUSED));

        const auto priorities = std::string_view{"776432"};
        const auto own_error = log::named_value{
            .name = "why",
            .value = log::error_value{.code = log::error_code::bad_pattern},
        };
        for (auto i = 0uz; i < priorities.size(); i++) {
            EXPECT_TRUE(sink->write({
                                        .time = time,
                                        .level = static_cast<log::level>(i),
                                        .message = "plain",
                                        .fields = {&own_error, 1},
                                        .thread = 7,
                                    })
                            .has_value());
            const auto plain = journal.receive();
            ASSERT_TRUE(plain.has_value());
            EXPECT_EQ(plain->text, std::format("MESSAGE=plain\nPRIORITY={}\nSYSLOG_IDENTIFIER=app\nTID=7\n"
                                               "TIMESTAMP=2026-12-22T12:04:31.208123Z\nWHY=bad pattern\n",
                                               priorities[i]));
        }

        log::journald{*sink}.level(log::level::error);
        EXPECT_EQ(sink->level(), log::level::error);
        EXPECT_TRUE(sink->write({.level = log::level::warning}).has_value());
        EXPECT_FALSE(journal.receive().has_value());
    }

    TEST(log_journald, passes_a_large_record_in_a_sealed_file) {
        const auto journal = service{};
        const auto sink = log::journald::open({.socket = journal.path(), .identifier = "app"});
        ASSERT_TRUE(sink.has_value());

        const auto large = std::string(1uz << 20, 'x');
        const auto sent = sink->write({.message = large});
        const auto received = journal.receive();
#if defined(__linux__)
        ASSERT_TRUE(sent.has_value()) << sent.error().code().message();
        ASSERT_TRUE(received.has_value());
        EXPECT_TRUE(received->in_sealed_file);
        EXPECT_TRUE(
            received->text.starts_with("MESSAGE=" + large + "\nPRIORITY=6\nSYSLOG_IDENTIFIER=app\nTID="));
        EXPECT_TRUE(received->text.ends_with("Z\n"));
#else
        ASSERT_FALSE(sent.has_value());
        EXPECT_EQ(sent.error().code(), std::errc::message_size);
        EXPECT_FALSE(received.has_value());
#endif
    }

    TEST(log_syslog, sends_one_line_that_the_socket_takes) {
        const auto daemon = service{};
        const auto time = std::chrono::sys_days{2026y / 12 / 2} + 3h + 4min + 5s;
        ::setenv("TZ", "EST5", 1);
        ::tzset();

        const auto own = log::syslog::open({.socket = daemon.path()});
        ASSERT_TRUE(own.has_value());
        EXPECT_TRUE(own->write({.time = time, .message = "started"}).has_value());
        const auto started = daemon.receive();
        ASSERT_TRUE(started.has_value());
        EXPECT_EQ(started->text, std::format("<14>Dec  1 22:04:05 {}[{}]: started",
                                             detail::program_name().value_or(""), ::getpid()));

        const auto sink = log::syslog::open({
            .level = log::level::info,
            .socket = daemon.path(),
            .identifier = "app",
            .facility = log::syslog_facility::local0,
        });
        ASSERT_TRUE(sink.has_value());
        const auto header = std::format("<132>Dec  1 22:04:05 app[{}]: ", ::getpid());
        const auto attempt = log::named_value{.name = "attempt", .value = std::int64_t{3}};
        EXPECT_TRUE(sink->write({
                                    .time = time,
                                    .level = log::level::warning,
                                    .logger = "net\n1",
                                    .message = "first\nsecond",
                                    .fields = {&attempt, 1},
                                })
                        .has_value());
        EXPECT_TRUE(sink->write({.level = log::level::debug, .message = "below the level"}).has_value());
        const auto line = daemon.receive();
        ASSERT_TRUE(line.has_value());
        EXPECT_EQ(line->text, header + "net     1: first     second attempt=3");
        EXPECT_FALSE(daemon.receive().has_value());

        for (const auto* const start : {"", "x"}) {
            auto message = std::string{start};
            for (auto i = 0; i < 200'000; i++) {
                message += "\u00E9";
            }
            EXPECT_TRUE(
                sink->write({.time = time, .level = log::level::warning, .message = message}).has_value());
            const auto cut = daemon.receive();
            ASSERT_TRUE(cut.has_value());
            EXPECT_GE(cut->text.size(), 1'023);
            EXPECT_LE(cut->text.size(), 1'024);
            EXPECT_TRUE((header + message).starts_with(cut->text));
            EXPECT_TRUE(cut->text.ends_with("\u00E9"));
        }
    }

#if defined(__linux__)
    TEST(log_journald, the_journal_gives_the_records_back) {
        if (!std::filesystem::is_socket(log::journald_options{}.socket) ||
            std::system("journalctl --lines=0 --quiet > /dev/null 2>&1") != 0) {
            GTEST_SKIP() << "this machine has no journal that this user can read";
        }

        const auto identifier = std::format("rei-log-{}-{}", ::getpid(),
                                            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto journald = log::journald::open({.identifier = identifier});
        const auto syslog = log::syslog::open({.identifier = identifier});
        ASSERT_TRUE(journald.has_value() && syslog.has_value());

        const auto large = std::string(1uz << 20, 'x');
        const auto attempt = log::named_value{.name = "attempt", .value = std::int64_t{3}};
        const auto record = log::record{
            .level = log::level::error,
            .logger = "net",
            .message = "first\nsecond",
            .fields = {&attempt, 1},
        };
        EXPECT_TRUE(journald->write(record).has_value());
        EXPECT_TRUE(journald->write({.message = large}).has_value());
        EXPECT_TRUE(syslog->write(record).has_value());

        const auto command =
            std::format("journalctl --output=json --all --no-pager SYSLOG_IDENTIFIER={} 2>&1", identifier);
        const auto until = std::chrono::steady_clock::now() + 20s;
        auto entries = std::string{};
        while (std::ranges::count(entries, '\n') < 3 && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(100ms);
            entries.clear();
            const auto output = std::unique_ptr<std::FILE, std::int32_t (*)(std::FILE*)>{
                ::popen(command.c_str(), "r"), ::pclose};
            ASSERT_NE(output, nullptr);
            auto piece = std::array<char, 4'096>{};
            for (auto size = 1uz; size > 0;) {
                size = std::fread(piece.data(), 1, piece.size(), output.get());
                entries.append(piece.data(), size);
            }
        }

        ASSERT_EQ(std::ranges::count(entries, '\n'), 3) << entries.substr(0, 1'000);
        for (const auto& part : {R"("MESSAGE":"first\nsecond")"s, R"("LOGGER":"net")"s, R"("ATTEMPT":"3")"s,
                                 R"("PRIORITY":"3")"s, R"("MESSAGE":")" + large + '"',
                                 R"("MESSAGE":"net: first     second attempt=3")"s,
                                 R"("_TRANSPORT":"syslog")"s, R"("SYSLOG_FACILITY":"1")"s}) {
            EXPECT_TRUE(entries.contains(part)) << part.substr(0, 100);
        }
    }
#endif
} // namespace rei::log::tests
