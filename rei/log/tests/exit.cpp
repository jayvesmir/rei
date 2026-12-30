#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>

#include "gtest/gtest.h"

#include "rei/log/log.hpp"

namespace rei::log::tests {
    namespace {
        class farewell {
          private:
            std::optional<log::logger> m_out;

          public:
            farewell() = default;
            farewell(const farewell&) = delete;
            auto operator=(const farewell&) -> farewell& = delete;
            ~farewell() {
                m_out->info("at the end");
                log::info("a free function at the end");
            }

            auto keep(const log::logger& out) -> void { m_out = out; }
        };

        auto exit_after_a_line(const std::filesystem::path& path) -> void {
            static auto last = farewell{};
            static const auto out = log::logger{
                "net",
                {},
                log::async{{}, *log::file::open(path, {.format = log::pattern{"{message}"}})},
            };

            last.keep(out);
            out.info("in main");
            log::info("a free function in main");
            std::exit(0);
        }

        auto exit_with_a_local_async(const std::filesystem::path& path) -> void {
            const auto out = log::logger{
                "app",
                {},
                log::async{
                    {},
                    *log::file::open(path, {.format = log::pattern{"{message}"}, .buffer = 4096}),
                },
            };

            out.critical("cannot go on");
            out.info("giving up");
            std::exit(1);
        }
    } // namespace

    TEST(log_exit, a_static_with_a_copy_logs_in_its_destructor) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        const auto path = std::filesystem::path{::testing::TempDir()} / "a_static_with_a_copy.log";
        std::filesystem::remove(path);

        EXPECT_EXIT(exit_after_a_line(path), ::testing::ExitedWithCode(0), "a free function at the end");
        auto input = std::ifstream{path, std::ios::binary};
        EXPECT_EQ((std::string{std::istreambuf_iterator<char>{input}, {}}), "in main\nat the end\n");
    }

    TEST(log_exit, a_local_async_is_flushed) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        const auto path = std::filesystem::path{::testing::TempDir()} / "a_local_async.log";
        std::filesystem::remove(path);

        EXPECT_EXIT(exit_with_a_local_async(path), ::testing::ExitedWithCode(1), "");
        auto input = std::ifstream{path, std::ios::binary};
        EXPECT_EQ((std::string{std::istreambuf_iterator<char>{input}, {}}), "cannot go on\ngiving up\n");
    }
} // namespace rei::log::tests
