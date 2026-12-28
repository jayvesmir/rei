#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/log/compression.hpp"
#include "rei/log/file.hpp"
#include "rei/log/record.hpp"

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_literals;

    namespace {
        using crypto::compression_format;

        constexpr auto midnight = std::chrono::system_clock::time_point{
            std::chrono::sys_days{std::chrono::December / 21 / 2026} + 23h,
        };

        const auto message_only = [](const log::record& record) -> std::string {
            return std::string{record.message};
        };

        auto empty_folder(std::string_view name) -> std::filesystem::path {
            auto folder = std::filesystem::path{::testing::TempDir()} / name;
            std::filesystem::remove_all(folder);
            std::filesystem::create_directories(folder);
            return folder;
        }

        auto files_in(const std::filesystem::path& folder) -> std::size_t {
            const auto entries = std::filesystem::directory_iterator{folder};
            return static_cast<std::size_t>(std::distance(begin(entries), end(entries)));
        }

        auto wait_until_gone(const std::filesystem::path& path) -> void {
            const auto end = std::chrono::steady_clock::now() + 30s;
            auto refused = std::error_code{};
            while (std::filesystem::exists(path, refused) || refused) {
                ASSERT_LT(std::chrono::steady_clock::now(), end) << path;
                std::this_thread::sleep_for(1ms);
            }
        }

        template <compression_format Format> auto unpacked(const std::filesystem::path& path) -> std::string {
            auto input = std::ifstream{path, std::ios::binary};
            const auto packed = std::string{std::istreambuf_iterator<char>{input}, {}};
            const auto bytes = crypto::decompress<Format>(std::as_bytes(std::span{packed}), std::nullopt);
            if (!bytes) {
                return bytes.error().detail();
            }

            return {reinterpret_cast<const char*>(bytes->data()), bytes->size()};
        }
    } // namespace

    TEST(log_compression, a_rotated_file_unpacks_to_its_lines_and_no_writer_waits_for_it) {
        for (const auto& [archiver, extension, unpack, keep] : {
                 std::tuple{log::compressed<compression_format::gzip>(), ".gz"s,
                            &unpacked<compression_format::gzip>, std::optional{2uz}},
                 std::tuple{log::compressed<compression_format::zstd>(), ".zst"s,
                            &unpacked<compression_format::zstd>, std::optional{2uz}},
                 std::tuple{log::compressed<compression_format::brotli>(), ".br"s,
                            &unpacked<compression_format::brotli>, std::optional<std::size_t>{}},
             }) {
            constexpr auto rotations = 4uz;
            const auto folder = empty_folder("log_compression_rotated");
            const auto rotated = [&](std::size_t number) -> std::filesystem::path {
                return folder / std::format("app.20261221T230000Z{}.log",
                                            number == 1 ? "" : std::format(".{}", number));
            };

            auto packs = std::atomic<std::size_t>{};
            auto errors = std::atomic<std::size_t>{};
            auto packing = std::promise<void>{};
            auto written = std::promise<void>{};
            const auto pack = [&](const std::filesystem::path& from,
                                  const std::filesystem::path& into) -> std::expected<void, rei::error> {
                auto packed = archiver.pack(from, into);
                if (packs++ == 0) {
                    packing.set_value();
                    EXPECT_EQ(written.get_future().wait_for(10s), std::future_status::ready);
                }
                return packed;
            };
            const auto file = log::file::open(
                folder / "app.log",
                {
                    .format = message_only,
                    .rotate =
                        {
                            .size = 300'000,
                            .keep = keep,
                            .compress = log::archiver{.extension = archiver.extension, .pack = pack},
                        },
                    .on_error = [&](const rei::error& /*error*/) -> void { errors++; },
                });
            ASSERT_TRUE(file.has_value()) << file.error().detail();

            auto texts = std::vector<std::string>(1);
            for (auto i = 0uz; texts.size() <= rotations; i++) {
                const auto message = std::format("line {} is {}", i, i * i);
                const auto rotates = texts.back().size() + message.size() + 1 > 300'000;
                if (rotates) {
                    texts.emplace_back();
                }
                texts.back() += message + "\n";
                EXPECT_TRUE(file->write({.time = midnight, .message = message}).has_value());
                if (rotates && texts.size() == 2) {
                    ASSERT_EQ(packing.get_future().wait_for(10s), std::future_status::ready);
                }
            }

            const auto oldest = keep ? rotations - *keep + 1 : 1;
            for (auto number = 1uz; number <= rotations; number++) {
                EXPECT_EQ(std::filesystem::exists(rotated(number)), number >= oldest) << number;
            }
            written.set_value();
            for (auto number = oldest; number <= rotations; number++) {
                wait_until_gone(rotated(number));
                EXPECT_EQ(unpack(rotated(number) += extension), texts[number - 1]) << number;
            }
            EXPECT_EQ(files_in(folder), 1 + rotations - oldest + 1);
            EXPECT_EQ(packs.load(), keep ? 1 + *keep : rotations);

            const auto more = std::string(300'000, 'x');
            EXPECT_TRUE(file->write({.time = midnight, .message = more}).has_value());
            EXPECT_EQ(std::filesystem::exists(rotated(oldest) += extension), !keep);
            wait_until_gone(rotated(rotations + 1));
            EXPECT_EQ(unpack(rotated(rotations + 1) += extension), texts.back());
            EXPECT_EQ(errors.load(), 0);
        }
    }

    TEST(log_compression, an_archive_takes_the_place_of_a_file_and_of_nothing_else) {
        const auto folder = empty_folder("log_compression_place");
        const auto zstd = log::compressed<compression_format::zstd>();
        const auto rotated = folder / "app.20261219T230000Z.log";
        const auto part = folder / "app.20261219T230000Z.log.zst.part";
        std::ofstream{rotated, std::ios::binary} << "line\n";
        std::ofstream{part, std::ios::binary} << "half of an archive, and longer than the whole new one";
        const auto packed = zstd.pack(rotated, part);
        ASSERT_TRUE(packed.has_value()) << packed.error().detail();
        EXPECT_EQ(unpacked<compression_format::zstd>(part), "line\n");

        std::filesystem::remove(part);
        std::filesystem::create_directory(part);
        auto told = std::promise<std::string>{};
        {
            const auto file = log::file::open(
                folder / "app.log",
                {
                    .rotate = {.daily = true, .compress = zstd},
                    .on_error = [&told](const rei::error& error) -> void { told.set_value(error.detail()); },
                });
            ASSERT_TRUE(file.has_value()) << file.error().detail();
            auto heard = told.get_future();
            ASSERT_EQ(heard.wait_for(10s), std::future_status::ready);
            EXPECT_TRUE(heard.get().starts_with("failed to open "));
        }
        EXPECT_TRUE(std::filesystem::exists(rotated));
        EXPECT_TRUE(std::filesystem::is_directory(part));
    }

    TEST(log_compression, what_a_crash_the_end_or_a_failure_left_is_packed_at_the_next_open) {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        const auto folder = empty_folder("log_compression_left");
        const auto first = folder / "app.20261219T230000Z.log";
        const auto second = folder / "app.20261220T230000Z.2.log";
        const auto text = std::string(100'000, 'x') + "\n";
        std::ofstream{first, std::ios::binary} << text;
        std::ofstream{second, std::ios::binary} << "second\n";
        std::ofstream{folder / "app.20261219T230000Z.log.zst"} << "from before its original was deleted";
        std::ofstream{folder / "app.20261220T230000Z.2.log.zst.part"} << "half";
        std::ofstream{folder / "app.20261218T230000Z.txt.zst.part"} << "half of a neighbor's";

        const auto dropped = std::make_shared<std::promise<std::string>>();
        auto file = std::optional<log::file>{};
        const auto open = [&](decltype(log::archiver::pack) pack) -> void {
            auto opened = log::file::open(
                folder / "app.log",
                {
                    .rotate =
                        {
                            .daily = true,
                            .keep = 2,
                            .compress = log::archiver{.extension = ".zst", .pack = std::move(pack)},
                        },
                    .on_error = [&file, dropped](const rei::error& error) -> void {
                        file.reset();
                        dropped->set_value(error.detail());
                    },
                });
            ASSERT_TRUE(opened.has_value()) << opened.error().detail();
            file = std::move(*opened);
        };
        const auto zstd = log::compressed<compression_format::zstd>();

        auto started = std::promise<void>{};
        open([&](const std::filesystem::path& from,
                 const std::filesystem::path& into) -> std::expected<void, rei::error> {
            EXPECT_EQ(from.filename(), first.filename());
            started.set_value();
            while (!detail::packing_stopped()) {
                std::this_thread::yield();
            }
            return zstd.pack(from, into);
        });
        ASSERT_EQ(started.get_future().wait_for(10s), std::future_status::ready);
        file.reset();
        auto told = dropped->get_future();
        EXPECT_EQ(told.wait_for(0s), std::future_status::timeout);
        EXPECT_TRUE(std::filesystem::exists(first));
        EXPECT_TRUE(std::filesystem::exists(second));
        EXPECT_EQ(files_in(folder), 5);

        const auto opened = std::make_shared<std::promise<void>>();
        EXPECT_EXIT(
            {
                open([opened](const std::filesystem::path& /*from*/,
                              const std::filesystem::path& into) -> std::expected<void, rei::error> {
                    opened->get_future().wait();
                    std::ofstream{into} << "half";
                    return std::unexpected(rei::error{std::make_error_code(std::errc::io_error), "told"});
                });
                opened->set_value();
                std::exit(told.wait_for(10s) == std::future_status::ready && told.get() == "told" ? 0 : 1);
            },
            ::testing::ExitedWithCode(0), "");
        EXPECT_TRUE(std::filesystem::exists(first));
        EXPECT_TRUE(std::filesystem::exists(second));
        EXPECT_EQ(files_in(folder), 5);

        open(zstd.pack);
        wait_until_gone(first);
        wait_until_gone(second);
        file.reset();
        EXPECT_EQ(unpacked<compression_format::zstd>(folder / "app.20261219T230000Z.log.zst"), text);
        EXPECT_EQ(unpacked<compression_format::zstd>(folder / "app.20261220T230000Z.2.log.zst"), "second\n");
        EXPECT_EQ(files_in(folder), 4);
    }
} // namespace rei::log::tests
