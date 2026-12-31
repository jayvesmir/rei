#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/mapped_file.hpp"

namespace rei::core::tests {
    namespace {
        auto write_file(const std::filesystem::path& file, std::span<const std::byte> bytes) -> void {
            auto output = std::ofstream{file, std::ios::binary | std::ios::trunc};
            output.write(reinterpret_cast<const char*>(bytes.data()),
                         static_cast<std::streamsize>(bytes.size()));
        }
    } // namespace

    TEST(mapped_file, maps_a_file_and_keeps_its_bytes_through_a_move) {
        auto content = std::vector<std::byte>(10'000);
        for (auto i = 0uz; i < content.size(); i++) {
            content[i] = static_cast<std::byte>(i * 7);
        }
        const auto file = std::filesystem::path{::testing::TempDir()} / "mapped_file_maps.bin";
        write_file(file, content);

        auto moved = std::optional<core::mapped_file>{};
        auto original = std::span<const std::byte>{};
        {
            auto opened = core::mapped_file::open(file);
            ASSERT_TRUE(opened.has_value()) << opened.error().detail();
            original = opened->bytes();

            moved.emplace(std::move(*opened));
            ASSERT_TRUE(opened->bytes().empty());
        }
        EXPECT_EQ(moved->bytes().data(), original.data());
        EXPECT_TRUE(std::ranges::equal(moved->bytes(), content));

        auto assigned = core::mapped_file::open(file);
        ASSERT_TRUE(assigned.has_value()) << assigned.error().detail();
        *assigned = std::move(*moved);
        ASSERT_TRUE(moved->bytes().empty());
        moved.reset();

        EXPECT_EQ(assigned->bytes().data(), original.data());
        EXPECT_TRUE(std::ranges::equal(assigned->bytes(), content));
    }

    TEST(mapped_file, an_empty_file_is_an_empty_span) {
        const auto file = std::filesystem::path{::testing::TempDir()} / "mapped_file_empty.bin";
        write_file(file, {});

        const auto mapped = core::mapped_file::open(file);
        ASSERT_TRUE(mapped.has_value()) << mapped.error().detail();
        EXPECT_TRUE(mapped->bytes().empty());
    }

    TEST(mapped_file, a_file_still_open_for_writing_is_mapped_as_far_as_it_is_written) {
        const auto file = std::filesystem::path{::testing::TempDir()} / "mapped_file_open.log";
        auto output = std::ofstream{file, std::ios::binary | std::ios::trunc};
        output << "line" << std::flush;

        const auto mapped = core::mapped_file::open(file);
        ASSERT_TRUE(mapped.has_value()) << mapped.error().detail();
        EXPECT_EQ(mapped->bytes().size(), 4u);
    }

    TEST(mapped_file, a_missing_file_is_an_error_that_names_the_path) {
        const auto directory = std::filesystem::path{::testing::TempDir()};
        const auto missing = directory / u8"mapped_file_\u65E5\u672C.bin";
        const auto name = missing.u8string();

        const auto mapped = core::mapped_file::open(missing);
        ASSERT_FALSE(mapped.has_value());
        EXPECT_EQ(mapped.error().code(), std::errc::no_such_file_or_directory);
        EXPECT_TRUE(mapped.error().detail().contains(std::string{name.begin(), name.end()}))
            << mapped.error().detail();

        for (const auto& path : {directory, std::filesystem::path{"/dev/null"}}) {
            const auto refused = core::mapped_file::open(path);
            ASSERT_FALSE(refused.has_value()) << path;
            EXPECT_NE(refused.error().detail().find(path.string()), std::string::npos)
                << refused.error().detail();
        }

#if !defined(_WIN32)
        const auto pipe = directory / "mapped_file_pipe";
        ASSERT_EQ(::mkfifo(pipe.c_str(), 0600), 0);
        const auto unread = core::mapped_file::open(pipe);
        ASSERT_FALSE(unread.has_value());
        EXPECT_EQ(unread.error().code(), std::errc::no_such_device);
#endif
    }

    TEST(mapped_file, a_folder_and_a_file_without_a_size_are_refused) {
        const auto folder = core::mapped_file::open(::testing::TempDir());
        ASSERT_FALSE(folder.has_value());
        EXPECT_EQ(folder.error().code(), std::errc::is_a_directory);

#if defined(__linux__)
        const auto unsized_file = core::mapped_file::open("/proc/self/status");
        ASSERT_FALSE(unsized_file.has_value());
        EXPECT_EQ(unsized_file.error().code(), std::errc::no_such_device);
        EXPECT_TRUE(unsized_file.error().detail().contains("size of 0")) << unsized_file.error().detail();
#endif
    }
} // namespace rei::core::tests
