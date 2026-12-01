#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media {
    auto detail::read_file(const std::filesystem::path& file)
        -> std::expected<std::vector<std::byte>, rei::error> {
        errno = 0;
        auto source = std::ifstream{file, std::ios::binary};
        const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{source}, {}};

        if (!source.is_open() || source.bad()) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                "failed to read " + file.string(),
            });
        }

        return std::as_bytes(std::span{bytes}) | std::ranges::to<std::vector>();
    }

    auto detail::write_file(const std::filesystem::path& file, std::span<const std::byte> data)
        -> std::expected<void, rei::error> {
        errno = 0;
        auto output = std::ofstream{file, std::ios::binary | std::ios::trunc};
        output.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        output.close();

        if (output.fail()) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                "failed to write " + file.string(),
            });
        }

        return {};
    }

    auto detail::has_extension(const std::filesystem::path& file,
                               std::span<const std::string_view> extensions) -> bool {
        const auto extension = file.extension().string();
        return std::ranges::any_of(extensions, [&](std::string_view candidate) -> bool {
            return core::ascii_iequals(extension, candidate);
        });
    }

    auto detail::in_file(const rei::error& error, const std::filesystem::path& file) -> rei::error {
        return rei::error{
            error.code(),
            error.detail().empty() ? file.string() : std::format("{}: {}", file.string(), error.detail()),
            error.location(),
        };
    }

    auto detail::unknown_extension(const std::filesystem::path& file,
                                   std::initializer_list<std::string_view> formats) -> rei::error {
        const auto extension = file.extension().string();
        if (formats.size() == 1) {
            return rei::error{
                media::error_code::unknown_format,
                std::format("{}: {} doesn't use the extension '{}'", file.string(), *formats.begin(),
                            extension),
            };
        }

        return rei::error{
            media::error_code::unknown_format,
            std::format("{}: none of {} uses the extension '{}'", file.string(),
                        formats | std::views::join_with(std::string_view{", "}) |
                            std::ranges::to<std::string>(),
                        extension),
        };
    }
} // namespace rei::media
