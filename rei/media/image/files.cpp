#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "rei/core/ascii.hpp"
#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media {
    auto detail::read_file(const std::filesystem::path& file)
        -> std::expected<std::vector<std::byte>, rei::error> {
        if (auto status = std::error_code{}; std::filesystem::is_directory(file, status)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::is_a_directory),
                "failed to read " + core::detail::path_text(file),
            });
        }

        errno = 0;
        auto source = std::ifstream{file, std::ios::binary};
        auto bytes = std::vector<std::byte>{};
        auto piece = std::array<char, 16uz * 1024>{};
        while (source.read(piece.data(), static_cast<std::streamsize>(piece.size())) || source.gcount() > 0) {
            bytes.append_range(
                std::as_bytes(std::span{piece}.first(static_cast<std::size_t>(source.gcount()))));
        }

        if (!source.is_open() || source.bad()) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                "failed to read " + core::detail::path_text(file),
            });
        }

        return bytes;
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
                "failed to write " + core::detail::path_text(file),
            });
        }

        return {};
    }

    auto detail::has_extension(const std::filesystem::path& file,
                               std::span<const std::string_view> extensions) -> bool {
        const auto extension = core::detail::path_text(file.extension());
        return std::ranges::any_of(extensions, [&](std::string_view candidate) -> bool {
            return core::ascii_iequals(extension, candidate);
        });
    }

    auto detail::in_file(const rei::error& error, const std::filesystem::path& file) -> rei::error {
        return rei::error{
            error.code(),
            error.detail().empty() ? core::detail::path_text(file)
                                   : std::format("{}: {}", core::detail::path_text(file), error.detail()),
            error.location(),
        };
    }

    auto detail::unknown_extension(const std::filesystem::path& file,
                                   std::initializer_list<std::string_view> formats) -> rei::error {
        const auto extension = core::detail::path_text(file.extension());
        if (formats.size() == 1) {
            return rei::error{
                media::error_code::unknown_format,
                std::format("{}: {} doesn't use the extension '{}'", core::detail::path_text(file),
                            *formats.begin(), extension),
            };
        }

        return rei::error{
            media::error_code::unknown_format,
            std::format("{}: none of {} uses the extension '{}'", core::detail::path_text(file),
                        formats | std::views::join_with(std::string_view{", "}) |
                            std::ranges::to<std::string>(),
                        extension),
        };
    }
} // namespace rei::media
