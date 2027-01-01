#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "rei/core/ascii.hpp"
#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/utf8.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/folder.hpp"
#include "rei/net/http/server.hpp"

namespace rei::net::http {
    namespace {
#if defined(_WIN32)
        constexpr auto on_windows = true;
#else
        constexpr auto on_windows = false;
#endif

        constexpr std::string_view index_name = "index.html";

        struct content_type {
            std::string_view extension;
            std::string_view name;
        };

        constexpr auto content_types = std::to_array<content_type>({
            {.extension = ".avif", .name = "image/avif"},
            {.extension = ".css", .name = "text/css; charset=utf-8"},
            {.extension = ".gif", .name = "image/gif"},
            {.extension = ".htm", .name = "text/html; charset=utf-8"},
            {.extension = ".html", .name = "text/html; charset=utf-8"},
            {.extension = ".ico", .name = "image/x-icon"},
            {.extension = ".jpeg", .name = "image/jpeg"},
            {.extension = ".jpg", .name = "image/jpeg"},
            {.extension = ".js", .name = "text/javascript; charset=utf-8"},
            {.extension = ".json", .name = "application/json"},
            {.extension = ".mjs", .name = "text/javascript; charset=utf-8"},
            {.extension = ".mp3", .name = "audio/mpeg"},
            {.extension = ".mp4", .name = "video/mp4"},
            {.extension = ".pdf", .name = "application/pdf"},
            {.extension = ".png", .name = "image/png"},
            {.extension = ".svg", .name = "image/svg+xml"},
            {.extension = ".txt", .name = "text/plain; charset=utf-8"},
            {.extension = ".wasm", .name = "application/wasm"},
            {.extension = ".webm", .name = "video/webm"},
            {.extension = ".webp", .name = "image/webp"},
            {.extension = ".woff", .name = "font/woff"},
            {.extension = ".woff2", .name = "font/woff2"},
            {.extension = ".xml", .name = "application/xml"},
        });

        auto content_type_of(std::string_view name) -> std::string_view {
            const auto extension = name.substr(std::min(name.rfind('.'), name.size()));
            for (const auto& type : content_types) {
                if (core::ascii_iequals(type.extension, extension)) {
                    return type.name;
                }
            }

            return "application/octet-stream";
        }

        auto is_windows_device(std::string_view name) -> bool {
            constexpr auto devices =
                std::to_array<std::string_view>({"aux", "con", "conin$", "conout$", "nul", "prn"});
            constexpr auto port_numbers = std::to_array<std::string_view>(
                {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "\u00B9", "\u00B2", "\u00B3"});

            name = name.substr(0, name.find('.'));
            name = name.substr(0, name.find_last_not_of(' ') + 1);

            const auto kind = name.substr(0, 3);
            if (core::ascii_iequals(kind, "com") || core::ascii_iequals(kind, "lpt")) {
                return std::ranges::contains(port_numbers, name.substr(3));
            }

            return std::ranges::any_of(
                devices, [&](std::string_view device) -> bool { return core::ascii_iequals(name, device); });
        }

        auto names_an_entry(std::string_view segment) -> bool {
            if (segment.empty() || segment == "." || segment == ".." || segment.contains('\0')) {
                return false;
            }

            return !on_windows ||
                   (core::utf8::is_valid(segment) && !segment.contains('\\') && !segment.contains(':') &&
                    !segment.ends_with('.') && !segment.ends_with(' ') && !is_windows_device(segment));
        }

        auto find_inside(const std::filesystem::path& root, const std::filesystem::path& wanted)
            -> std::optional<std::filesystem::path> {
            std::error_code failed;
            auto found = std::filesystem::canonical(wanted, failed);
            if (failed ||
                std::mismatch(root.begin(), root.end(), found.begin(), found.end()).first != root.end()) {
                return std::nullopt;
            }

            return found;
        }

        auto http_date(std::filesystem::file_time_type time) -> std::string {
#if defined(_WIN32)
            using namespace std::chrono_literals;
            const auto seconds = std::chrono::sys_days{1601y / 1 / 1} +
                                 std::chrono::floor<std::chrono::seconds>(time.time_since_epoch());
#else
            const auto seconds =
                std::chrono::floor<std::chrono::seconds>(std::chrono::file_clock::to_sys(time));
#endif

            return std::format("{:%a, %d %b %Y %H:%M:%S} GMT", seconds);
        }

        auto open_body(const std::filesystem::path& path) -> std::expected<http::body, rei::error> {
            errno = 0;
            auto file = std::make_shared<std::ifstream>(path, std::ios::binary | std::ios::ate);
            const auto size = static_cast<std::uint64_t>(file->tellg());
            if (!file->seekg(0)) {
                return std::unexpected(rei::error{
                    {errno != 0 ? errno : EIO, std::generic_category()},
                    "failed to open " + core::detail::path_text(path),
                });
            }

            auto reader = [file = std::move(file), left = size](
                              std::span<std::byte> out) mutable -> std::expected<std::size_t, rei::error> {
                file->read(reinterpret_cast<char*>(out.data()),
                           static_cast<std::streamsize>(std::min<std::uint64_t>(out.size(), left)));
                if (file->bad()) {
                    return std::unexpected(rei::error{std::errc::io_error, "failed to read a served file"});
                }

                left -= static_cast<std::uint64_t>(file->gcount());
                return static_cast<std::size_t>(file->gcount());
            };

            return http::body{std::move(reader), size};
        }

        auto answer(const std::filesystem::path& root, std::string_view wildcard,
                    const http::request& request) -> std::expected<http::response, rei::error> {
            if (request.head().method != "GET" && request.head().method != "HEAD") {
                return http::response{
                    .status = http::status::method_not_allowed,
                    .headers = {{.name = "Allow", .value = "GET, HEAD"}},
                };
            }

            const auto url = request.path();
            const auto asks_for_folder = url.ends_with('/');
            auto wanted = request.param(wildcard);
            if (wanted.empty() && !asks_for_folder) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument,
                               "the route has no wildcard of the name given to serve_folder"});
            }
            if (asks_for_folder && wanted.ends_with('/')) {
                wanted.remove_suffix(1);
            }

            const auto allowed =
                std::ranges::all_of(std::views::split(wanted, '/'), [](const auto& segment) -> bool {
                    return names_an_entry(std::string_view{segment});
                });
            auto found = allowed ? find_inside(root, root / std::u8string{wanted.begin(), wanted.end()})
                                 : std::nullopt;

            std::error_code failed;
            const auto is_folder = found && std::filesystem::is_directory(*found, failed);
            if (is_folder) {
                found = find_inside(root, *found / index_name);
            }
            if (!found || (asks_for_folder && !is_folder) ||
                !std::filesystem::is_regular_file(*found, failed)) {
                return http::response{.status = http::status::not_found};
            }

            if (is_folder && !asks_for_folder) {
                auto location = std::format("./{}/", url.substr(url.rfind('/') + 1));
                if (const auto query = request.query()) {
                    location += std::format("?{}", *query);
                }

                return http::response{
                    .status = http::status::moved_permanently,
                    .headers = {{.name = "Location", .value = location}},
                };
            }

            const auto changed = std::filesystem::last_write_time(*found, failed);
            if (failed) {
                return http::response{.status = http::status::not_found};
            }

            const auto last_modified = http_date(changed);
            if (!request.header("if-none-match") && request.header("if-modified-since") == last_modified) {
                return http::response{
                    .status = http::status::not_modified,
                    .headers = {{.name = "Last-Modified", .value = last_modified}},
                };
            }

            return open_body(*found).transform([&](http::body body) -> http::response {
                return {
                    .headers =
                        {
                            {
                                .name = "Content-Type",
                                .value = content_type_of(is_folder ? index_name : wanted),
                            },
                            {.name = "Last-Modified", .value = last_modified},
                        },
                    .body = std::move(body),
                };
            });
        }
    } // namespace

    auto serve_folder(const std::filesystem::path& folder, std::string wildcard)
        -> std::expected<http::handler, rei::error> {
        std::error_code failed;
        auto root = std::filesystem::canonical(folder, failed);
        if (!failed && !std::filesystem::is_directory(root, failed)) {
            failed = std::make_error_code(std::errc::not_a_directory);
        }
        if (failed) {
            return std::unexpected(rei::error{failed, "failed to serve " + core::detail::path_text(folder)});
        }

        return [root = std::move(root), wildcard = std::move(wildcard)](
                   http::request& request) -> std::expected<http::response, rei::error> {
            return answer(root, wildcard, request);
        };
    }
} // namespace rei::net::http
