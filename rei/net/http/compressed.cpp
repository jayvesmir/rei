#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/compressed.hpp"
#include "rei/net/http/detail.hpp"
#include "rei/net/http/server.hpp"

namespace rei::net::http {
    namespace {
        using gzip_compressor = crypto::compressor<crypto::compression_format::gzip>;

        constexpr auto smallest_size = 1024uz;
        constexpr auto piece_size = 64uz * 1024;

        auto accepts_gzip(const http::request_head& head) -> bool {
            std::optional<bool> gzip;
            std::optional<bool> others;

            for (const auto& [name, value] : head.headers) {
                if (!core::ascii_iequals(name, "accept-encoding")) {
                    continue;
                }

                for (const auto& part : std::views::split(value, ',')) {
                    const std::string_view element{part};
                    const auto coding = detail::trim(element.substr(0, element.find(';')));
                    const auto weight_start = element.find('=');
                    const auto accepted =
                        weight_start == std::string_view::npos ||
                        detail::trim(element.substr(weight_start + 1)).find_first_not_of("0.") !=
                            std::string_view::npos;

                    if (core::ascii_iequals(coding, "gzip")) {
                        gzip = accepted;
                    } else if (coding == "*") {
                        others = accepted;
                    }
                }
            }

            return gzip.value_or(others.value_or(false));
        }

        auto is_compressible_type(std::string_view type) -> bool {
            constexpr auto applications = std::to_array<std::string_view>({
                "application/javascript",
                "application/json",
                "application/wasm",
                "application/xml",
            });

            const auto name = detail::trim(type.substr(0, type.find(';'))) |
                              std::views::transform(core::to_ascii_lower) | std::ranges::to<std::string>();
            return name.starts_with("text/") || name.ends_with("+json") || name.ends_with("+xml") ||
                   std::ranges::contains(applications, name);
        }

        auto forbids_transforms(const http::headers& headers) -> bool {
            return std::ranges::any_of(headers, [](const http::headers::field& field) -> bool {
                return core::ascii_iequals(field.first, "cache-control") &&
                       std::ranges::any_of(std::views::split(field.second, ','),
                                           [](const auto& directive) -> bool {
                                               return core::ascii_iequals(
                                                   detail::trim(std::string_view{directive}), "no-transform");
                                           });
            });
        }

        auto is_compressible(const http::response& response) -> bool {
            const auto type = response.headers.find("Content-Type");
            const auto size = response.body.size();

            return type && is_compressible_type(*type) && (!size || *size >= smallest_size) &&
                   !response.headers.find("Content-Encoding") && !response.headers.find("Content-Range") &&
                   !forbids_transforms(response.headers);
        }

        struct plain_source {
            http::body body;
            gzip_compressor compressor;
            std::vector<std::byte> plain = std::vector<std::byte>(piece_size);
            std::vector<std::byte> compressed{};
            std::size_t taken{};
            bool ended{};
        };

        auto compress_next(plain_source& source) -> std::expected<void, rei::error> {
            const auto read = source.body.read_some(source.plain);
            if (!read) {
                return std::unexpected(read.error());
            }

            source.ended = *read == 0;
            source.compressed.clear();
            source.taken = 0;

            auto mode = source.body.size() ? crypto::chunk_mode::collect : crypto::chunk_mode::flush;
            if (source.ended) {
                mode = crypto::chunk_mode::end;
            }

            return source.compressor.compress_chunk(std::span{source.plain}.first(*read), mode,
                                                    source.compressed);
        }

        auto compressed_reader(http::body body, gzip_compressor compressor) -> http::body_reader {
            auto source = std::make_shared<plain_source>(
                plain_source{.body = std::move(body), .compressor = std::move(compressor)});

            return [source = std::move(source)](
                       std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                while (source->taken == source->compressed.size() && !source->ended) {
                    if (auto next = compress_next(*source); !next) {
                        return std::unexpected(next.error());
                    }
                }

                const auto ready = std::span{source->compressed}.subspan(source->taken);
                const auto size = std::min(ready.size(), out.size());
                std::ranges::copy(ready.first(size), out.begin());
                source->taken += size;

                return size;
            };
        }

        auto compress_body(http::body body) -> std::expected<http::body, rei::error> {
            if (!body.streamed()) {
                return crypto::compress<crypto::compression_format::gzip>(body.bytes())
                    .transform([](std::vector<std::byte> data) -> http::body { return {std::move(data)}; });
            }

            return gzip_compressor::make().transform([&](gzip_compressor compressor) -> http::body {
                const auto live = body.live();
                auto packed = http::body::live(compressed_reader(std::move(body), std::move(compressor)));
                if (live) {
                    return packed;
                }

                return {http::body_reader{
                    [packed = std::move(packed)](std::span<std::byte> out) mutable
                        -> std::expected<std::size_t, rei::error> { return packed.read(out); },
                }};
            });
        }

        auto compress_response(http::response response) -> std::expected<http::response, rei::error> {
            auto body = compress_body(std::move(response.body));
            if (!body) {
                return std::unexpected(body.error());
            }

            response.body = std::move(*body);
            response.headers.set("Content-Encoding", "gzip");
            response.headers.remove("Accept-Ranges");
            if (const auto tag = response.headers.find("ETag"); tag && !tag->starts_with("W/")) {
                response.headers.set("ETag", std::format("W/{}", *tag));
            }

            return response;
        }
    } // namespace

    auto compressed(http::handler handler) -> http::handler {
        return [handler =
                    std::move(handler)](http::request& request) -> std::expected<http::response, rei::error> {
            auto response = handler(request);
            if (!response || !is_compressible(*response)) {
                return response;
            }

            response->headers.add("Vary", "Accept-Encoding");
            if (request.head().method == "HEAD" || !accepts_gzip(request.head())) {
                return response;
            }

            return compress_response(std::move(*response));
        };
    }
} // namespace rei::net::http
