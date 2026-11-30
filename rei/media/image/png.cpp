#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <png.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/png.hpp"

namespace rei::media {
    struct png::decoder::state {
        std::span<const std::byte> data;
        media::image_info info;
        std::uint8_t depth;
        std::vector<std::byte> icc;
        std::vector<std::byte> exif;
    };

    namespace {
        constexpr auto extensions = std::to_array<std::string_view>({".png"});
        constexpr auto swaps = std::endian::native == std::endian::little;

        struct failure {
            bool truncated;
            std::array<char, 256> message;
        };

        struct input {
            std::span<const std::byte> data;
            std::size_t offset;
        };

        [[noreturn]] auto on_error(png_structp png, png_const_charp message) -> void {
            auto& failed = *static_cast<failure*>(png_get_error_ptr(png));
            failed.message.fill('\0');
            std::ranges::copy(std::string_view{message}.substr(0, failed.message.size() - 1),
                              failed.message.begin());
            png_longjmp(png, 1);
        }

        auto on_warning([[maybe_unused]] png_structp png, [[maybe_unused]] png_const_charp message) -> void {}

        auto on_read(png_structp png, png_bytep target, std::size_t length) -> void {
            auto& source = *static_cast<input*>(png_get_io_ptr(png));
            if (length > source.data.size() - source.offset) {
                auto& failed = *static_cast<failure*>(png_get_error_ptr(png));
                failed.truncated = true;
                png_error(png, "the file ends early");
            }

            std::memcpy(target, source.data.subspan(source.offset, length).data(), length);
            source.offset += length;
        }

        auto on_write(png_structp png, png_bytep data, std::size_t length) -> void {
            auto& output = *static_cast<std::vector<std::byte>*>(png_get_io_ptr(png));
            output.append_range(std::as_bytes(std::span{data, length}));
        }

        auto on_flush([[maybe_unused]] png_structp png) -> void {}

        struct png_reader {
            failure failed{};
            input source;
            png_structp png;
            png_infop info{};

            png_reader(std::span<const std::byte> data, std::uint32_t width_limit,
                       std::uint32_t height_limit) noexcept
                : source{.data = data, .offset = 0},
                  png(png_create_read_struct(PNG_LIBPNG_VER_STRING, &failed, on_error, on_warning)) {
                if (png != nullptr) {
                    info = png_create_info_struct(png);
                    png_set_read_fn(png, &source, on_read);
                    png_set_user_limits(png, width_limit, height_limit);
                }
            }

            png_reader(const png_reader& other) = delete;
            auto operator=(const png_reader& other) -> png_reader& = delete;
            ~png_reader() { png_destroy_read_struct(&png, &info, nullptr); }
        };

        struct png_writer {
            failure failed{};
            png_structp png;
            png_infop info{};

            explicit png_writer(std::vector<std::byte>& output) noexcept
                : png(png_create_write_struct(PNG_LIBPNG_VER_STRING, &failed, on_error, on_warning)) {
                if (png != nullptr) {
                    info = png_create_info_struct(png);
                    png_set_write_fn(png, &output, on_write, on_flush);
                    png_set_user_limits(png, PNG_UINT_31_MAX, PNG_UINT_31_MAX);
                }
            }

            png_writer(const png_writer& other) = delete;
            auto operator=(const png_writer& other) -> png_writer& = delete;
            ~png_writer() { png_destroy_write_struct(&png, &info); }
        };

        auto error_of(const failure& failed, media::error_code otherwise) -> rei::error {
            if (failed.truncated) {
                return rei::error{media::error_code::truncated, "the png ends early"};
            }

            return rei::error{otherwise, std::format("libpng: {}", failed.message.data())};
        }

        auto read_info(png_structp png, png_infop info) -> bool {
            if (setjmp(png_jmpbuf(png)) != 0) {
                return false;
            }

            png_read_info(png, info);
            return true;
        }

        auto prepare(png_structp png, png_infop info, const detail::layout& stored,
                     const detail::layout& wanted) -> bool {
            if (setjmp(png_jmpbuf(png)) != 0) {
                return false;
            }

            png_set_expand(png);
            if (wanted.color && !stored.color) {
                png_set_gray_to_rgb(png);
            }
            if (wanted.sample_bytes < stored.sample_bytes) {
                png_set_scale_16(png);
            }
            if (wanted.sample_bytes > stored.sample_bytes) {
                png_set_expand_16(png);
            }
            if (stored.alpha && !wanted.alpha) {
                png_set_strip_alpha(png);
            }
            if (wanted.alpha && !stored.alpha) {
                png_set_add_alpha(png, 0xffff, PNG_FILLER_AFTER);
            }
            if (wanted.bgr) {
                png_set_bgr(png);
            }
            if (wanted.sample_bytes == 2 && swaps) {
                png_set_swap(png);
            }

            png_set_interlace_handling(png);
            png_read_update_info(png, info);
            return true;
        }

        auto read_rows(png_structp png, std::span<png_bytep> rows) -> bool {
            if (setjmp(png_jmpbuf(png)) != 0) {
                return false;
            }

            png_read_image(png, rows.data());
            png_read_end(png, nullptr);
            return true;
        }

        auto write(png_structp png, png_infop info, const media::const_pixels& source,
                   std::uint8_t compression, std::span<png_bytep> rows) -> bool {
            if (setjmp(png_jmpbuf(png)) != 0) {
                return false;
            }

            const auto layout = detail::layout_of(source.info.format);
            const auto color = source.info.color;
            png_set_IHDR(png, info, source.info.width, source.info.height, layout.sample_bytes * 8,
                         (layout.color ? PNG_COLOR_MASK_COLOR : 0) |
                             (layout.alpha ? PNG_COLOR_MASK_ALPHA : 0),
                         PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);

            if (!source.icc.empty()) {
                png_set_iCCP(png, info, "ICC profile", PNG_COMPRESSION_TYPE_BASE,
                             reinterpret_cast<png_const_bytep>(source.icc.data()),
                             static_cast<png_uint_32>(source.icc.size()));
            } else if (color == media::srgb) {
                png_set_sRGB(png, info, PNG_sRGB_INTENT_PERCEPTUAL);
            } else if (color.primaries != media::primaries::unspecified &&
                       color.transfer != media::transfer::unspecified) {
                png_set_cICP(png, info, std::to_underlying(color.primaries),
                             std::to_underlying(color.transfer), 0, 1);
            }

            png_set_compression_level(png, compression);
            png_write_info(png, info);
            if (layout.bgr) {
                png_set_bgr(png);
            }
            if (layout.sample_bytes == 2 && swaps) {
                png_set_swap(png);
            }

            png_write_image(png, rows.data());
            png_write_end(png, nullptr);
            return true;
        }
    } // namespace

    png::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}

    png::decoder::decoder(decoder&& other) noexcept = default;

    auto png::decoder::operator=(decoder&& other) noexcept -> decoder& = default;

    png::decoder::~decoder() = default;

    auto png::decoder::info() const noexcept -> const media::image_info& {
        return m_state->info;
    }

    auto png::decoder::metadata() const noexcept -> media::image_metadata {
        return {
            .depth = m_state->depth,
            .orientation = media::orientation::upright,
            .icc = m_state->icc,
            .exif = m_state->exif,
        };
    }

    auto png::decoder::accepts(media::pixel_format format, media::alpha_mode alpha) const noexcept -> bool {
        const auto stored = detail::layout_of(m_state->info.format);
        const auto wanted = detail::layout_of(format);

        return wanted.channels != 0 && (wanted.color || !stored.color) &&
               (!wanted.alpha || !stored.alpha || alpha == m_state->info.alpha);
    }

    auto png::decoder::read(media::pixels destination) -> std::expected<void, rei::error> {
        const auto& stored = m_state->info;
        if (auto fits = detail::check(destination, "destination"); !fits) {
            return fits;
        }
        if (destination.info.width != stored.width || destination.info.height != stored.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the destination is {}x{}, the png {}x{}", destination.info.width,
                            destination.info.height, stored.width, stored.height),
            });
        }
        if (!accepts(destination.info.format, destination.info.alpha)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "libpng can't write the destination's pixel format and alpha mode, a "
                "media::basic_image_decoder can",
            });
        }

        auto reader = png_reader{m_state->data, stored.width, stored.height};
        if (reader.png == nullptr || reader.info == nullptr) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::not_enough_memory),
                "libpng couldn't allocate its reader",
            });
        }
        if (!read_info(reader.png, reader.info) ||
            !prepare(reader.png, reader.info, detail::layout_of(stored.format),
                     detail::layout_of(destination.info.format))) {
            return std::unexpected(error_of(reader.failed, media::error_code::invalid_data));
        }

        const auto row_bytes = destination.info.row_bytes();
        if (png_get_rowbytes(reader.png, reader.info) != row_bytes) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("libpng would write rows of {} bytes where {} were asked for",
                            png_get_rowbytes(reader.png, reader.info), row_bytes),
            });
        }

        const auto stride = destination.stride.value_or(row_bytes);
        auto rows = std::vector<png_bytep>(stored.height);
        for (auto y = std::uint32_t{}; y < stored.height; y++) {
            rows[y] = reinterpret_cast<png_bytep>(destination.data.subspan(y * stride, row_bytes).data());
        }

        if (!read_rows(reader.png, rows)) {
            return std::unexpected(error_of(reader.failed, media::error_code::invalid_data));
        }

        return {};
    }

    auto png::name() noexcept -> std::string_view {
        return "png";
    }

    auto png::extensions() noexcept -> std::span<const std::string_view> {
        return media::extensions;
    }

    auto png::matches(std::span<const std::byte> data) noexcept -> bool {
        return data.size() >= 8 && png_sig_cmp(reinterpret_cast<png_const_bytep>(data.data()), 0, 8) == 0;
    }

    auto png::open(std::span<const std::byte> data, const media::decode_options& options)
        -> std::expected<png::decoder, rei::error> {
        if (!png::matches(data)) {
            return std::unexpected(rei::error{media::error_code::unknown_format, "not a png"});
        }

        const auto word = [&](std::size_t offset) -> std::uint32_t {
            return png_get_uint_32(reinterpret_cast<png_const_bytep>(data.subspan(offset, 4).data()));
        };
        if (options.max_pixels && data.size() >= 24 && word(12) == 0x49484452) {
            const auto width = word(16);
            const auto height = word(20);
            const auto count = std::uint64_t{width} * height;
            if (count > *options.max_pixels) {
                return std::unexpected(rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the png is {}x{}, {} pixels against a limit of {}", width, height, count,
                                *options.max_pixels),
                });
            }
        }

        const auto limit = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(options.max_pixels.value_or(PNG_UINT_31_MAX), PNG_UINT_31_MAX));
        auto reader = png_reader{data, limit, limit};
        if (reader.png == nullptr || reader.info == nullptr) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::not_enough_memory),
                "libpng couldn't allocate its reader",
            });
        }
        if (!read_info(reader.png, reader.info)) {
            return std::unexpected(error_of(reader.failed, media::error_code::invalid_data));
        }

        const auto type = png_get_color_type(reader.png, reader.info);
        const auto depth = png_get_bit_depth(reader.png, reader.info);
        const auto color = (type & PNG_COLOR_MASK_COLOR) != 0;
        const auto alpha =
            (type & PNG_COLOR_MASK_ALPHA) != 0 || png_get_valid(reader.png, reader.info, PNG_INFO_tRNS) != 0;
        const auto wide = depth == 16;

        auto format = wide ? media::pixel_format::gray16 : media::pixel_format::gray8;
        if (color && alpha) {
            format = wide ? media::pixel_format::rgba16 : media::pixel_format::rgba8;
        } else if (color) {
            format = wide ? media::pixel_format::rgb16 : media::pixel_format::rgb8;
        } else if (alpha) {
            format = wide ? media::pixel_format::gray_alpha16 : media::pixel_format::gray_alpha8;
        }

        auto state = std::make_unique<png::decoder::state>();
        state->data = data;
        state->depth = depth;
        state->info = {
            .width = png_get_image_width(reader.png, reader.info),
            .height = png_get_image_height(reader.png, reader.info),
            .format = format,
        };

        png_charp name = nullptr;
        png_bytep profile = nullptr;
        auto method = int{};
        auto profile_size = png_uint_32{};
        const auto has_icc =
            png_get_iCCP(reader.png, reader.info, &name, &method, &profile, &profile_size) != 0;
        if (has_icc) {
            state->icc = std::as_bytes(std::span{profile, profile_size}) | std::ranges::to<std::vector>();
        }

        auto primaries = png_byte{};
        auto transfer = png_byte{};
        auto matrix = png_byte{};
        auto full_range = png_byte{};
        auto intent = int{};
        if (png_get_cICP(reader.png, reader.info, &primaries, &transfer, &matrix, &full_range) != 0) {
            state->info.color = {
                .primaries = static_cast<media::primaries>(primaries),
                .transfer = static_cast<media::transfer>(transfer),
            };
        } else if (png_get_sRGB(reader.png, reader.info, &intent) != 0) {
            state->info.color = media::srgb;
        } else if (has_icc) {
            state->info.color = {
                .primaries = media::primaries::unspecified,
                .transfer = media::transfer::unspecified,
            };
        }

        png_bytep exif = nullptr;
        auto exif_size = png_uint_32{};
        if (png_get_eXIf_1(reader.png, reader.info, &exif_size, &exif) != 0) {
            state->exif = std::as_bytes(std::span{exif, exif_size}) | std::ranges::to<std::vector>();
        }

        return png::decoder{std::move(state)};
    }

    auto png::encode(media::const_pixels source) const -> std::expected<std::vector<std::byte>, rei::error> {
        if (auto fits = detail::check(source, "source"); !fits) {
            return std::unexpected(fits.error());
        }
        if (source.info.width == 0 || source.info.height == 0 || source.info.width > PNG_UINT_31_MAX ||
            source.info.height > PNG_UINT_31_MAX) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a png can't be {}x{} pixels", source.info.width, source.info.height),
            });
        }
        if (compression > 9) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("png compression goes from 0 to 9, not {}", compression),
            });
        }

        auto straight = std::vector<std::byte>{};
        if (detail::layout_of(source.info.format).alpha &&
            source.info.alpha == media::alpha_mode::premultiplied) {
            auto info = source.info;
            info.alpha = media::alpha_mode::straight;
            straight.resize(info.size_bytes());
            if (auto converted = media::convert(source, {.info = info, .data = straight}); !converted) {
                return std::unexpected(converted.error());
            }

            source = {.info = info, .data = straight, .stride = std::nullopt, .icc = source.icc};
        }

        const auto stride = source.stride.value_or(source.info.row_bytes());
        auto rows = std::vector<png_bytep>(source.info.height);
        for (auto y = std::uint32_t{}; y < source.info.height; y++) {
            rows[y] = const_cast<png_bytep>(
                reinterpret_cast<png_const_bytep>(source.data.subspan(y * stride).data()));
        }

        auto output = std::vector<std::byte>{};
        auto writer = png_writer{output};
        if (writer.png == nullptr || writer.info == nullptr) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::not_enough_memory),
                "libpng couldn't allocate its writer",
            });
        }
        if (!write(writer.png, writer.info, source, compression, rows)) {
            return std::unexpected(error_of(writer.failed, media::error_code::invalid_argument));
        }

        return output;
    }
} // namespace rei::media
