#include <algorithm>
#include <array>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <jpeglib.h>

#include <jerror.h>

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/jpeg.hpp"

namespace rei::media {
    struct jpeg::decoder::state {
        std::span<const std::byte> data;
        media::image_info info;
        media::orientation orientation;
        std::optional<std::uint32_t> max_scans;
        std::vector<std::byte> icc;
        std::vector<std::byte> exif;
    };

    namespace {
        constexpr auto extensions = std::to_array<std::string_view>({".jpg", ".jpeg"});
        constexpr auto exif_header = std::to_array<std::uint8_t>({'E', 'x', 'i', 'f', 0, 0});
        constexpr auto corrupt =
            std::to_array<int>({JWRN_HIT_MARKER, JWRN_HUFF_BAD_CODE, JWRN_ARITH_BAD_CODE, JWRN_MUST_RESYNC});

        struct failure {
            jpeg_error_mgr manager;
            std::jmp_buf jump;
            bool truncated;
            std::optional<std::uint32_t> scan_limit;
            std::array<char, JMSG_LENGTH_MAX> message;
        };

        struct scan_watch {
            jpeg_progress_mgr manager;
            std::uint32_t limit;
        };

        [[noreturn]] auto on_error(j_common_ptr common) -> void {
            auto& failed = *reinterpret_cast<failure*>(common->err);
            (*common->err->format_message)(common, failed.message.data());
            std::longjmp(failed.jump, 1);
        }

        auto on_message(j_common_ptr common, int level) -> void {
            const auto code = common->err->msg_code;
            if (level < 0 && code == JWRN_JPEG_EOF) {
                reinterpret_cast<failure*>(common->err)->truncated = true;
                on_error(common);
            }
            if (level < 0 && std::ranges::contains(corrupt, code)) {
                on_error(common);
            }
        }

        auto on_progress(j_common_ptr common) -> void {
            const auto limit = reinterpret_cast<scan_watch*>(common->progress)->limit;
            if (std::cmp_greater(reinterpret_cast<j_decompress_ptr>(common)->input_scan_number, limit)) {
                auto& failed = *reinterpret_cast<failure*>(common->err);
                failed.scan_limit = limit;
                std::longjmp(failed.jump, 1);
            }
        }

        auto on_start(j_compress_ptr info) -> void {
            auto& output = *static_cast<std::vector<std::byte>*>(info->client_data);
            output.resize(16384);
            info->dest->next_output_byte = reinterpret_cast<JOCTET*>(output.data());
            info->dest->free_in_buffer = output.size();
        }

        auto on_full(j_compress_ptr info) -> boolean {
            auto& output = *static_cast<std::vector<std::byte>*>(info->client_data);
            const auto used = output.size();
            output.resize(used * 2);
            info->dest->next_output_byte = reinterpret_cast<JOCTET*>(std::span{output}.subspan(used).data());
            info->dest->free_in_buffer = used;
            return TRUE;
        }

        auto on_finish(j_compress_ptr info) -> void {
            auto& output = *static_cast<std::vector<std::byte>*>(info->client_data);
            output.resize(output.size() - info->dest->free_in_buffer);
        }

        struct jpeg_reader {
            failure failed{};
            scan_watch scans{};
            jpeg_decompress_struct info{};

            jpeg_reader() noexcept {
                info.err = jpeg_std_error(&failed.manager);
                failed.manager.error_exit = on_error;
                failed.manager.emit_message = on_message;
            }

            jpeg_reader(const jpeg_reader& other) = delete;
            auto operator=(const jpeg_reader& other) -> jpeg_reader& = delete;
            ~jpeg_reader() { jpeg_destroy_decompress(&info); }
        };

        struct jpeg_writer {
            failure failed{};
            jpeg_compress_struct info{};
            jpeg_destination_mgr destination{};

            explicit jpeg_writer(std::vector<std::byte>& output) noexcept {
                info.err = jpeg_std_error(&failed.manager);
                info.client_data = &output;
                failed.manager.error_exit = on_error;
                failed.manager.emit_message = on_message;
                destination.init_destination = on_start;
                destination.empty_output_buffer = on_full;
                destination.term_destination = on_finish;
            }

            jpeg_writer(const jpeg_writer& other) = delete;
            auto operator=(const jpeg_writer& other) -> jpeg_writer& = delete;
            ~jpeg_writer() { jpeg_destroy_compress(&info); }
        };

        auto error_of(const failure& failed, media::error_code otherwise) -> rei::error {
            if (failed.truncated) {
                return rei::error{media::error_code::truncated, "the jpeg ends early"};
            }
            if (failed.scan_limit) {
                return rei::error{
                    media::error_code::limit_exceeded,
                    std::format("the jpeg has more scans than the limit of {}", *failed.scan_limit),
                };
            }

            return rei::error{otherwise, std::format("libjpeg: {}", failed.message.data())};
        }

        auto color_space_of(media::pixel_format format) noexcept -> J_COLOR_SPACE {
            const auto layout = detail::layout_of(format);
            if (!layout.color) {
                return JCS_GRAYSCALE;
            }
            if (!layout.alpha) {
                return JCS_EXT_RGB;
            }

            return layout.bgr ? JCS_EXT_BGRA : JCS_EXT_RGBA;
        }

        auto orientation_of(std::span<const std::byte> exif) noexcept -> media::orientation {
            const auto little = !exif.empty() && exif[0] == std::byte{'I'};
            const auto read = [&](std::uint64_t offset, std::uint64_t bytes) -> std::optional<std::uint32_t> {
                if (offset > exif.size() || bytes > exif.size() - offset) {
                    return std::nullopt;
                }

                auto value = std::uint32_t{};
                for (auto i = std::uint64_t{}; i < bytes; i++) {
                    value = (value << 8) |
                            std::to_integer<std::uint32_t>(exif[offset + (little ? bytes - 1 - i : i)]);
                }

                return value;
            };

            const auto order = read(0, 2);
            const auto directory = read(4, 4);
            if ((order != 0x4949U && order != 0x4d4dU) || read(2, 2) != 42U || !directory) {
                return media::orientation::upright;
            }

            const auto count = read(*directory, 2).value_or(0);
            for (auto entry = std::uint32_t{}; entry < count; entry++) {
                const auto field = *directory + 2 + (std::uint64_t{entry} * 12);
                const auto tag = read(field, 2);
                if (!tag) {
                    break;
                }
                if (*tag != 0x0112) {
                    continue;
                }

                const auto value = read(field + 8, 2);
                if (read(field + 2, 2) != 3U || read(field + 4, 4) != 1U || !value || *value < 1 ||
                    *value > 8) {
                    break;
                }

                return static_cast<media::orientation>(*value);
            }

            return media::orientation::upright;
        }

        auto read_header(jpeg_reader& reader, std::span<const std::byte> data) -> bool {
            if (setjmp(reader.failed.jump) != 0) {
                return false;
            }

            jpeg_create_decompress(&reader.info);
            jpeg_mem_src(&reader.info, reinterpret_cast<const unsigned char*>(data.data()),
                         static_cast<unsigned long>(data.size()));
            jpeg_save_markers(&reader.info, JPEG_APP0 + 1, 0xffff);
            jpeg_save_markers(&reader.info, JPEG_APP0 + 2, 0xffff);
            jpeg_read_header(&reader.info, TRUE);
            return true;
        }

        auto read_profile(jpeg_reader& reader, JOCTET*& profile, unsigned int& size) -> bool {
            if (setjmp(reader.failed.jump) != 0) {
                return false;
            }

            jpeg_read_icc_profile(&reader.info, &profile, &size);
            return true;
        }

        auto read_rows(jpeg_reader& reader, J_COLOR_SPACE space, std::optional<std::uint32_t> max_scans,
                       std::span<JSAMPROW> rows) -> bool {
            if (setjmp(reader.failed.jump) != 0) {
                return false;
            }

            if (max_scans) {
                reader.scans.manager.progress_monitor = on_progress;
                reader.scans.limit = *max_scans;
                reader.info.progress = &reader.scans.manager;
            }

            reader.info.out_color_space = space;
            jpeg_start_decompress(&reader.info);
            while (reader.info.output_scanline < reader.info.output_height) {
                jpeg_read_scanlines(&reader.info, rows.subspan(reader.info.output_scanline).data(),
                                    reader.info.output_height - reader.info.output_scanline);
            }

            jpeg_finish_decompress(&reader.info);
            return true;
        }

        auto write(jpeg_writer& writer, const media::jpeg& settings, const media::const_pixels& source,
                   std::span<JSAMPROW> rows) -> bool {
            if (setjmp(writer.failed.jump) != 0) {
                return false;
            }

            jpeg_create_compress(&writer.info);
            writer.info.dest = &writer.destination;
            writer.info.image_width = source.info.width;
            writer.info.image_height = source.info.height;
            writer.info.input_components = detail::layout_of(source.info.format).channels;
            writer.info.in_color_space = color_space_of(source.info.format);
            jpeg_set_defaults(&writer.info);
            jpeg_set_quality(&writer.info, settings.quality, TRUE);
            if (writer.info.num_components == 3) {
                writer.info.comp_info[0].h_samp_factor = settings.chroma == media::chroma::yuv444 ? 1 : 2;
                writer.info.comp_info[0].v_samp_factor = settings.chroma == media::chroma::yuv420 ? 2 : 1;
            }
            if (settings.progressive) {
                jpeg_simple_progression(&writer.info);
            }

            jpeg_start_compress(&writer.info, TRUE);
            if (!source.icc.empty()) {
                jpeg_write_icc_profile(&writer.info, reinterpret_cast<const JOCTET*>(source.icc.data()),
                                       static_cast<unsigned int>(source.icc.size()));
            }

            jpeg_write_scanlines(&writer.info, rows.data(), source.info.height);
            jpeg_finish_compress(&writer.info);
            return true;
        }
    } // namespace

    jpeg::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}

    jpeg::decoder::decoder(decoder&& other) noexcept = default;

    auto jpeg::decoder::operator=(decoder&& other) noexcept -> decoder& = default;

    jpeg::decoder::~decoder() = default;

    auto jpeg::decoder::info() const noexcept -> const media::image_info& {
        return m_state->info;
    }

    auto jpeg::decoder::metadata() const noexcept -> media::image_metadata {
        return {
            .depth = 8,
            .orientation = m_state->orientation,
            .icc = m_state->icc,
            .exif = m_state->exif,
        };
    }

    auto jpeg::decoder::accepts(media::pixel_format format,
                                [[maybe_unused]] media::alpha_mode alpha) const noexcept -> bool {
        const auto wanted = detail::layout_of(format);
        return wanted.sample_bytes == 1 &&
               (wanted.color ||
                (format == media::pixel_format::gray8 && m_state->info.format == media::pixel_format::gray8));
    }

    auto jpeg::decoder::read(media::pixels destination) -> std::expected<void, rei::error> {
        const auto& stored = m_state->info;
        if (auto fits = detail::check(destination, "destination"); !fits) {
            return fits;
        }
        if (destination.info.width != stored.width || destination.info.height != stored.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the destination is {}x{}, the jpeg {}x{}", destination.info.width,
                            destination.info.height, stored.width, stored.height),
            });
        }
        if (!accepts(destination.info.format, destination.info.alpha)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "libjpeg can't write the destination's pixel format and alpha mode, a "
                "media::basic_image_decoder can",
            });
        }

        const auto row_bytes = destination.info.row_bytes();
        const auto stride = destination.stride.value_or(row_bytes);
        auto rows = std::vector<JSAMPROW>(stored.height);
        for (auto y = std::uint32_t{}; y < stored.height; y++) {
            rows[y] = reinterpret_cast<JSAMPROW>(destination.data.subspan(y * stride, row_bytes).data());
        }

        auto reader = jpeg_reader{};
        if (!read_header(reader, m_state->data) ||
            !read_rows(reader, color_space_of(destination.info.format), m_state->max_scans, rows)) {
            return std::unexpected(error_of(reader.failed, media::error_code::invalid_data));
        }

        return {};
    }

    auto jpeg::name() noexcept -> std::string_view {
        return "jpeg";
    }

    auto jpeg::extensions() noexcept -> std::span<const std::string_view> {
        return media::extensions;
    }

    auto jpeg::matches(std::span<const std::byte> data) noexcept -> bool {
        return data.size() >= 3 && data[0] == std::byte{0xff} && data[1] == std::byte{0xd8} &&
               data[2] == std::byte{0xff};
    }

    auto jpeg::open(std::span<const std::byte> data, const media::decode_options& options)
        -> std::expected<jpeg::decoder, rei::error> {
        if (!jpeg::matches(data)) {
            return std::unexpected(rei::error{media::error_code::unknown_format, "not a jpeg"});
        }

        auto reader = jpeg_reader{};
        if (!read_header(reader, data)) {
            return std::unexpected(error_of(reader.failed, media::error_code::invalid_data));
        }

        const auto& header = reader.info;
        if (header.data_precision != 8) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the jpeg has {}-bit samples, rei reads 8-bit ones", header.data_precision),
            });
        }
        if (header.jpeg_color_space != JCS_GRAYSCALE && header.jpeg_color_space != JCS_YCbCr &&
            header.jpeg_color_space != JCS_RGB) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the jpeg has {} components in a colour space rei doesn't read (CMYK, YCCK or "
                            "unknown)",
                            header.num_components),
            });
        }

        const auto count = std::uint64_t{header.image_width} * header.image_height;
        if (options.max_pixels && count > *options.max_pixels) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("the jpeg is {}x{}, {} pixels against a limit of {}", header.image_width,
                            header.image_height, count, *options.max_pixels),
            });
        }

        JOCTET* profile = nullptr;
        auto profile_size = 0U;
        if (!read_profile(reader, profile, profile_size)) {
            return std::unexpected(error_of(reader.failed, media::error_code::invalid_data));
        }

        const auto owned = std::unique_ptr<JOCTET, decltype(&std::free)>{profile, &std::free};
        auto state = std::make_unique<jpeg::decoder::state>();
        state->data = data;
        state->max_scans = options.max_scans;
        state->info = {
            .width = header.image_width,
            .height = header.image_height,
            .format = header.num_components == 1 ? media::pixel_format::gray8 : media::pixel_format::rgb8,
        };
        if (owned != nullptr) {
            state->icc = std::as_bytes(std::span{owned.get(), profile_size}) | std::ranges::to<std::vector>();
            state->info.color = {
                .primaries = media::primaries::unspecified,
                .transfer = media::transfer::unspecified,
            };
        }

        for (jpeg_saved_marker_ptr marker = header.marker_list; marker != nullptr; marker = marker->next) {
            const auto bytes = std::as_bytes(std::span{marker->data, marker->data_length});
            if (marker->marker == JPEG_APP0 + 1 && bytes.size() >= exif_header.size() &&
                std::ranges::equal(bytes.first(exif_header.size()), std::as_bytes(std::span{exif_header}))) {
                state->exif = bytes.subspan(exif_header.size()) | std::ranges::to<std::vector>();
                break;
            }
        }

        state->orientation = orientation_of(state->exif);
        return jpeg::decoder{std::move(state)};
    }

    auto jpeg::encode(media::const_pixels source) const -> std::expected<std::vector<std::byte>, rei::error> {
        if (auto fits = detail::check(source, "source"); !fits) {
            return std::unexpected(fits.error());
        }
        if (source.info.width == 0 || source.info.height == 0 || source.info.width > JPEG_MAX_DIMENSION ||
            source.info.height > JPEG_MAX_DIMENSION) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a jpeg can't be {}x{} pixels", source.info.width, source.info.height),
            });
        }
        if (quality < 1 || quality > 100) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("jpeg quality goes from 1 to 100, not {}", quality),
            });
        }
        if (chroma != media::chroma::yuv444 && chroma != media::chroma::yuv422 &&
            chroma != media::chroma::yuv420) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} isn't a chroma subsampling rei knows", std::to_underlying(chroma)),
            });
        }

        const auto layout = detail::layout_of(source.info.format);
        auto narrowed = std::vector<std::byte>{};
        if (layout.sample_bytes == 2 || (layout.alpha && !layout.color)) {
            auto info = source.info;
            info.format = layout.color ? media::pixel_format::rgb8 : media::pixel_format::gray8;
            narrowed.resize(info.size_bytes());
            if (auto converted = media::convert(source, {.info = info, .data = narrowed}); !converted) {
                return std::unexpected(converted.error());
            }

            source = {.info = info, .data = narrowed, .stride = std::nullopt, .icc = source.icc};
        }

        const auto stride = source.stride.value_or(source.info.row_bytes());
        auto rows = std::vector<JSAMPROW>(source.info.height);
        for (auto y = std::uint32_t{}; y < source.info.height; y++) {
            rows[y] = const_cast<JSAMPROW>(
                reinterpret_cast<const JSAMPLE*>(source.data.subspan(y * stride).data()));
        }

        auto output = std::vector<std::byte>{};
        auto writer = jpeg_writer{output};
        if (!write(writer, *this, source, rows)) {
            return std::unexpected(error_of(writer.failed, media::error_code::invalid_argument));
        }

        return output;
    }
} // namespace rei::media
