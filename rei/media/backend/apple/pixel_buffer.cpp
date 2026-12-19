#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreVideo/CVPixelBuffer.h>

#include "rei/core/error.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::apple {
    namespace {
        struct layout {
            OSType type;
            media::frame_format format;
            media::range range;
        };

        constexpr auto layouts = std::to_array<layout>({
            {
                .type = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                .format = media::frame_format::nv12,
                .range = media::range::limited,
            },
            {
                .type = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                .format = media::frame_format::nv12,
                .range = media::range::full,
            },
            {
                .type = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                .format = media::frame_format::p010,
                .range = media::range::limited,
            },
            {
                .type = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                .format = media::frame_format::p010,
                .range = media::range::full,
            },
        });

        auto layout_of(CVPixelBufferRef buffer) noexcept -> std::optional<layout> {
            const auto found =
                std::ranges::find(layouts, CVPixelBufferGetPixelFormatType(buffer), &layout::type);
            return found == layouts.end() ? std::nullopt : std::optional{*found};
        }

        struct plane {
            std::span<std::byte> bytes;
            std::size_t stride;
            std::size_t row;
            std::size_t rows;
        };

        auto plane_of(CVPixelBufferRef buffer, std::size_t index, std::size_t sample) noexcept -> plane {
            const auto stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, index);
            const auto rows = CVPixelBufferGetHeightOfPlane(buffer, index);
            const auto row = CVPixelBufferGetWidthOfPlane(buffer, index) * sample * (index == 0 ? 1 : 2);
            return {
                .bytes =
                    std::span{
                        static_cast<std::byte*>(CVPixelBufferGetBaseAddressOfPlane(buffer, index)),
                        rows == 0 ? 0 : (stride * (rows - 1)) + row,
                    },
                .stride = stride,
                .row = row,
                .rows = rows,
            };
        }

        auto refused(CVReturn code, std::string_view call) -> std::unexpected<rei::error> {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("{} failed with CoreVideo's {}", call, code),
            });
        }
    } // namespace

    pixel_buffer::pixel_buffer(CVPixelBufferRef buffer) noexcept : m_buffer(buffer) {}

    auto pixel_buffer::adopt(CVPixelBufferRef retained) noexcept -> pixel_buffer {
        return pixel_buffer{retained};
    }

    auto pixel_buffer::share(CVPixelBufferRef borrowed) noexcept -> pixel_buffer {
        return pixel_buffer{CVPixelBufferRetain(borrowed)};
    }

    auto pixel_buffer::make(media::frame_format format, media::range range, std::uint32_t width,
                            std::uint32_t height) -> std::expected<pixel_buffer, rei::error> {
        const auto wanted = std::ranges::find_if(layouts, [&](const layout& known) -> bool {
            return known.format == format && known.range == range;
        });
        if (wanted == layouts.end()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "CoreVideo has pixel buffers of 8 and 10-bit two-plane 4:2:0 frames, and none of 12 bits",
            });
        }

        const CFDictionaryRef surface =
            CFDictionaryCreate(kCFAllocatorDefault, nullptr, nullptr, 0, &kCFTypeDictionaryKeyCallBacks,
                               &kCFTypeDictionaryValueCallBacks);
        auto keys = std::array<const void*, 1>{kCVPixelBufferIOSurfacePropertiesKey};
        auto values = std::array<const void*, 1>{surface};
        const CFDictionaryRef attributes =
            CFDictionaryCreate(kCFAllocatorDefault, keys.data(), values.data(), 1,
                               &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CVPixelBufferRef made = nullptr;
        const auto code =
            CVPixelBufferCreate(kCFAllocatorDefault, width, height, wanted->type, attributes, &made);
        CFRelease(attributes);
        CFRelease(surface);
        if (code != kCVReturnSuccess) {
            return refused(code, std::format("making a {}x{} pixel buffer", width, height));
        }

        return pixel_buffer{made};
    }

    pixel_buffer::pixel_buffer(pixel_buffer&& other) noexcept
        : m_buffer(std::exchange(other.m_buffer, nullptr)) {}

    auto pixel_buffer::operator=(pixel_buffer&& other) noexcept -> pixel_buffer& {
        if (this != &other) {
            CVPixelBufferRelease(m_buffer);
            m_buffer = std::exchange(other.m_buffer, nullptr);
        }

        return *this;
    }

    pixel_buffer::~pixel_buffer() {
        CVPixelBufferRelease(m_buffer);
    }

    auto pixel_buffer::handle() const noexcept -> CVPixelBufferRef {
        return m_buffer;
    }

    auto pixel_buffer::width() const noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(CVPixelBufferGetWidth(m_buffer));
    }

    auto pixel_buffer::height() const noexcept -> std::uint32_t {
        return static_cast<std::uint32_t>(CVPixelBufferGetHeight(m_buffer));
    }

    auto pixel_buffer::format() const noexcept -> std::optional<media::frame_format> {
        const auto known = layout_of(m_buffer);
        return known ? std::optional{known->format} : std::nullopt;
    }

    auto pixel_buffer::range() const noexcept -> media::range {
        const auto known = layout_of(m_buffer);
        return known ? known->range : media::range::limited;
    }

    auto pixel_buffer::read(const reader& packed) const -> std::expected<void, rei::error> {
        const auto known = layout_of(m_buffer);
        if (!known) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the pixel buffer is of CoreVideo's type {:#x}, and its planes are read as 8 or "
                            "10-bit two-plane 4:2:0",
                            CVPixelBufferGetPixelFormatType(m_buffer)),
            });
        }
        if (const auto code = CVPixelBufferLockBaseAddress(m_buffer, kCVPixelBufferLock_ReadOnly);
            code != kCVReturnSuccess) {
            return refused(code, "locking a pixel buffer to read it");
        }

        const auto sample = known->format == media::frame_format::nv12 ? 1uz : 2uz;
        auto copies = std::array<std::vector<std::byte>, 2>{};
        auto planes = std::array<std::span<const std::byte>, 2>{};
        for (auto index = 0uz; index < planes.size(); index++) {
            const auto source = plane_of(m_buffer, index, sample);
            if (source.stride == source.row) {
                planes[index] = source.bytes;
                continue;
            }

            copies[index].resize(source.row * source.rows);
            for (auto row = 0uz; row < source.rows; row++) {
                std::ranges::copy(source.bytes.subspan(row * source.stride, source.row),
                                  copies[index].begin() + static_cast<std::ptrdiff_t>(row * source.row));
            }
            planes[index] = copies[index];
        }

        packed(planes[0], planes[1]);
        CVPixelBufferUnlockBaseAddress(m_buffer, kCVPixelBufferLock_ReadOnly);
        return {};
    }

    auto pixel_buffer::write(std::span<const std::byte> luma, std::span<const std::byte> chroma)
        -> std::expected<void, rei::error> {
        const auto known = layout_of(m_buffer);
        if (!known) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the pixel buffer is of CoreVideo's type {:#x}, and its planes are written as 8 "
                            "or 10-bit two-plane 4:2:0",
                            CVPixelBufferGetPixelFormatType(m_buffer)),
            });
        }
        if (const auto code = CVPixelBufferLockBaseAddress(m_buffer, 0); code != kCVReturnSuccess) {
            return refused(code, "locking a pixel buffer to write it");
        }

        const auto sample = known->format == media::frame_format::nv12 ? 1uz : 2uz;
        const auto sources = std::array{luma, chroma};
        auto written = std::expected<void, rei::error>{};
        for (auto index = 0uz; index < sources.size(); index++) {
            const auto target = plane_of(m_buffer, index, sample);
            if (sources[index].size() != target.row * target.rows) {
                written = std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("plane {} of the {}x{} pixel buffer holds {} bytes, and {} were given", index,
                                width(), height(), target.row * target.rows, sources[index].size()),
                });
                break;
            }

            for (auto row = 0uz; row < target.rows; row++) {
                std::ranges::copy(sources[index].subspan(row * target.row, target.row),
                                  target.bytes.begin() + static_cast<std::ptrdiff_t>(row * target.stride));
            }
        }

        CVPixelBufferUnlockBaseAddress(m_buffer, 0);
        return written;
    }
} // namespace rei::media::apple
