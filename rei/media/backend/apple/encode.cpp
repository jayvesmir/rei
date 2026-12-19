#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>

#include "rei/core/error.hpp"
#include "rei/media/backend/apple/encode.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/bytes.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/detail.hpp"

namespace rei::media::apple {
    namespace {
        constexpr auto decode_lead = media::ticks{2};

        struct released {
            auto operator()(CFTypeRef handle) const noexcept -> void { CFRelease(handle); }
        };

        template <typename HandleType>
        using owned = std::unique_ptr<std::remove_pointer_t<HandleType>, released>;

        struct invalidated {
            auto operator()(VTCompressionSessionRef session) const noexcept -> void {
                VTCompressionSessionCompleteFrames(session, kCMTimeInvalid);
                VTCompressionSessionInvalidate(session);
                CFRelease(session);
            }
        };

        struct named_codec {
            std::string_view name;
            CMVideoCodecType type;
        };

        constexpr auto codecs = std::to_array<named_codec>({
            {.name = "h264", .type = kCMVideoCodecType_H264},
            {.name = "h265", .type = kCMVideoCodecType_HEVC},
            {.name = "av1", .type = kCMVideoCodecType_AV1},
        });

        constexpr auto note_id = std::to_array<std::uint8_t>({
            0x47,
            0x56,
            0x4a,
            0xdc,
            0x5c,
            0x4c,
            0x43,
            0x3f,
            0x94,
            0xef,
            0xc5,
            0x11,
            0x3c,
            0xd1,
            0x43,
            0xa8,
        });

        auto hardware() -> owned<CFDictionaryRef> {
            auto keys = std::array<const void*, 1>{
                kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
            };
            auto values = std::array<const void*, 1>{kCFBooleanTrue};
            return owned<CFDictionaryRef>{CFDictionaryCreate(kCFAllocatorDefault, keys.data(), values.data(),
                                                             keys.size(), &kCFTypeDictionaryKeyCallBacks,
                                                             &kCFTypeDictionaryValueCallBacks)};
        }

        auto location_of(media::chroma_siting siting) noexcept -> CFStringRef {
            switch (siting) {
            case media::chroma_siting::left:
                return kCVImageBufferChromaLocation_Left;
            case media::chroma_siting::center:
                return kCVImageBufferChromaLocation_Center;
            case media::chroma_siting::top_left:
                return kCVImageBufferChromaLocation_TopLeft;
            case media::chroma_siting::top:
                return kCVImageBufferChromaLocation_Top;
            case media::chroma_siting::bottom_left:
                return kCVImageBufferChromaLocation_BottomLeft;
            case media::chroma_siting::bottom:
                return kCVImageBufferChromaLocation_Bottom;
            case media::chroma_siting::unspecified:
                return nullptr;
            }

            return nullptr;
        }

        auto encoder_note(std::span<const std::byte> unit, CMVideoCodecType type) noexcept -> bool {
            const auto header = type == kCMVideoCodecType_HEVC ? 2uz : 1uz;
            if (unit.size() < header + 2 + note_id.size()) {
                return false;
            }

            const auto first = std::to_integer<std::uint32_t>(unit.front());
            const auto sei =
                type == kCMVideoCodecType_HEVC ? ((first >> 1U) & 0x3fU) == 39 : (first & 0x1fU) == 6;
            if (!sei) {
                return false;
            }

            return unit[header] == std::byte{5} && unit[header + 1] != std::byte{0xff} &&
                   std::ranges::equal(unit.subspan(header + 2, note_id.size()),
                                      std::as_bytes(std::span{note_id}));
        }

        auto sets_of(CMFormatDescriptionRef described, CMVideoCodecType type)
            -> std::expected<std::vector<std::byte>, rei::error> {
            const auto read = type == kCMVideoCodecType_H264
                                  ? CMVideoFormatDescriptionGetH264ParameterSetAtIndex
                                  : CMVideoFormatDescriptionGetHEVCParameterSetAtIndex;
            auto count = 0uz;
            if (const auto status = read(described, 0, nullptr, nullptr, &count, nullptr); status != noErr) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("CoreMedia counts no parameter sets of a coded picture: it failed with {}",
                                status),
                });
            }

            auto sets = std::vector<std::byte>{};
            for (auto i = 0uz; i < count; i++) {
                const std::uint8_t* bytes = nullptr;
                auto size = 0uz;
                if (const auto status = read(described, i, &bytes, &size, nullptr, nullptr);
                    status != noErr) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format(
                            "CoreMedia reads no parameter set {} of a coded picture: it failed with {}", i,
                            status),
                    });
                }

                sets.append_range(std::array{std::byte{}, std::byte{}, std::byte{}, std::byte{1}});
                sets.append_range(std::as_bytes(std::span{bytes, size}));
            }

            return sets;
        }
    } // namespace

    struct encode_session::state {
        std::mutex mutex;
        std::condition_variable returned;
        CMVideoCodecType type{};
        media::time_base tick{};
        bool reordering{};
        std::uint32_t in_flight{};
        std::uint32_t width{};
        std::uint32_t height{};
        media::frame_format format{};
        std::uint32_t held{};
        media::ticks next{};
        std::uint32_t pending{};
        std::vector<std::byte> parameter_sets;
        std::vector<media::packet> packets;
        std::optional<rei::error> failure;
        owned<CFDictionaryRef> keyed;
        std::unique_ptr<std::remove_pointer_t<VTCompressionSessionRef>, invalidated> session;

        static auto open(const apple::encode_settings& settings, bool quantized)
            -> std::expected<std::unique_ptr<encode_session::state>, rei::error>;

        static auto arrived(void* refcon, [[maybe_unused]] void* frame, OSStatus status,
                            VTEncodeInfoFlags flags, CMSampleBufferRef sample) -> void {
            auto& self = *static_cast<encode_session::state*>(refcon);
            const auto lock = std::scoped_lock{self.mutex};
            self.pending--;
            if (auto made = self.packet_of(status, flags, sample); made) {
                self.packets.push_back(*std::move(made));
            } else if (!self.failure) {
                self.failure = std::move(made).error();
            }
            self.returned.notify_all();
        }

        auto packet_of(OSStatus status, VTEncodeInfoFlags flags, CMSampleBufferRef sample)
            -> std::expected<media::packet, rei::error> {
            if (status != noErr) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox coded no picture: its encoder failed with {}", status),
                });
            }
            if ((flags & kVTEncodeInfo_FrameDropped) != 0 || sample == nullptr) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "VideoToolbox dropped a picture it was given to code",
                });
            }

            const CMFormatDescriptionRef described = CMSampleBufferGetFormatDescription(sample);
            if (described == nullptr) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "VideoToolbox coded a picture and described no format for it",
                });
            }

            auto sets = sets_of(described, type);
            if (!sets) {
                return std::unexpected(std::move(sets).error());
            }
            if (parameter_sets.empty()) {
                parameter_sets = *std::move(sets);
            } else if (*sets != parameter_sets) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "VideoToolbox coded a picture with other parameter sets than the stream's record holds, "
                    "which it gave for the same settings before the first picture",
                });
            }

            const auto ticks_of = [&](CMTime time) -> media::ticks {
                const auto scaled = CMTimeConvertScale(time, static_cast<std::int32_t>(tick.denominator),
                                                       kCMTimeRoundingMethod_RoundHalfAwayFromZero);
                return scaled.value / tick.numerator;
            };
            const auto time = ticks_of(CMSampleBufferGetPresentationTimeStamp(sample));
            auto decode_time = time;
            if (reordering) {
                const auto decoded = CMSampleBufferGetDecodeTimeStamp(sample);
                if (!CMTIME_IS_NUMERIC(decoded)) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("VideoToolbox gave the reordered picture at time {} no decode time",
                                    time),
                    });
                }

                decode_time = ticks_of(decoded) - decode_lead;
                if (decode_time > time) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("VideoToolbox decodes the picture at time {} at {}, more than the {} "
                                    "pictures before its time that rei moves decode times back",
                                    time, decode_time + decode_lead, decode_lead),
                    });
                }
            }

            const CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample);
            if (block == nullptr) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("VideoToolbox coded the picture at time {} and gave no bytes for it", time),
                });
            }

            auto coded = std::vector<std::byte>(CMBlockBufferGetDataLength(block));
            if (const auto copied = CMBlockBufferCopyDataBytes(block, 0, coded.size(), coded.data());
                copied != kCMBlockBufferNoErr) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("CoreMedia copies no coded picture of {} bytes: "
                                "CMBlockBufferCopyDataBytes failed with {}",
                                coded.size(), copied),
                });
            }
            const auto units = media::detail::nal_units(coded, 4);
            if (!units) {
                return std::unexpected(units.error());
            }
            auto data = std::vector<std::byte>{};
            for (const auto& unit : *units) {
                if (!encoder_note(unit.bytes, type)) {
                    media::detail::append_big_endian(data, unit.bytes.size(), 4);
                    data.append_range(unit.bytes);
                }
            }

            auto key = true;
            const CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(sample, 0);
            if (attachments != nullptr && CFArrayGetCount(attachments) > 0) {
                const auto* const first =
                    static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(attachments, 0));
                const auto* const not_sync =
                    static_cast<CFBooleanRef>(CFDictionaryGetValue(first, kCMSampleAttachmentKey_NotSync));
                key = not_sync == nullptr || CFBooleanGetValue(not_sync) == 0;
            }

            return media::packet{
                .data = std::move(data),
                .time = time,
                .decode_time = decode_time,
                .duration = 1,
                .key = key,
            };
        }

        [[nodiscard]] auto pooled() const -> std::expected<apple::pixel_buffer, rei::error> {
            const CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(session.get());
            if (pool == nullptr) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "VideoToolbox's session has no pool of pixel buffers",
                });
            }

            CVPixelBufferRef made = nullptr;
            if (const auto status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &made);
                status != kCVReturnSuccess) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the session's pool gives no pixel buffer: "
                                "CVPixelBufferPoolCreatePixelBuffer failed with {}",
                                status),
                });
            }

            return apple::pixel_buffer::adopt(made);
        }

        auto submit(const apple::pixel_buffer& picture, bool key)
            -> std::expected<std::vector<media::packet>, rei::error> {
            auto lock = std::unique_lock{mutex};
            returned.wait(lock, [&] -> bool { return failure || pending < in_flight + held; });
            if (failure) {
                return std::unexpected(*failure);
            }
            pending++;
            lock.unlock();

            const auto time = next++;
            const auto status = VTCompressionSessionEncodeFrame(
                session.get(), picture.handle(),
                CMTimeMake(time * tick.numerator, static_cast<std::int32_t>(tick.denominator)),
                CMTimeMake(tick.numerator, static_cast<std::int32_t>(tick.denominator)),
                key ? keyed.get() : nullptr, nullptr, nullptr);

            lock.lock();
            if (status != noErr) {
                pending--;
                failure = rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox takes no picture at time {}: "
                                "VTCompressionSessionEncodeFrame failed with {}",
                                time, status),
                };
            }
            if (failure) {
                return std::unexpected(*failure);
            }

            return std::exchange(packets, {});
        }

        auto drain() -> std::expected<std::vector<media::packet>, rei::error> {
            const auto status = VTCompressionSessionCompleteFrames(session.get(), kCMTimeInvalid);
            const auto lock = std::scoped_lock{mutex};
            if (status != noErr && !failure) {
                failure = rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox finishes no pictures it holds: "
                                "VTCompressionSessionCompleteFrames failed with {}",
                                status),
                };
            }
            if (failure) {
                return std::unexpected(*failure);
            }

            return std::exchange(packets, {});
        }
    };

    auto encode_session::state::open(const apple::encode_settings& settings, bool quantized)
        -> std::expected<std::unique_ptr<encode_session::state>, rei::error> {
        const auto known = std::ranges::find(codecs, settings.codec, &named_codec::name);
        if (known == codecs.end() || known->type == kCMVideoCodecType_AV1) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei drives VideoToolbox's h264 and h265 encoders, and {} was asked",
                            settings.codec),
            });
        }
        if (settings.format == media::frame_format::p012) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "VideoToolbox's encoders take 8-bit nv12 and 10-bit p010 frames, and 12-bit p012 frames were "
                "asked",
            });
        }
        const auto tick = settings.tick;
        if (tick.numerator == 0 || tick.denominator == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame lasts {}/{} s, which is no time", tick.numerator, tick.denominator),
            });
        }
        if (tick.denominator > std::numeric_limits<std::int32_t>::max()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a frame lasts {}/{} s, and VideoToolbox times frames in a 32-bit timescale, "
                            "which {} doesn't fit",
                            tick.numerator, tick.denominator, tick.denominator),
            });
        }
        if (settings.in_flight == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "a session's in_flight is at least 1 picture, and 0 was asked",
            });
        }

        const CFStringRef primaries =
            CVColorPrimariesGetStringForIntegerCodePoint(std::to_underlying(settings.color.primaries));
        const CFStringRef transfer =
            CVTransferFunctionGetStringForIntegerCodePoint(std::to_underlying(settings.color.transfer));
        const CFStringRef matrix =
            CVYCbCrMatrixGetStringForIntegerCodePoint(std::to_underlying(settings.matrix));
        if (primaries == nullptr || transfer == nullptr || matrix == nullptr) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "VideoToolbox names no primaries {}, transfer {} or matrix {} in H.273's numbers, "
                    "one of which was asked",
                    std::to_underlying(settings.color.primaries), std::to_underlying(settings.color.transfer),
                    std::to_underlying(settings.matrix)),
            });
        }
        const CFStringRef location = location_of(settings.siting);
        if (location == nullptr) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "VideoToolbox writes where the chroma sits, and unspecified was asked",
            });
        }

        auto mastering = owned<CFDataRef>{};
        if (settings.mastering) {
            const auto payload = media::detail::mastering_payload(*settings.mastering);
            if (!payload) {
                return std::unexpected(payload.error());
            }
            mastering.reset(CFDataCreate(kCFAllocatorDefault, reinterpret_cast<const UInt8*>(payload->data()),
                                         static_cast<CFIndex>(payload->size())));
        }
        auto light_level = owned<CFDataRef>{};
        if (settings.light_level) {
            auto payload = std::vector<std::byte>{};
            media::detail::append_big_endian(payload, settings.light_level->max_content, 2);
            media::detail::append_big_endian(payload, settings.light_level->max_frame_average, 2);
            light_level.reset(CFDataCreate(kCFAllocatorDefault,
                                           reinterpret_cast<const UInt8*>(payload.data()),
                                           static_cast<CFIndex>(payload.size())));
        }

        auto self = std::make_unique<encode_session::state>();
        self->type = known->type;
        self->tick = tick;
        self->reordering = settings.reordering;
        self->in_flight = settings.in_flight;
        self->width = settings.width;
        self->height = settings.height;
        self->format = settings.format;

        auto forced = std::array<const void*, 1>{kVTEncodeFrameOptionKey_ForceKeyFrame};
        auto truth = std::array<const void*, 1>{kCFBooleanTrue};
        self->keyed.reset(CFDictionaryCreate(kCFAllocatorDefault, forced.data(), truth.data(), forced.size(),
                                             &kCFTypeDictionaryKeyCallBacks,
                                             &kCFTypeDictionaryValueCallBacks));

        const auto deep = settings.format == media::frame_format::p010;
        auto pixel_type = static_cast<std::int32_t>(deep ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                                                         : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
        const auto pixel_number =
            owned<CFNumberRef>{CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pixel_type)};
        const auto surface = owned<CFDictionaryRef>{CFDictionaryCreate(kCFAllocatorDefault, nullptr, nullptr,
                                                                       0, &kCFTypeDictionaryKeyCallBacks,
                                                                       &kCFTypeDictionaryValueCallBacks)};
        auto attribute_keys = std::array<const void*, 2>{
            kCVPixelBufferPixelFormatTypeKey,
            kCVPixelBufferIOSurfacePropertiesKey,
        };
        auto attribute_values = std::array<const void*, 2>{pixel_number.get(), surface.get()};
        const auto attributes = owned<CFDictionaryRef>{CFDictionaryCreate(
            kCFAllocatorDefault, attribute_keys.data(), attribute_values.data(), attribute_keys.size(),
            &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};

        const auto widest = std::uint32_t{std::numeric_limits<std::int32_t>::max()};
        VTCompressionSessionRef made = nullptr;
        if (const auto status = VTCompressionSessionCreate(
                kCFAllocatorDefault, static_cast<std::int32_t>(std::min(settings.width, widest)),
                static_cast<std::int32_t>(std::min(settings.height, widest)), known->type, hardware().get(),
                attributes.get(), kCFAllocatorDefault, &encode_session::state::arrived, self.get(), &made);
            status != noErr) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("VideoToolbox opens no hardware {} encoder of {}x{} pictures: "
                            "VTCompressionSessionCreate failed with {}",
                            known->name, settings.width, settings.height, status),
            });
        }
        self->session.reset(made);

        auto interval = std::numeric_limits<std::int32_t>::max();
        const auto longest =
            owned<CFNumberRef>{CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &interval)};
        auto rate = static_cast<double>(tick.denominator) / tick.numerator;
        const auto expected_rate =
            owned<CFNumberRef>{CFNumberCreate(kCFAllocatorDefault, kCFNumberFloat64Type, &rate)};
        auto fixed = std::int32_t{};
        auto quantizer = owned<CFNumberRef>{};
        if (quantized && settings.qp) {
            fixed = static_cast<std::int32_t>(*settings.qp);
            quantizer.reset(CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &fixed));
        }
        auto bits = std::int64_t{settings.bitrate.value_or(0)};
        auto most_bits = std::min<std::int64_t>(bits * 2, std::numeric_limits<std::uint32_t>::max());
        const auto bitrate =
            owned<CFNumberRef>{CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &bits)};
        const auto most_bitrate =
            owned<CFNumberRef>{CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &most_bits)};

        CFStringRef profile = kVTProfileLevel_H264_High_AutoLevel;
        if (known->type == kCMVideoCodecType_HEVC) {
            profile = deep ? kVTProfileLevel_HEVC_Main10_AutoLevel : kVTProfileLevel_HEVC_Main_AutoLevel;
        }

        struct property {
            CFStringRef key;
            CFTypeRef value;
            std::string_view name;
        };

        auto properties = std::vector<property>{
            {
                .key = kVTCompressionPropertyKey_ProfileLevel,
                .value = profile,
                .name = "ProfileLevel",
            },
            {
                .key = kVTCompressionPropertyKey_AllowFrameReordering,
                .value = settings.reordering ? kCFBooleanTrue : kCFBooleanFalse,
                .name = "AllowFrameReordering",
            },
            {
                .key = kVTCompressionPropertyKey_AllowOpenGOP,
                .value = kCFBooleanFalse,
                .name = "AllowOpenGOP",
            },
            {
                .key = kVTCompressionPropertyKey_MaxKeyFrameInterval,
                .value = longest.get(),
                .name = "MaxKeyFrameInterval",
            },
            {
                .key = kVTCompressionPropertyKey_ExpectedFrameRate,
                .value = expected_rate.get(),
                .name = "ExpectedFrameRate",
            },
            {
                .key = kVTCompressionPropertyKey_ColorPrimaries,
                .value = primaries,
                .name = "ColorPrimaries",
            },
            {
                .key = kVTCompressionPropertyKey_TransferFunction,
                .value = transfer,
                .name = "TransferFunction",
            },
            {
                .key = kVTCompressionPropertyKey_YCbCrMatrix,
                .value = matrix,
                .name = "YCbCrMatrix",
            },
            {
                .key = CFSTR("ChromaLocationTopField"),
                .value = location,
                .name = "ChromaLocationTopField",
            },
            {
                .key = CFSTR("ChromaLocationBottomField"),
                .value = location,
                .name = "ChromaLocationBottomField",
            },
        };
        if (known->type == kCMVideoCodecType_HEVC) {
            properties.push_back({
                .key = kVTCompressionPropertyKey_HDRMetadataInsertionMode,
                .value = kVTHDRMetadataInsertionMode_None,
                .name = "HDRMetadataInsertionMode",
            });
        }
        if (quantizer) {
            properties.push_back({
                .key = kVTCompressionPropertyKey_MinAllowedFrameQP,
                .value = quantizer.get(),
                .name = "MinAllowedFrameQP",
            });
            properties.push_back({
                .key = kVTCompressionPropertyKey_MaxAllowedFrameQP,
                .value = quantizer.get(),
                .name = "MaxAllowedFrameQP",
            });
        }
        if (settings.bitrate) {
            properties.push_back({
                .key = kVTCompressionPropertyKey_VariableBitRate,
                .value = bitrate.get(),
                .name = "VariableBitRate",
            });
            properties.push_back({
                .key = kVTCompressionPropertyKey_VBVMaxBitRate,
                .value = most_bitrate.get(),
                .name = "VBVMaxBitRate",
            });
        }
        if (mastering) {
            properties.push_back({
                .key = kVTCompressionPropertyKey_MasteringDisplayColorVolume,
                .value = mastering.get(),
                .name = "MasteringDisplayColorVolume",
            });
        }
        if (light_level) {
            properties.push_back({
                .key = kVTCompressionPropertyKey_ContentLightLevelInfo,
                .value = light_level.get(),
                .name = "ContentLightLevelInfo",
            });
        }

        for (const auto& [key, value, name] : properties) {
            if (const auto status = VTSessionSetProperty(made, key, value); status != noErr) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox's {} encoder takes no {}: VTSessionSetProperty failed with {}",
                                known->name, name, status),
                });
            }
        }
        if (const auto status = VTCompressionSessionPrepareToEncodeFrames(made); status != noErr) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("VideoToolbox's {} encoder codes no {}x{} pictures with these settings: "
                            "VTCompressionSessionPrepareToEncodeFrames failed with {}",
                            known->name, settings.width, settings.height, status),
            });
        }

        CFTypeRef delay = nullptr;
        if (const auto status = VTSessionCopyProperty(made, kVTCompressionPropertyKey_MaxFrameDelayCount,
                                                      kCFAllocatorDefault, &delay);
            status != noErr) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("VideoToolbox's {} encoder doesn't say how many pictures it holds back: reading "
                            "MaxFrameDelayCount failed with {}",
                            known->name, status),
            });
        }
        const auto delayed = owned<CFTypeRef>{delay};
        auto count = std::int32_t{-1};
        if (delay == nullptr || CFGetTypeID(delay) != CFNumberGetTypeID() ||
            CFNumberGetValue(static_cast<CFNumberRef>(delay), kCFNumberSInt32Type, &count) == 0 ||
            count < 0) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "VideoToolbox's session holds back {} pictures, and rei waits on a bounded number",
                    count),
            });
        }
        self->held = static_cast<std::uint32_t>(count);

        return self;
    }

    encode_session::encode_session(std::unique_ptr<encode_session::state> state) noexcept
        : m_state(std::move(state)) {}

    encode_session::encode_session(encode_session&& other) noexcept = default;

    auto encode_session::operator=(encode_session&& other) noexcept -> encode_session& = default;

    encode_session::~encode_session() = default;

    auto encode_session::check(std::string_view codec, std::uint32_t width, std::uint32_t height)
        -> std::expected<void, rei::error> {
        const auto known = std::ranges::find(codecs, codec, &named_codec::name);
        if (known == codecs.end()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei looks for VideoToolbox's h264, h265 and av1 encoders, and {} was asked",
                            codec),
            });
        }

        const auto widest = std::uint32_t{std::numeric_limits<std::int32_t>::max()};
        VTCompressionSessionRef made = nullptr;
        auto status = VTCompressionSessionCreate(
            kCFAllocatorDefault, static_cast<std::int32_t>(std::min(width, widest)),
            static_cast<std::int32_t>(std::min(height, widest)), known->type, hardware().get(), nullptr,
            kCFAllocatorDefault, nullptr, nullptr, &made);
        const auto session =
            std::unique_ptr<std::remove_pointer_t<VTCompressionSessionRef>, invalidated>{made};
        if (status == noErr) {
            status = VTCompressionSessionPrepareToEncodeFrames(made);
        }
        if (status != noErr) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("this Mac has no hardware {} encoder for {}x{} pictures: VideoToolbox answers {}",
                            codec, width, height, status),
            });
        }

        return {};
    }

    auto encode_session::parameter_sets(const apple::encode_settings& settings)
        -> std::expected<std::vector<std::byte>, rei::error> {
        auto trial = encode_session::state::open(settings, false);
        if (!trial) {
            return std::unexpected(std::move(trial).error());
        }

        auto& self = **trial;
        auto gray = self.pooled();
        if (!gray) {
            return std::unexpected(std::move(gray).error());
        }
        const auto sample = settings.format == media::frame_format::p010 ? 2uz : 1uz;
        const auto luma =
            std::vector(std::size_t{settings.width} * settings.height * sample, std::byte{0x80});
        const auto chroma = std::vector(luma.size() / 2, std::byte{0x80});
        if (auto written = gray->write(luma, chroma); !written) {
            return std::unexpected(std::move(written).error());
        }
        if (auto coded = self.submit(*gray, true); !coded) {
            return std::unexpected(std::move(coded).error());
        }
        if (auto drained = self.drain(); !drained) {
            return std::unexpected(std::move(drained).error());
        }

        const auto lock = std::scoped_lock{self.mutex};
        if (self.parameter_sets.empty()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "VideoToolbox coded a gray picture and gave no parameter sets for it",
            });
        }

        return std::move(self.parameter_sets);
    }

    auto encode_session::make(const apple::encode_settings& settings,
                              std::span<const std::byte> parameter_sets)
        -> std::expected<encode_session, rei::error> {
        if (parameter_sets.empty()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "a session is made with the parameter sets its pictures are to have, and none were given",
            });
        }

        auto made = encode_session::state::open(settings, true);
        if (!made) {
            return std::unexpected(std::move(made).error());
        }

        (*made)->parameter_sets.assign_range(parameter_sets);
        return encode_session{*std::move(made)};
    }

    auto encode_session::held() const noexcept -> std::uint32_t {
        return m_state->held;
    }

    auto encode_session::busy() const -> bool {
        auto& self = *m_state;
        const auto lock = std::scoped_lock{self.mutex};
        return !self.failure && self.pending >= self.in_flight + self.held;
    }

    auto encode_session::picture() const -> std::expected<apple::pixel_buffer, rei::error> {
        return m_state->pooled();
    }

    auto encode_session::encode(const apple::pixel_buffer& picture, bool key)
        -> std::expected<std::vector<media::packet>, rei::error> {
        auto& self = *m_state;
        if (picture.width() != self.width || picture.height() != self.height) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the pixel buffer is {}x{}, and the session's frames are {}x{}", picture.width(),
                            picture.height(), self.width, self.height),
            });
        }
        if (picture.format() != self.format || picture.range() != media::range::limited) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the pixel buffer isn't one of limited-range {}-bit two-plane frames, which the "
                            "session codes",
                            self.format == media::frame_format::p010 ? 10 : 8),
            });
        }

        return self.submit(picture, key);
    }

    auto encode_session::flush() -> std::expected<std::vector<media::packet>, rei::error> {
        return m_state->drain();
    }
} // namespace rei::media::apple
