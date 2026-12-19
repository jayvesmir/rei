#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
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
#include "rei/media/backend/apple/decode.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/bytes.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/detail.hpp"

namespace rei::media::apple {
    namespace {
        struct released {
            auto operator()(CFTypeRef held) const noexcept -> void { CFRelease(held); }
        };

        template <typename RefType> using owned = std::unique_ptr<std::remove_pointer_t<RefType>, released>;

        struct invalidated {
            auto operator()(VTDecompressionSessionRef session) const noexcept -> void {
                VTDecompressionSessionInvalidate(session);
                CFRelease(session);
            }
        };

        using session_handle = std::unique_ptr<std::remove_pointer_t<VTDecompressionSessionRef>, invalidated>;
        using description_handle = owned<CMVideoFormatDescriptionRef>;

        struct codec {
            std::string_view name;
            CMVideoCodecType type;
            std::string_view atom;
            std::size_t length_at;
        };

        constexpr auto codecs = std::to_array<codec>({
            {.name = "h264", .type = kCMVideoCodecType_H264, .atom = "avcC", .length_at = 4},
            {.name = "h265", .type = kCMVideoCodecType_HEVC, .atom = "hvcC", .length_at = 21},
            {.name = "av1", .type = kCMVideoCodecType_AV1, .atom = "av1C", .length_at = 0},
        });

        constexpr auto lost_session = std::to_array<OSStatus>({
            kVTInvalidSessionErr,
            kVTVideoDecoderMalfunctionErr,
            kVTVideoDecoderRemovedErr,
            kVTSessionMalfunctionErr,
        });

        struct session_parts {
            description_handle description;
            owned<CFDictionaryRef> attributes;
            session_handle session;
        };

        struct output {
            OSStatus status{};
            VTDecodeInfoFlags flags{};
            std::optional<apple::pixel_buffer> buffer;
        };

        auto mutable_dictionary() -> owned<CFMutableDictionaryRef> {
            return owned<CFMutableDictionaryRef>{CFDictionaryCreateMutable(
                kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks)};
        }

        auto data_of(std::span<const std::byte> bytes) -> owned<CFDataRef> {
            return owned<CFDataRef>{CFDataCreate(kCFAllocatorDefault,
                                                 reinterpret_cast<const UInt8*>(bytes.data()),
                                                 static_cast<CFIndex>(bytes.size()))};
        }

        auto known_codec(const media::video_stream& stream) -> std::expected<codec, rei::error> {
            const auto found = std::ranges::find(codecs, stream.codec, &codec::name);
            if (found == codecs.end()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the stream is {}, and VideoToolbox decodes av1, h264 and h265",
                                stream.codec),
                });
            }

            return *found;
        }

        auto output_type(const codec& known, const media::frame_info& frames)
            -> std::expected<OSType, rei::error> {
            const auto full = frames.range == media::range::full;
            switch (frames.format) {
            case media::frame_format::nv12:
                return full ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                            : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
            case media::frame_format::p010:
                return full ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                            : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange;
            case media::frame_format::p012:
                break;
            }

            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "the stream's {} frames have 12 bits a sample, and VideoToolbox decodes only into "
                    "CoreVideo's 8 and 10-bit 4:2:0 pixel buffers",
                    known.name),
            });
        }

        auto attributes_for(OSType type) -> owned<CFDictionaryRef> {
            const auto value = static_cast<SInt32>(type);
            const auto number =
                owned<CFNumberRef>{CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &value)};
            const auto surface = mutable_dictionary();
            auto attributes = mutable_dictionary();
            CFDictionarySetValue(attributes.get(), kCVPixelBufferPixelFormatTypeKey, number.get());
            CFDictionarySetValue(attributes.get(), kCVPixelBufferIOSurfacePropertiesKey, surface.get());
            CFDictionarySetValue(attributes.get(), kCVPixelBufferMetalCompatibilityKey, kCFBooleanTrue);
            return owned<CFDictionaryRef>{attributes.release()};
        }

        auto chroma_location(media::chroma_siting siting) noexcept -> CFStringRef {
            switch (siting) {
            case media::chroma_siting::left:
                return kCMFormatDescriptionChromaLocation_Left;
            case media::chroma_siting::center:
                return kCMFormatDescriptionChromaLocation_Center;
            case media::chroma_siting::top_left:
                return kCMFormatDescriptionChromaLocation_TopLeft;
            case media::chroma_siting::top:
                return kCMFormatDescriptionChromaLocation_Top;
            case media::chroma_siting::bottom_left:
                return kCMFormatDescriptionChromaLocation_BottomLeft;
            case media::chroma_siting::bottom:
                return kCMFormatDescriptionChromaLocation_Bottom;
            case media::chroma_siting::unspecified:
                break;
            }

            return nullptr;
        }

        auto extensions_of(const media::video_stream& stream)
            -> std::expected<owned<CFMutableDictionaryRef>, rei::error> {
            const auto& frames = stream.frames;
            auto extensions = mutable_dictionary();
            const auto tags = std::to_array<std::pair<CFStringRef, CFStringRef>>({
                {
                    kCMFormatDescriptionExtension_ColorPrimaries,
                    CVColorPrimariesGetStringForIntegerCodePoint(std::to_underlying(frames.color.primaries)),
                },
                {
                    kCMFormatDescriptionExtension_TransferFunction,
                    CVTransferFunctionGetStringForIntegerCodePoint(std::to_underlying(frames.color.transfer)),
                },
                {
                    kCMFormatDescriptionExtension_YCbCrMatrix,
                    CVYCbCrMatrixGetStringForIntegerCodePoint(std::to_underlying(frames.matrix)),
                },
                {kCMFormatDescriptionExtension_ChromaLocationTopField, chroma_location(frames.siting)},
                {kCMFormatDescriptionExtension_ChromaLocationBottomField, chroma_location(frames.siting)},
            });
            for (const auto& [key, value] : tags) {
                if (value != nullptr) {
                    CFDictionarySetValue(extensions.get(), key, value);
                }
            }
            CFDictionarySetValue(extensions.get(), kCMFormatDescriptionExtension_FullRangeVideo,
                                 frames.range == media::range::full ? kCFBooleanTrue : kCFBooleanFalse);

            if (stream.mastering) {
                const auto payload = media::detail::mastering_payload(*stream.mastering);
                if (!payload) {
                    return std::unexpected(payload.error());
                }

                CFDictionarySetValue(extensions.get(),
                                     kCMFormatDescriptionExtension_MasteringDisplayColorVolume,
                                     data_of(*payload).get());
            }
            if (stream.light_level) {
                auto payload = std::vector<std::byte>{};
                media::detail::append_big_endian(payload, stream.light_level->max_content, 2);
                media::detail::append_big_endian(payload, stream.light_level->max_frame_average, 2);
                CFDictionarySetValue(extensions.get(), kCMFormatDescriptionExtension_ContentLightLevelInfo,
                                     data_of(payload).get());
            }

            return extensions;
        }

        auto sequence_header(std::span<const std::byte> data) -> std::span<const std::byte> {
            for (auto offset = 0uz; offset < data.size();) {
                const auto header = std::to_integer<std::uint32_t>(data[offset]);
                auto start = offset + 1 + ((header >> 2) & 1);
                auto size = start <= data.size() ? data.size() - start : 0;
                if ((header & 0x02) != 0) {
                    size = 0;
                    for (auto shift = 0uz; start < data.size() && shift < 56; shift += 7) {
                        const auto part = std::to_integer<std::size_t>(data[start]);
                        size |= (part & 0x7f) << shift;
                        start++;
                        if ((part & 0x80) == 0) {
                            break;
                        }
                    }
                }
                if (start > data.size() || size > data.size() - start) {
                    return {};
                }
                if (((header >> 3) & 0x0f) == 1) {
                    return data.subspan(offset, start + size - offset);
                }

                offset = start + size;
            }

            return {};
        }

        auto av1_record(const media::frame_info& frames, std::span<const std::byte> key)
            -> std::vector<std::byte> {
            const auto position = [&] -> std::uint32_t {
                if (frames.siting == media::chroma_siting::left) {
                    return 1;
                }

                return frames.siting == media::chroma_siting::top_left ? 2 : 0;
            }();
            const auto high = frames.format == media::frame_format::nv12 ? 0U : 1U;
            auto record = std::vector<std::byte>{
                std::byte{0x81},
                std::byte{0x1f},
                static_cast<std::byte>((high << 6) | 0x0cU | position),
                std::byte{},
            };
            record.append_range(sequence_header(key));
            return record;
        }

        auto described(const codec& known, const media::video_stream& stream,
                       std::span<const std::byte> record) -> std::expected<description_handle, rei::error> {
            auto extensions = extensions_of(stream);
            if (!extensions) {
                return std::unexpected(extensions.error());
            }

            const auto atom = owned<CFStringRef>{CFStringCreateWithBytes(
                kCFAllocatorDefault, reinterpret_cast<const UInt8*>(known.atom.data()),
                static_cast<CFIndex>(known.atom.size()), kCFStringEncodingASCII, 0)};
            const auto atoms = mutable_dictionary();
            CFDictionarySetValue(atoms.get(), atom.get(), data_of(record).get());
            CFDictionarySetValue(extensions->get(),
                                 kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms, atoms.get());

            CMVideoFormatDescriptionRef description = nullptr;
            const auto status = CMVideoFormatDescriptionCreate(
                kCFAllocatorDefault, known.type, static_cast<std::int32_t>(stream.frames.width),
                static_cast<std::int32_t>(stream.frames.height), extensions->get(), &description);
            if (status != noErr) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("CoreMedia describes no {}x{} {} stream by its {} record: "
                                "CMVideoFormatDescriptionCreate failed with {}",
                                stream.frames.width, stream.frames.height, known.name, known.atom, status),
                });
            }

            return description_handle{description};
        }

        auto described_by_sets(const codec& known, const media::video_stream& stream,
                               std::span<const std::span<const std::byte>> sets, std::uint32_t length_size)
            -> std::expected<description_handle, rei::error> {
            const auto pointers = sets |
                                  std::views::transform([](std::span<const std::byte> set) -> const UInt8* {
                                      return reinterpret_cast<const UInt8*>(set.data());
                                  }) |
                                  std::ranges::to<std::vector>();
            const auto sizes = sets |
                               std::views::transform(
                                   [](std::span<const std::byte> set) -> std::size_t { return set.size(); }) |
                               std::ranges::to<std::vector>();

            CMVideoFormatDescriptionRef description = nullptr;
            auto status = OSStatus{};
            if (known.type == kCMVideoCodecType_H264) {
                status = CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    kCFAllocatorDefault, sets.size(), pointers.data(), sizes.data(),
                    static_cast<int>(length_size), &description);
            } else {
                auto extensions = extensions_of(stream);
                if (!extensions) {
                    return std::unexpected(extensions.error());
                }

                status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                    kCFAllocatorDefault, sets.size(), pointers.data(), sizes.data(),
                    static_cast<int>(length_size), extensions->get(), &description);
            }
            if (status != noErr) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("CoreMedia describes no {} stream by the key packet's {} parameter sets: it "
                                "failed with {}",
                                known.name, sets.size(), status),
                });
            }

            return description_handle{description};
        }

        auto open(CMVideoFormatDescriptionRef description, CFDictionaryRef attributes)
            -> std::expected<session_handle, OSStatus> {
            const auto callback = VTDecompressionOutputCallbackRecord{
                .decompressionOutputCallback = [](void*, void* frame, OSStatus status,
                                                  VTDecodeInfoFlags flags, CVImageBufferRef image, CMTime,
                                                  CMTime) -> void {
                    auto& out = *static_cast<output*>(frame);
                    out.status = status;
                    out.flags = flags;
                    out.buffer =
                        image != nullptr ? std::optional{apple::pixel_buffer::share(image)} : std::nullopt;
                },
                .decompressionOutputRefCon = nullptr,
            };

            VTDecompressionSessionRef session = nullptr;
            const auto status = VTDecompressionSessionCreate(kCFAllocatorDefault, description, nullptr,
                                                             attributes, &callback, &session);
            if (status != noErr) {
                return std::unexpected(status);
            }

            return session_handle{session};
        }

        auto opened(const codec& known, const media::frame_info& frames, OSType type,
                    std::expected<description_handle, rei::error> description)
            -> std::expected<session_parts, rei::error> {
            if (!description) {
                return std::unexpected(std::move(description).error());
            }

            auto attributes = attributes_for(type);
            auto session = open(description->get(), attributes.get());
            if (!session) {
                const auto size = CMVideoFormatDescriptionGetDimensions(description->get());
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("VideoToolbox opens no {} decoder of {}x{} {}-bit frames: "
                                "VTDecompressionSessionCreate failed with {}",
                                known.name, size.width, size.height,
                                frames.format == media::frame_format::nv12 ? 8 : 10, session.error()),
                });
            }

            return session_parts{
                .description = *std::move(description),
                .attributes = std::move(attributes),
                .session = *std::move(session),
            };
        }

        auto key_description(const codec& known, const media::video_stream& stream, const media::packet& key)
            -> std::expected<description_handle, rei::error> {
            if (known.type == kCMVideoCodecType_AV1) {
                return described(known, stream, av1_record(stream.frames, key.data));
            }

            const auto config = std::span{stream.config};
            if (config.size() <= known.length_at) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "the stream's {} record is {} bytes, too few to give its NAL units' length size",
                        known.atom, config.size()),
                });
            }

            const auto length_size = (std::to_integer<std::uint32_t>(config[known.length_at]) & 0x03) + 1;
            const auto units = media::detail::nal_units(key.data, length_size);
            if (!units) {
                return std::unexpected(units.error());
            }

            const auto hevc = known.type == kCMVideoCodecType_HEVC;
            const auto type_of = [&](std::span<const std::byte> unit) -> std::uint32_t {
                const auto first = std::to_integer<std::uint32_t>(unit[0]);
                return hevc ? (first >> 1) & 0x3f : first & 0x1f;
            };
            const auto needed =
                hevc ? std::vector<std::uint32_t>{32, 33, 34} : std::vector<std::uint32_t>{7, 8};
            const auto sets = *units | std::views::transform(&media::detail::nal_unit::bytes) |
                              std::views::filter([&](std::span<const std::byte> unit) -> bool {
                                  return !unit.empty() && std::ranges::contains(needed, type_of(unit));
                              }) |
                              std::ranges::to<std::vector>();
            const auto complete = std::ranges::all_of(needed, [&](std::uint32_t type) -> bool {
                return std::ranges::contains(sets, type, type_of);
            });

            return complete ? described_by_sets(known, stream, sets, length_size)
                            : described(known, stream, config);
        }
    } // namespace

    struct decode_session::state {
        session_parts parts;
        bool lost{};
    };

    decode_session::decode_session(std::unique_ptr<decode_session::state> state) noexcept
        : m_state(std::move(state)) {}

    decode_session::decode_session(decode_session&& other) noexcept = default;

    auto decode_session::operator=(decode_session&& other) noexcept -> decode_session& = default;

    decode_session::~decode_session() = default;

    auto decode_session::make(const media::video_stream& stream)
        -> std::expected<decode_session, rei::error> {
        const auto known = known_codec(stream);
        if (!known) {
            return std::unexpected(known.error());
        }
        const auto type = output_type(*known, stream.frames);
        if (!type) {
            return std::unexpected(type.error());
        }

        const auto record = known->type == kCMVideoCodecType_AV1 && stream.config.empty()
                                ? av1_record(stream.frames, {})
                                : stream.config;
        return opened(*known, stream.frames, *type, described(*known, stream, record))
            .transform([](session_parts parts) -> decode_session {
                return decode_session{
                    std::make_unique<state>(state{.parts = std::move(parts), .lost = false})};
            });
    }

    auto decode_session::make(const media::video_stream& stream, const media::packet& key)
        -> std::expected<decode_session, rei::error> {
        const auto known = known_codec(stream);
        if (!known) {
            return std::unexpected(known.error());
        }
        const auto type = output_type(*known, stream.frames);
        if (!type) {
            return std::unexpected(type.error());
        }

        return opened(*known, stream.frames, *type, key_description(*known, stream, key))
            .transform([](session_parts parts) -> decode_session {
                return decode_session{
                    std::make_unique<state>(state{.parts = std::move(parts), .lost = false})};
            });
    }

    auto decode_session::decode(const media::packet& packet)
        -> std::expected<std::optional<apple::pixel_buffer>, rei::error> {
        auto& self = *m_state;
        auto& parts = self.parts;
        if (self.lost) {
            auto session = open(parts.description.get(), parts.attributes.get());
            if (!session) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format(
                        "VideoToolbox lost its decoder and opens no other: VTDecompressionSessionCreate "
                        "failed with {}",
                        session.error()),
                });
            }

            parts.session = *std::move(session);
            self.lost = false;
        }

        const auto size = packet.data.size();
        CMBlockBufferRef block = nullptr;
        if (const auto status = CMBlockBufferCreateWithMemoryBlock(
                kCFAllocatorDefault, const_cast<std::byte*>(packet.data.data()), size, kCFAllocatorNull,
                nullptr, 0, size, 0, &block);
            status != kCMBlockBufferNoErr) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("CoreMedia takes no packet of {} bytes: CMBlockBufferCreateWithMemoryBlock "
                            "failed with {}",
                            size, status),
            });
        }

        const auto wrapped = owned<CMBlockBufferRef>{block};
        CMSampleBufferRef sample = nullptr;
        if (const auto status =
                CMSampleBufferCreateReady(kCFAllocatorDefault, wrapped.get(), parts.description.get(), 1, 0,
                                          nullptr, 1, &size, &sample);
            status != noErr) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("CoreMedia takes no packet of {} bytes: CMSampleBufferCreateReady failed with {}",
                            size, status),
            });
        }

        const auto held = owned<CMSampleBufferRef>{sample};
        auto out = output{};
        auto status = VTDecompressionSessionDecodeFrame(parts.session.get(), held.get(), 0, &out, nullptr);
        if (status == noErr) {
            status = out.status;
        }
        if (status == kVTVideoDecoderReferenceMissingErr) {
            return std::nullopt;
        }
        if (status != noErr) {
            self.lost = std::ranges::contains(lost_session, status);
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("VideoToolbox decodes no picture from the packet at {}: it failed with {}",
                            packet.time, status),
            });
        }
        if ((out.flags & kVTDecodeInfo_FrameDropped) != 0) {
            return std::nullopt;
        }

        return std::move(out.buffer);
    }
} // namespace rei::media::apple
