#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <VideoToolbox/VideoToolbox.h>
#include <sys/sysctl.h>

#include "gtest/gtest.h"

#include "rei/crypto/hash.hpp"
#include "rei/media/backend/apple/decode.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        auto has_decoder(std::string_view codec) -> bool {
            if (codec != "av1") {
                return true;
            }

            auto guest = 0;
            auto size = sizeof(guest);
            const auto known = sysctlbyname("kern.hv_vmm_present", &guest, &size, nullptr, 0) == 0;
            return !(known && guest != 0) && VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1) != 0;
        }

        auto sum_of(const apple::pixel_buffer& buffer) -> std::string {
            const auto wide = buffer.format() != media::frame_format::nv12;
            const auto width = std::size_t{buffer.width()};
            const auto height = std::size_t{buffer.height()};
            auto out = std::vector<std::byte>{};
            const auto put = [&](std::span<const std::byte> plane, std::size_t index) -> void {
                if (!wide) {
                    out.push_back(plane[index]);
                    return;
                }

                const auto value = (std::to_integer<std::uint32_t>(plane[index * 2]) |
                                    (std::to_integer<std::uint32_t>(plane[(index * 2) + 1]) << 8)) >>
                                   6;
                out.push_back(static_cast<std::byte>(value & 0xff));
                out.push_back(static_cast<std::byte>(value >> 8));
            };
            const auto read =
                buffer.read([&](std::span<const std::byte> luma, std::span<const std::byte> chroma) -> void {
                    for (auto index = 0uz; index < width * height; index++) {
                        put(luma, index);
                    }
                    const auto across = (width + 1) / 2;
                    for (const auto component : {0uz, 1uz}) {
                        for (auto index = 0uz; index < across * ((height + 1) / 2); index++) {
                            put(chroma, (index * 2) + component);
                        }
                    }
                });
            EXPECT_TRUE(read) << read.error();

            const auto digest = crypto::hash<crypto::hash_function::md5>(out);
            EXPECT_TRUE(digest) << digest.error();
            if (!digest) {
                return {};
            }

            return *digest | std::views::transform([](std::byte part) -> std::string {
                return std::format("{:02x}", std::to_integer<std::uint32_t>(part));
            }) | std::views::join |
                   std::ranges::to<std::string>();
        }

        auto expected_checksums(std::string_view name) -> std::vector<std::string> {
            auto lines = std::ifstream{fixture(std::string{name} + ".framemd5")};
            auto sums = std::vector<std::string>{};
            for (auto line = std::string{}; std::getline(lines, line);) {
                if (line.starts_with("0,")) {
                    sums.push_back(line.substr(line.find_last_of(' ') + 1));
                }
            }

            return sums;
        }
    } // namespace

    TEST(apple_decode, a_session_decodes_every_packet_to_a_buffer_of_the_stream_s_format_range_and_size) {
        for (const std::string_view name : {"av1_8bit", "av1_10bit", "h264_bframes", "h265_10bit"}) {
            SCOPED_TRACE(name);
            const auto [stream, packets] = read_clip(std::string{name} + ".mp4");
            if (!has_decoder(stream.codec)) {
                continue;
            }

            auto session = apple::decode_session::make(stream);
            ASSERT_TRUE(session) << session.error();

            auto sums = std::vector<std::string>{};
            for (const auto& packet : packets) {
                const auto buffer = session->decode(packet);
                ASSERT_TRUE(buffer) << buffer.error();
                ASSERT_TRUE(*buffer) << "packet at " << packet.time;
                EXPECT_EQ((*buffer)->format(), stream.frames.format);
                EXPECT_EQ((*buffer)->range(), stream.frames.range);
                EXPECT_EQ((*buffer)->width(), stream.frames.width);
                EXPECT_EQ((*buffer)->height(), stream.frames.height);
                sums.push_back(sum_of(**buffer));
            }
            if (stream.codec == "av1") {
                EXPECT_EQ(sums, expected_checksums(name)) << "an AV1 packet's buffer is the frame it shows";
            }
        }
    }

    TEST(apple_decode, a_session_made_for_a_key_packet_decodes_by_the_sequence_the_packet_carries) {
        if (has_decoder("av1")) {
            const auto deeper = read_clip("av1_10bit.mp4");
            auto bare = deeper.video;
            bare.config.clear();
            auto renewed = apple::decode_session::make(bare, deeper.packets.front());
            ASSERT_TRUE(renewed) << renewed.error();
            const auto expected = expected_checksums("av1_10bit");
            for (auto i = 0uz; i < 4; i++) {
                const auto buffer = renewed->decode(deeper.packets[i]);
                ASSERT_TRUE(buffer) << buffer.error();
                ASSERT_TRUE(*buffer);
                EXPECT_EQ(sum_of(**buffer), expected[i]) << "frame " << i;
            }
        }

        const auto [stream, packets] = read_clip("h264_bframes.mp4");
        auto key = packets.front();
        key.data.insert_range(key.data.begin(), avc_sets(stream.config));
        auto emptied = stream;
        emptied.config = {
            stream.config[0], stream.config[1], stream.config[2], stream.config[3],
            stream.config[4], std::byte{0xe0},  std::byte{},
        };
        auto session = apple::decode_session::make(emptied, key);
        ASSERT_TRUE(session) << session.error();
        const auto buffer = session->decode(key);
        ASSERT_TRUE(buffer) << buffer.error();
        ASSERT_TRUE(*buffer);
        EXPECT_EQ((*buffer)->width(), stream.frames.width);
        EXPECT_EQ((*buffer)->height(), stream.frames.height);
    }

    TEST(apple_decode, a_stream_videotoolbox_cannot_decode_is_refused_before_any_packet) {
        auto deep = read_clip("av1_8bit.mp4").video;
        deep.frames.format = media::frame_format::p012;
        EXPECT_TRUE(has_error(apple::decode_session::make(deep), media::error_code::not_supported,
                              "the stream's av1 frames have 12 bits a sample"));

        auto foreign = deep;
        foreign.codec = "vp9";
        EXPECT_TRUE(has_error(apple::decode_session::make(foreign), media::error_code::not_supported,
                              "the stream is vp9, and VideoToolbox decodes av1, h264 and h265"));
    }
} // namespace rei::media::tests
