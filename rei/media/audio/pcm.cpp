#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/detail/enum_text.hpp"
#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/pcm.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto longest_block = media::ticks{1'024};

        auto format_of(std::string_view codec) noexcept -> std::optional<media::pcm_format> {
            const auto kind = std::ranges::find(detail::pcm_kinds, codec, &detail::pcm_kind::codec);
            if (kind == detail::pcm_kinds.end()) {
                return std::nullopt;
            }

            return static_cast<media::pcm_format>(kind - detail::pcm_kinds.begin());
        }

        template <std::size_t width, bool big>
        auto load(std::span<const std::byte> data, std::size_t offset) noexcept -> std::uint64_t {
            auto value = std::uint64_t{};
            for (auto i = 0uz; i < width; i++) {
                value = (value << 8) |
                        std::to_integer<std::uint64_t>(data[big ? offset + i : offset + width - 1 - i]);
            }

            return value;
        }

        template <std::size_t width, bool big>
        auto store(std::span<std::byte> data, std::size_t offset, std::uint64_t value) noexcept -> void {
            for (auto i = 0uz; i < width; i++) {
                data[big ? offset + width - 1 - i : offset + i] =
                    static_cast<std::byte>((value >> (8 * i)) & 0xff);
            }
        }

        template <std::size_t width, bool big, bool floating, bool sign>
        auto decode_as(std::span<const std::byte> data, std::span<float> into) noexcept -> void {
            constexpr auto bits = width * 8;
            constexpr auto step = 1.0f / static_cast<float>(std::uint64_t{1} << (bits - 1));
            for (auto i = 0uz; i < into.size(); i++) {
                const auto value = load<width, big>(data, i * width);
                if constexpr (floating && width == 4) {
                    into[i] = std::bit_cast<float>(static_cast<std::uint32_t>(value));
                } else if constexpr (floating) {
                    into[i] = static_cast<float>(std::bit_cast<double>(value));
                } else if constexpr (!sign) {
                    into[i] = static_cast<float>(static_cast<std::int32_t>(value) - 128) / 128.0f;
                } else {
                    const auto shifted = static_cast<std::uint32_t>(value) << (32 - bits);
                    const auto extended = static_cast<std::int32_t>(shifted) >> (32 - bits);
                    into[i] = static_cast<float>(extended) * step;
                }
            }
        }

        template <std::size_t width, bool big, bool floating, bool sign>
        auto encode_as(std::span<const float> samples, std::span<std::byte> into) noexcept -> void {
            constexpr auto bits = width * 8;
            constexpr auto top = static_cast<double>(std::uint64_t{1} << (bits - 1));
            for (auto i = 0uz; i < samples.size(); i++) {
                auto value = std::uint64_t{};
                if constexpr (floating && width == 4) {
                    value = std::bit_cast<std::uint32_t>(samples[i]);
                } else if constexpr (floating) {
                    value = std::bit_cast<std::uint64_t>(static_cast<double>(samples[i]));
                } else {
                    const auto scaled = std::isnan(samples[i]) ? 0.0 : std::round(samples[i] * top);
                    const auto integer = static_cast<std::int64_t>(std::clamp(scaled, -top, top - 1));
                    value = static_cast<std::uint64_t>(sign ? integer : integer + 128);
                }

                store<width, big>(into, i * width, value);
            }
        }

        template <typename VisitorType>
        auto dispatch(media::pcm_format format, VisitorType&& visitor) -> void {
            switch (format) {
            case media::pcm_format::u8:
                visitor.template operator()<1, false, false, false>();
                break;
            case media::pcm_format::s8:
                visitor.template operator()<1, false, false, true>();
                break;
            case media::pcm_format::s16le:
                visitor.template operator()<2, false, false, true>();
                break;
            case media::pcm_format::s16be:
                visitor.template operator()<2, true, false, true>();
                break;
            case media::pcm_format::s24le:
                visitor.template operator()<3, false, false, true>();
                break;
            case media::pcm_format::s24be:
                visitor.template operator()<3, true, false, true>();
                break;
            case media::pcm_format::s32le:
                visitor.template operator()<4, false, false, true>();
                break;
            case media::pcm_format::s32be:
                visitor.template operator()<4, true, false, true>();
                break;
            case media::pcm_format::f32le:
                visitor.template operator()<4, false, true, true>();
                break;
            case media::pcm_format::f32be:
                visitor.template operator()<4, true, true, true>();
                break;
            case media::pcm_format::f64le:
                visitor.template operator()<8, false, true, true>();
                break;
            case media::pcm_format::f64be:
                visitor.template operator()<8, true, true, true>();
                break;
            }
        }
    } // namespace

    pcm::decoder::decoder(media::pcm_format format, std::size_t channels) noexcept
        : m_format(format), m_channels(channels) {}

    auto pcm::decoder::make(const media::audio_stream& stream) -> std::expected<decoder, rei::error> {
        const auto format = format_of(stream.codec);
        if (!format) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("'{}' isn't one of the PCM codecs", stream.codec),
            });
        }
        if (stream.sound.channels.count == 0) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "a PCM stream has no channels"});
        }

        return decoder{*format, stream.sound.channels.count};
    }

    auto pcm::decoder::decode(std::span<const std::byte> data, std::vector<float>& into)
        -> std::expected<void, rei::error> {
        const auto& kind = detail::pcm_kinds[std::to_underlying(m_format)];
        if (data.size() % (kind.bytes * m_channels) != 0) {
            into.clear();
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("a {} packet of {} bytes doesn't hold whole samples of {} channels", kind.codec,
                            data.size(), m_channels),
            });
        }

        into.resize(data.size() / kind.bytes);
        dispatch(m_format, [&]<std::size_t size, bool big, bool floating, bool sign> -> void {
            decode_as<size, big, floating, sign>(data, into);
        });
        return {};
    }

    auto pcm::decoder::reset() noexcept -> void {}

    pcm::encoder::encoder(media::audio_stream stream, media::pcm_format format) noexcept
        : m_stream(std::move(stream)), m_format(format) {}

    auto pcm::encoder::make(const media::sound_info& info, const pcm& settings)
        -> std::expected<encoder, rei::error> {
        const auto index = std::to_underlying(settings.format);
        if (index >= detail::pcm_kinds.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} isn't a PCM format", index),
            });
        }

        const auto& kind = detail::pcm_kinds[index];
        auto stream = media::audio_stream{.codec = std::string{kind.codec}, .config = {}, .sound = info};
        stream.depth = static_cast<std::uint8_t>(kind.bytes * 8);
        stream.time_base = {.numerator = 1, .denominator = info.rate};
        return encoder{std::move(stream), settings.format};
    }

    auto pcm::encoder::stream() const noexcept -> const media::audio_stream& {
        return m_stream;
    }

    auto pcm::encoder::block() noexcept -> media::ticks {
        return longest_block;
    }

    auto pcm::encoder::encode(std::span<const float> block, std::vector<std::byte>& into)
        -> std::expected<void, rei::error> {
        into.resize(block.size() * detail::pcm_kinds[std::to_underlying(m_format)].bytes);
        dispatch(m_format, [&]<std::size_t size, bool big, bool floating, bool sign> -> void {
            encode_as<size, big, floating, sign>(block, into);
        });
        return {};
    }

    auto pcm::name() noexcept -> std::string_view {
        return "pcm";
    }

    auto pcm::matches(const media::audio_stream& stream) noexcept -> bool {
        return format_of(stream.codec).has_value();
    }
} // namespace rei::media

template auto rei::core::detail::enum_text(rei::media::pcm_format value) -> std::string;
