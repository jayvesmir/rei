#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/resample.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        auto seconds(media::ticks time, std::uint32_t rate) -> double {
            return static_cast<double>(time) / rate;
        }
    } // namespace

    auto detail::check_info(const media::sound_info& info) -> std::expected<void, rei::error> {
        const auto& channels = info.channels;
        if (info.rate == 0 || channels.count == 0 ||
            (channels.speakers != 0 &&
             std::popcount(channels.speakers) != static_cast<std::int32_t>(channels.count))) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} channels (speakers 0x{:x}) at {} Hz isn't a sound", channels.count,
                            channels.speakers, info.rate),
            });
        }

        return {};
    }

    auto detail::check_samples(media::const_samples sound, const media::sound_info& expected)
        -> std::expected<void, rei::error> {
        if (sound.info != expected) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the sound has {} channels (speakers 0x{:x}) at {} Hz, not {} channels (speakers "
                            "0x{:x}) at {} Hz",
                            sound.info.channels.count, sound.info.channels.speakers, sound.info.rate,
                            expected.channels.count, expected.channels.speakers, expected.rate),
            });
        }
        if (sound.data.size() % expected.channels.count != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} floats aren't whole samples of {} channels", sound.data.size(),
                            expected.channels.count),
            });
        }

        return {};
    }

    auto detail::no_decoder(std::string_view codec, std::initializer_list<std::string_view> codecs)
        -> rei::error {
        return rei::error{
            media::error_code::not_supported,
            std::format("there is no decoder for '{}' among {}", codec,
                        codecs | std::views::join_with(std::string_view{", "}) |
                            std::ranges::to<std::string>()),
        };
    }

    auto detail::heard(const media::sound_info& info, std::vector<float> decoded, const media::packet& packet)
        -> std::expected<media::sound, rei::error> {
        const auto channels = std::size_t{info.channels.count};
        if (decoded.size() % channels != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format(
                    "the packet at {} decoded to {} floats, which aren't whole samples of {} channels",
                    packet.time, decoded.size(), channels),
            });
        }

        const auto length = static_cast<media::ticks>(decoded.size() / channels);
        const auto end = std::clamp<media::ticks>(packet.duration.value_or(length), 0, length);
        const auto before = packet.time >= 0 ? 0 : -std::max(packet.time, -length);
        const auto start = std::min(before, end);
        decoded.resize(static_cast<std::size_t>(end) * channels);
        decoded.erase(decoded.begin(), decoded.begin() + (start * static_cast<media::ticks>(channels)));
        return media::sound::make(info, std::move(decoded), packet.time + start);
    }

    auto detail::too_much_silence(std::uint32_t rate) -> rei::error {
        return rei::error{
            media::error_code::limit_exceeded,
            std::format(
                "the sound's gaps hold more than {} s of silence, more than a whole-file read fills in at "
                "{} Hz; read it with basic_audio instead",
                detail::longest_gap.count(), rate),
        };
    }

    auto detail::too_long_gap(media::ticks position, media::ticks time, std::uint32_t rate) -> rei::error {
        return rei::error{
            media::error_code::invalid_data,
            std::format("the sound jumps from {} s to {} s, more than {} s and past the track's duration, "
                        "so the gap isn't filled with silence",
                        seconds(position, rate), seconds(time, rate), detail::longest_gap.count()),
        };
    }

    sound::sound(const media::sound_info& info, std::vector<float> data, media::ticks time) noexcept
        : m_info(info), m_time(time), m_data(std::move(data)) {}

    auto sound::make(const media::sound_info& info, media::ticks length, media::ticks time)
        -> std::expected<media::sound, rei::error> {
        if (auto checked = detail::check_info(info); !checked) {
            return std::unexpected(std::move(checked).error());
        }

        const auto largest = static_cast<media::ticks>(std::vector<float>{}.max_size() / info.channels.count);
        if (length < 0 || length > largest) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a sound of {} samples of {} channels doesn't fit in memory", length,
                            info.channels.count),
            });
        }

        return media::sound{info, std::vector<float>(static_cast<std::size_t>(length) * info.channels.count),
                            time};
    }

    auto sound::make(const media::sound_info& info, std::vector<float> data, media::ticks time)
        -> std::expected<media::sound, rei::error> {
        return detail::check_info(info)
            .and_then([&] -> std::expected<void, rei::error> {
                return detail::check_samples({.info = info, .data = data}, info);
            })
            .transform([&] -> media::sound { return media::sound{info, std::move(data), time}; });
    }

    sound::operator media::const_samples() const noexcept {
        return {.info = m_info, .data = m_data};
    }

    auto sound::info() const noexcept -> const media::sound_info& {
        return m_info;
    }

    auto sound::time() const noexcept -> media::ticks {
        return m_time;
    }

    auto sound::length() const noexcept -> media::ticks {
        return static_cast<media::ticks>(m_data.size() / m_info.channels.count);
    }

    auto sound::samples() noexcept -> media::samples {
        return {.info = m_info, .data = m_data};
    }

    auto sound::samples() const noexcept -> media::const_samples {
        return *this;
    }

    auto sound::convert(const media::sound_info& info) const -> std::expected<media::sound, rei::error> {
        auto converter = media::resampler::make(m_info, info);
        if (!converter) {
            return std::unexpected(std::move(converter).error());
        }

        auto converted = std::vector<float>{};
        if (auto done = converter->convert(m_data, converted); !done) {
            return std::unexpected(std::move(done).error());
        }

        auto rest = std::vector<float>{};
        converter->flush(rest);
        converted.append_range(rest);
        return media::sound{info, std::move(converted),
                            detail::scale(m_time, info.rate, m_info.rate, detail::rounding::nearest)};
    }
} // namespace rei::media
