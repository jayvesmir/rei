#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <limits>
#include <span>
#include <system_error>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media {
    namespace {
        constexpr auto nanoseconds_per_second = std::uint64_t{1'000'000'000};
    } // namespace

    auto detail::scale(std::int64_t value, std::uint64_t multiplier, std::uint64_t divisor,
                       detail::rounding mode) noexcept -> std::int64_t {
        const auto negative = value < 0;
        const auto magnitude = negative ? std::uint64_t{} - static_cast<std::uint64_t>(value)
                                        : static_cast<std::uint64_t>(value);
        if (magnitude == 0 || multiplier == 0) {
            return 0;
        }

        constexpr auto half = std::uint64_t{0xffffffff};
        const auto low_low = (magnitude & half) * (multiplier & half);
        const auto high_low = (magnitude >> 32) * (multiplier & half);
        const auto low_high = (magnitude & half) * (multiplier >> 32);
        const auto middle = (low_low >> 32) + (high_low & half) + low_high;
        const auto high = ((magnitude >> 32) * (multiplier >> 32)) + (high_low >> 32) + (middle >> 32);
        auto low = (middle << 32) | (low_low & half);

        const auto largest = negative ? std::uint64_t{1} << 63 : (std::uint64_t{1} << 63) - 1;
        const auto saturated =
            negative ? std::numeric_limits<std::int64_t>::min() : std::numeric_limits<std::int64_t>::max();
        if (high >= divisor) {
            return saturated;
        }

        auto quotient = std::uint64_t{};
        auto remainder = high;
        for (auto bit = 0uz; bit < 64; bit++) {
            const auto carry = remainder >> 63;
            remainder = (remainder << 1) | (low >> 63);
            low <<= 1;
            quotient <<= 1;
            if (carry != 0 || remainder >= divisor) {
                remainder -= divisor;
                quotient |= 1;
            }
        }

        const auto away = mode == detail::rounding::nearest
                              ? remainder != 0 && remainder >= divisor - remainder
                              : remainder != 0 && (mode == detail::rounding::up) != negative;
        if (quotient > largest - std::uint64_t{away}) {
            return saturated;
        }

        const auto rounded = quotient + std::uint64_t{away};
        return negative ? static_cast<std::int64_t>(std::uint64_t{} - rounded)
                        : static_cast<std::int64_t>(rounded);
    }

    auto time_base::to_duration(media::ticks time) const noexcept -> std::chrono::nanoseconds {
        return std::chrono::nanoseconds{
            detail::scale(time, numerator * nanoseconds_per_second, denominator, detail::rounding::up)};
    }

    auto time_base::to_ticks(std::chrono::nanoseconds time) const noexcept -> media::ticks {
        return detail::scale(time.count(), denominator, numerator * nanoseconds_per_second,
                             detail::rounding::down);
    }

    file_source::file_source(std::ifstream file, std::uint64_t size) noexcept
        : m_file(std::move(file)), m_size(size) {}

    auto file_source::open(const std::filesystem::path& file)
        -> std::expected<media::file_source, rei::error> {
        if (auto status = std::error_code{}; std::filesystem::is_directory(file, status)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::is_a_directory),
                "failed to open " + file.string(),
            });
        }

        errno = 0;
        auto stream = std::ifstream{file, std::ios::binary};
        if (!stream.is_open()) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                "failed to open " + file.string(),
            });
        }

        stream.seekg(0, std::ios::end);
        const auto end = static_cast<std::streamoff>(stream.tellg());
        if (!stream || end < 0) {
            return std::unexpected(rei::error{
                {EIO, std::generic_category()},
                "failed to find the size of " + file.string(),
            });
        }

        return media::file_source{std::move(stream), static_cast<std::uint64_t>(end)};
    }

    auto file_source::size() -> std::expected<std::uint64_t, rei::error> {
        return m_size;
    }

    auto file_source::read(std::uint64_t offset, std::span<std::byte> into)
        -> std::expected<std::size_t, rei::error> {
        if (offset >= m_size) {
            return 0uz;
        }

        const auto count = std::min<std::uint64_t>(into.size(), m_size - offset);
        m_file.clear();
        m_file.seekg(static_cast<std::streamoff>(offset));
        m_file.read(reinterpret_cast<char*>(into.data()), static_cast<std::streamsize>(count));
        if (m_file.bad() || (m_file.fail() && !m_file.eof())) {
            return std::unexpected(rei::error{
                {EIO, std::generic_category()},
                std::format("failed to read {} bytes at offset {}", count, offset),
            });
        }

        return static_cast<std::size_t>(m_file.gcount());
    }

    file_sink::file_sink(std::ofstream file) noexcept : m_file(std::move(file)) {}

    auto file_sink::create(const std::filesystem::path& file) -> std::expected<media::file_sink, rei::error> {
        if (auto status = std::error_code{}; std::filesystem::is_directory(file, status)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::is_a_directory),
                "failed to create " + file.string(),
            });
        }

        errno = 0;
        auto stream = std::ofstream{file, std::ios::binary | std::ios::trunc};
        if (!stream.is_open()) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                "failed to create " + file.string(),
            });
        }

        return media::file_sink{std::move(stream)};
    }

    auto file_sink::write(std::uint64_t offset, std::span<const std::byte> bytes)
        -> std::expected<void, rei::error> {
        errno = 0;
        m_file.clear();
        m_file.seekp(static_cast<std::streamoff>(offset));
        m_file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        m_file.flush();
        if (!m_file) {
            return std::unexpected(rei::error{
                {errno != 0 ? errno : EIO, std::generic_category()},
                std::format("failed to write {} bytes at offset {}", bytes.size(), offset),
            });
        }

        return {};
    }
} // namespace rei::media
