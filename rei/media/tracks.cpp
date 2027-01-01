#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "rei/core/detail/enum_text.hpp"
#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/bytes.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto nanoseconds_per_second = std::uint64_t{1'000'000'000};
        constexpr auto most_held = std::size_t{64} << 20;
        constexpr auto tolerances_per_second = 50;
        constexpr auto head_length = 64uz;
        constexpr auto tag_header_length = 10uz;
        constexpr auto most_tags = 16uz;

        auto close_file(std::intptr_t file) noexcept -> void {
#if defined(_WIN32)
            CloseHandle(reinterpret_cast<HANDLE>(file));
#else
            ::close(static_cast<std::int32_t>(file));
#endif
        }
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

        auto quotient = low / divisor;
        auto remainder = low % divisor;
        if (high != 0) {
            quotient = 0;
            remainder = high;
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

    file_source::file_source(std::intptr_t file, std::uint64_t size) noexcept : m_data(file), m_size(size) {}

    file_source::file_source(std::vector<std::byte> bytes) noexcept
        : m_data(std::move(bytes)), m_size(std::get<std::vector<std::byte>>(m_data).size()) {}

    file_source::file_source(file_source&& other) noexcept
        : m_data(std::exchange(other.m_data, std::vector<std::byte>{})),
          m_size(std::exchange(other.m_size, 0)) {}

    auto file_source::operator=(file_source&& other) noexcept -> file_source& {
        std::swap(m_data, other.m_data);
        std::swap(m_size, other.m_size);
        return *this;
    }

    file_source::~file_source() {
        if (std::holds_alternative<std::intptr_t>(m_data)) {
            close_file(std::get<std::intptr_t>(m_data));
        }
    }

    auto file_source::open(const std::filesystem::path& file)
        -> std::expected<media::file_source, rei::error> {
        if (auto status = std::error_code{}; std::filesystem::is_directory(file, status)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::is_a_directory),
                "failed to open " + core::detail::path_text(file),
            });
        }

#if defined(_WIN32)
        auto* const handle =
            CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(GetLastError()), std::system_category()},
                "failed to open " + core::detail::path_text(file),
            });
        }

        auto opened = media::file_source{reinterpret_cast<std::intptr_t>(handle), 0};
        auto size = LARGE_INTEGER{};
        if (GetFileSizeEx(handle, &size) == 0) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(GetLastError()), std::system_category()},
                "failed to find the size of " + core::detail::path_text(file),
            });
        }

        opened.m_size = static_cast<std::uint64_t>(size.QuadPart);
#else
        const auto descriptor = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                "failed to open " + core::detail::path_text(file),
            });
        }

        auto opened = media::file_source{descriptor, 0};
        const auto end = ::lseek(descriptor, 0, SEEK_END);
        if (end == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                "failed to find the size of " + core::detail::path_text(file),
            });
        }

        opened.m_size = static_cast<std::uint64_t>(end);
#endif

        return opened;
    }

    auto file_source::size() const -> std::expected<std::uint64_t, rei::error> {
        return m_size;
    }

    auto file_source::read(std::uint64_t offset, std::span<std::byte> into) const
        -> std::expected<std::size_t, rei::error> {
        if (offset >= m_size) {
            return 0uz;
        }

        const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(into.size(), m_size - offset));
        if (const auto* const bytes = std::get_if<std::vector<std::byte>>(&m_data)) {
            std::ranges::copy(std::span{*bytes}.subspan(static_cast<std::size_t>(offset), count),
                              into.begin());
            return count;
        }

        const auto file = std::get<std::intptr_t>(m_data);
        for (auto rest = into.first(count); !rest.empty();) {
            const auto position = offset + (count - rest.size());
#if defined(_WIN32)
            auto overlapped = OVERLAPPED{};
            overlapped.Offset = static_cast<DWORD>(position);
            overlapped.OffsetHigh = static_cast<DWORD>(position >> 32);
            auto got = DWORD{};
            if (ReadFile(
                    reinterpret_cast<HANDLE>(file), rest.data(),
                    static_cast<DWORD>(std::min<std::size_t>(rest.size(), std::numeric_limits<DWORD>::max())),
                    &got, &overlapped) == 0 &&
                GetLastError() != ERROR_HANDLE_EOF) {
                return std::unexpected(rei::error{
                    {static_cast<std::int32_t>(GetLastError()), std::system_category()},
                    std::format("failed to read {} bytes at offset {}", count, offset),
                });
            }
#else
            const auto got = ::pread(static_cast<std::int32_t>(file), rest.data(), rest.size(),
                                     static_cast<off_t>(position));
            if (got == -1 && errno == EINTR) {
                continue;
            }
            if (got == -1) {
                return std::unexpected(rei::error{
                    {errno, std::generic_category()},
                    std::format("failed to read {} bytes at offset {}", count, offset),
                });
            }
#endif
            if (got == 0) {
                return count - rest.size();
            }

            rest = rest.subspan(static_cast<std::size_t>(got));
        }

        return count;
    }

    file_sink::file_sink(std::intptr_t file) noexcept : m_file(file) {}

    file_sink::file_sink(file_sink&& other) noexcept : m_file(std::exchange(other.m_file, std::nullopt)) {}

    auto file_sink::operator=(file_sink&& other) noexcept -> file_sink& {
        std::swap(m_file, other.m_file);
        return *this;
    }

    file_sink::~file_sink() {
        if (m_file) {
            close_file(*m_file);
        }
    }

    auto file_sink::create(const std::filesystem::path& file) -> std::expected<media::file_sink, rei::error> {
        if (auto status = std::error_code{}; std::filesystem::is_directory(file, status)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::is_a_directory),
                "failed to create " + core::detail::path_text(file),
            });
        }

#if defined(_WIN32)
        auto* const handle = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                         nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(GetLastError()), std::system_category()},
                "failed to create " + core::detail::path_text(file),
            });
        }

        return media::file_sink{reinterpret_cast<std::intptr_t>(handle)};
#else
        const auto descriptor = ::open(file.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                                       S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH);
        if (descriptor == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                "failed to create " + core::detail::path_text(file),
            });
        }

        return media::file_sink{descriptor};
#endif
    }

    auto file_sink::write(std::uint64_t offset, std::span<const std::byte> bytes)
        -> std::expected<void, rei::error> {
        if (!m_file) {
            return {};
        }

        for (auto rest = bytes; !rest.empty();) {
            const auto position = offset + (bytes.size() - rest.size());
#if defined(_WIN32)
            auto overlapped = OVERLAPPED{};
            overlapped.Offset = static_cast<DWORD>(position);
            overlapped.OffsetHigh = static_cast<DWORD>(position >> 32);
            auto written = DWORD{};
            if (WriteFile(
                    reinterpret_cast<HANDLE>(*m_file), rest.data(),
                    static_cast<DWORD>(std::min<std::size_t>(rest.size(), std::numeric_limits<DWORD>::max())),
                    &written, &overlapped) == 0) {
                return std::unexpected(rei::error{
                    {static_cast<std::int32_t>(GetLastError()), std::system_category()},
                    std::format("failed to write {} bytes at offset {}", bytes.size(), offset),
                });
            }
#else
            errno = 0;
            const auto written = ::pwrite(static_cast<std::int32_t>(*m_file), rest.data(), rest.size(),
                                          static_cast<off_t>(position));
            if (written < 1 && errno == EINTR) {
                continue;
            }
            if (written < 1) {
                return std::unexpected(rei::error{
                    {errno != 0 ? errno : EIO, std::generic_category()},
                    std::format("failed to write {} bytes at offset {}", bytes.size(), offset),
                });
            }
#endif

            rest = rest.subspan(static_cast<std::size_t>(written));
        }

        return {};
    }

    auto file_sink::sync() -> std::expected<void, rei::error> {
        if (!m_file) {
            return {};
        }

#if defined(_WIN32)
        if (FlushFileBuffers(reinterpret_cast<HANDLE>(*m_file)) == 0) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(GetLastError()), std::system_category()},
                "failed to sync the file to its storage",
            });
        }
#else
        auto result = std::int32_t{};
        do {
#if defined(__APPLE__)
            result = ::fcntl(static_cast<std::int32_t>(*m_file), F_FULLFSYNC);
#else
            result = ::fdatasync(static_cast<std::int32_t>(*m_file));
#endif
        } while (result == -1 && errno == EINTR);
        if (result == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                "failed to sync the file to its storage",
            });
        }
#endif

        return {};
    }

    auto detail::discarding_sink() noexcept -> media::file_sink {
        return media::file_sink{};
    }

    auto detail::sound_clock::place(const media::audio_stream& stream, media::packet& packet) -> void {
        const auto length = detail::packet_length(stream, packet.data);
        m_placed++;
        if (!length) {
            m_first = m_first.value_or(packet.time);
            m_step.reset();
            m_next.reset();
            return;
        }
        if (m_uneven) {
            m_step.reset();
        }

        const auto jitter =
            std::min<media::ticks>(stream.sound.rate / tolerances_per_second, *length - m_rounding - 1);
        const auto tolerance = std::max(jitter, m_rounding);
        if (m_next && packet.time >= *m_next - tolerance && packet.time <= *m_next + tolerance) {
            packet.time = *m_next;
        } else if (m_first && m_step) {
            const auto past = (packet.time - *m_first) % *m_step;
            const auto behind = past < 0 ? past + *m_step : past;
            if (behind <= m_rounding) {
                packet.time -= behind;
            } else if (*m_step - behind <= m_rounding) {
                packet.time += *m_step - behind;
            }
        }
        if (!m_first) {
            m_first = packet.time;
            m_step = *length > 0 ? length : std::nullopt;
        }

        packet.duration = std::min(packet.duration.value_or(*length), *length);
        m_uneven = length != m_step;
        m_next.reset();
        if (packet.duration == *length) {
            m_next = packet.time + *length;
        }
    }

    auto detail::sound_clock::lose() noexcept -> void {
        m_next.reset();
        m_uneven = false;
    }

    detail::interleaver::interleaver(std::span<const media::track_info> tracks) {
        for (const auto& track : tracks) {
            m_lanes.push_back({
                .base = std::visit([](const auto& stream) -> media::time_base { return stream.time_base; },
                                   track.stream),
                .sound = std::holds_alternative<media::audio_stream>(track.stream),
                .finished = false,
                .waiting = {},
            });
        }
    }

    auto detail::interleaver::check(std::size_t track) const -> std::expected<void, rei::error> {
        if (track >= m_lanes.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("there is no track {}, the file was created with {}", track, m_lanes.size()),
            });
        }
        if (m_lanes[track].finished) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("track {} is finished", track),
            });
        }

        return {};
    }

    auto detail::interleaver::push(const media::packet& packet, std::size_t track) -> void {
        m_held += packet.data.size() + sizeof(media::packet);
        m_lanes[track].waiting.push_back(packet);
    }

    auto detail::interleaver::pop() -> std::optional<std::pair<media::packet, std::size_t>> {
        const auto complete = std::ranges::all_of(m_lanes, [](const interleaver::lane& lane) -> bool {
            return lane.finished || !lane.waiting.empty();
        });
        if (!complete && m_held <= most_held) {
            return std::nullopt;
        }

        auto chosen = std::optional<std::size_t>{};
        auto earliest = std::chrono::nanoseconds{};
        for (auto i = 0uz; i < m_lanes.size(); i++) {
            const auto& lane = m_lanes[i];
            if (lane.waiting.empty()) {
                continue;
            }

            const auto& next = lane.waiting.front();
            const auto time = lane.base.to_duration(next.decode_time.value_or(next.time));
            if (!chosen || time < earliest || (time == earliest && lane.sound && !m_lanes[*chosen].sound)) {
                chosen = i;
                earliest = time;
            }
        }
        if (!chosen) {
            return std::nullopt;
        }

        auto& waiting = m_lanes[*chosen].waiting;
        auto packet = std::move(waiting.front());
        waiting.pop_front();
        m_held -= packet.data.size() + sizeof(media::packet);
        return std::pair{std::move(packet), *chosen};
    }

    auto detail::behind_tags(const media::file_source& source) -> std::expected<std::uint64_t, rei::error> {
        auto offset = std::uint64_t{};
        for (auto i = 0uz; i < most_tags; i++) {
            auto head = std::array<std::byte, tag_header_length>{};
            const auto got = source.read(offset, head);
            if (!got) {
                return std::unexpected(got.error());
            }

            const auto sizes = std::span{head}.subspan(6, 4);
            const auto tagged = *got == head.size() && detail::begins_with(head, "ID3") &&
                                head[3] != std::byte{0xff} &&
                                std::ranges::none_of(sizes, [](std::byte byte) -> bool {
                                    return (byte & std::byte{0x80}) != std::byte{};
                                });
            if (!tagged) {
                break;
            }

            auto length = std::uint64_t{};
            for (const auto byte : sizes) {
                length = (length << 7) | std::to_integer<std::uint64_t>(byte);
            }

            const auto footed = (head[5] & std::byte{0x10}) != std::byte{};
            offset += length + (tag_header_length * (footed ? 2 : 1));
        }

        return offset;
    }

    auto detail::read_head(const media::file_source& source)
        -> std::expected<std::vector<std::byte>, rei::error> {
        const auto offset = detail::behind_tags(source);
        if (!offset) {
            return std::unexpected(offset.error());
        }

        auto head = std::vector<std::byte>(head_length);
        const auto count = source.read(*offset, head);
        if (!count) {
            return std::unexpected(count.error());
        }

        head.resize(*count);
        return head;
    }

    auto detail::no_track(std::string_view kind, std::span<const media::track_info> tracks) -> rei::error {
        return rei::error{
            media::error_code::not_supported,
            tracks.empty() ? std::format("the file has no {} track", kind)
                           : std::format("the file has no {} track among its {}", kind, tracks.size()),
        };
    }

    auto detail::wrong_track(std::string_view kind, std::size_t track,
                             std::span<const media::track_info> tracks) -> rei::error {
        return rei::error{
            media::error_code::invalid_argument,
            track < tracks.size()
                ? std::format("track {} isn't {}", track, kind)
                : std::format("there is no track {}, the file has {}", track, tracks.size()),
        };
    }
} // namespace rei::media

template auto rei::core::detail::enum_text(rei::media::matrix value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::range value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::chroma_siting value) -> std::string;
template auto rei::core::detail::enum_text(rei::media::frame_format value) -> std::string;
