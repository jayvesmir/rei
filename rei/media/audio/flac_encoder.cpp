#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "rei/media/audio/flac_detail.hpp"

namespace rei::media {
    namespace {
        constexpr auto md5_sines = std::to_array<std::uint32_t>({
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
        });

        constexpr auto md5_rotations = std::to_array<std::array<std::int32_t, 4>>({
            {7, 12, 17, 22},
            {5, 9, 14, 20},
            {4, 11, 16, 23},
            {6, 10, 15, 21},
        });
    } // namespace

    auto detail::md5::_block(std::span<const std::byte, 64> block) noexcept -> void {
        auto words = std::array<std::uint32_t, 16>{};
        for (auto i = 0uz; i < words.size(); i++) {
            for (auto j = 4uz; j > 0; j--) {
                words[i] = (words[i] << 8) | std::to_integer<std::uint32_t>(block[(i * 4) + j - 1]);
            }
        }

        auto held = m_state;
        for (auto i = 0uz; i < 64; i++) {
            const auto round = i / 16;
            auto mixed = std::uint32_t{};
            auto word = std::size_t{};
            if (round == 0) {
                mixed = (held[1] & held[2]) | (~held[1] & held[3]);
                word = i;
            } else if (round == 1) {
                mixed = (held[3] & held[1]) | (~held[3] & held[2]);
                word = ((5 * i) + 1) % 16;
            } else if (round == 2) {
                mixed = held[1] ^ held[2] ^ held[3];
                word = ((3 * i) + 5) % 16;
            } else {
                mixed = held[2] ^ (held[1] | ~held[3]);
                word = (7 * i) % 16;
            }

            const auto rotated =
                std::rotl(held[0] + mixed + md5_sines[i] + words[word], md5_rotations[round][i % 4]);
            held = {held[3], held[1] + rotated, held[1], held[2]};
        }

        for (auto i = 0uz; i < m_state.size(); i++) {
            m_state[i] += held[i];
        }
    }

    auto detail::md5::update(std::span<const std::byte> bytes) noexcept -> void {
        m_length += bytes.size();
        if (m_held > 0) {
            const auto taken = std::min(bytes.size(), m_pending.size() - m_held);
            std::ranges::copy(bytes.first(taken), m_pending.begin() + static_cast<std::ptrdiff_t>(m_held));
            m_held += taken;
            bytes = bytes.subspan(taken);
            if (m_held < m_pending.size()) {
                return;
            }

            _block(m_pending);
            m_held = 0;
        }
        while (bytes.size() >= 64) {
            _block(bytes.first<64>());
            bytes = bytes.subspan(64);
        }

        std::ranges::copy(bytes, m_pending.begin());
        m_held = bytes.size();
    }

    auto detail::md5::finish() noexcept -> std::array<std::byte, 16> {
        const auto bits = m_length * 8;
        auto tail = std::array<std::byte, 72>{std::byte{0x80}};
        const auto padding = ((m_held < 56 ? 56 : 120) - m_held);
        for (auto i = 0uz; i < 8; i++) {
            tail[padding + i] = static_cast<std::byte>((bits >> (8 * i)) & 0xff);
        }

        update(std::span{tail}.first(padding + 8));
        auto digest = std::array<std::byte, 16>{};
        for (auto i = 0uz; i < digest.size(); i++) {
            digest[i] = static_cast<std::byte>((m_state[i / 4] >> (8 * (i % 4))) & 0xff);
        }

        return digest;
    }

    auto detail::hash_flac_samples(detail::md5& hash, std::span<const std::int64_t> samples,
                                   std::uint32_t block, std::uint32_t channels, std::uint8_t depth,
                                   std::vector<std::byte>& scratch) -> void {
        const auto width = (depth + 7uz) / 8;
        scratch.resize(std::size_t{block} * channels * width);
        auto offset = 0uz;
        for (auto i = 0uz; i < block; i++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto value = static_cast<std::uint64_t>(samples[(channel * block) + i]);
                for (auto byte = 0uz; byte < width; byte++) {
                    scratch[offset] = static_cast<std::byte>((value >> (8 * byte)) & 0xff);
                    offset++;
                }
            }
        }

        hash.update(scratch);
    }
} // namespace rei::media
