#pragma once

#include <array>
#include <bit>
#include <cstdint>

namespace rei::ml::detail {
    constexpr auto threefry(std::array<std::uint32_t, 2> counter, std::array<std::uint32_t, 2> key) noexcept
        -> std::array<std::uint32_t, 2> {
        constexpr auto rounds = 20U;
        constexpr auto rounds_between_keys = 4U;
        constexpr auto parity = std::uint32_t{0x1BD11BDA};
        constexpr auto rotations = std::array{13, 15, 26, 6, 17, 29, 16, 24};

        const auto keys = std::array{key[0], key[1], parity ^ key[0] ^ key[1]};
        auto left = counter[0] + keys[0];
        auto right = counter[1] + keys[1];
        for (auto round = 0U; round < rounds; round++) {
            left += right;
            right = std::rotl(right, rotations[round % rotations.size()]) ^ left;
            if ((round + 1) % rounds_between_keys == 0) {
                const auto turn = (round + 1) / rounds_between_keys;
                left += keys[turn % keys.size()];
                right += keys[(turn + 1) % keys.size()] + turn;
            }
        }

        return {left, right};
    }
} // namespace rei::ml::detail
