#pragma once

#include <array>
#include <bit>
#include <cstdint>

#include "rei/ml/dtype.hpp"

namespace rei::ml::detail {
    // Threefry 2x32 with 20 rounds, by J. K. Salmon, M. A. Moraes, R. O. Dror and D. E. Shaw ("Parallel
    // random numbers: as easy as 1, 2, 3", 2011), adapted from Random123's threefry2x32
    // (https://github.com/DEShawResearch/random123, Copyright 2010-2011, D. E. Shaw Research,
    // 3-clause BSD license).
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

    constexpr auto random_digits_of(ml::dtype dtype) noexcept -> std::uint32_t {
        switch (dtype) {
        case ml::dtype::float16:
            return 11;
        case ml::dtype::bfloat16:
            return 8;
        default:
            return 24;
        }
    }
} // namespace rei::ml::detail
