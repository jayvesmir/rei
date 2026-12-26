#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "rei/ml/array.hpp"

namespace rei::ml::tests {
    struct convolved_extents {
        std::array<std::uint64_t, 4> small;
        std::array<std::uint64_t, 4> weight;
        std::array<std::uint64_t, 4> large;
    };

    template <typename CallType>
    auto for_each_product(const tests::convolved_extents& given, const ml::convolution_options& options,
                          const CallType& call) -> void {
        const auto [pictures, small_channels, small_rows, small_columns] = given.small;
        const auto [outputs, inputs, rows, columns] = given.weight;
        const auto [same_pictures, large_channels, large_rows, large_columns] = given.large;
        for (auto i = 0uz; i < outputs * inputs * rows * columns; i++) {
            const auto output = i / columns / rows / inputs;
            const auto input = (i / columns / rows % inputs) + (output / (outputs / options.groups) * inputs);
            const auto down = (i / columns % rows * options.dilation[0]) - options.padding[0];
            const auto across = (i % columns * options.dilation[1]) - options.padding[1];
            for (auto line = 0uz; line < pictures * small_rows; line++) {
                const auto picture = line / small_rows;
                const auto row = line % small_rows;
                const auto large_row = (row * options.stride[0]) + down;
                if (large_row >= large_rows) {
                    continue;
                }

                const auto in_small = (((picture * small_channels) + output) * small_rows) + row;
                const auto in_large = (((picture * large_channels) + input) * large_rows) + large_row;
                for (auto j = 0uz; j < small_columns; j++) {
                    const auto large_column = (j * options.stride[1]) + across;
                    if (large_column < large_columns) {
                        call((in_small * small_columns) + j, i, (in_large * large_columns) + large_column);
                    }
                }
            }
        }
    }
} // namespace rei::ml::tests
