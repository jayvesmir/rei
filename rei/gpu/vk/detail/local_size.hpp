#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#include "spirv_reflect/spirv_reflect.h"

namespace rei::gpu::vk::detail {
    [[nodiscard]] inline auto local_size_of(const SpvReflectShaderModule& module,
                                            const SpvReflectEntryPoint& entry)
        -> std::array<std::uint32_t, 3> {
        constexpr auto header_words = std::size_t{5};

        auto size = std::array{entry.local_size.x, entry.local_size.y, entry.local_size.z};
        const auto constants = std::span{module.spec_constants, module.spec_constant_count};
        const auto words =
            std::span{spvReflectGetCode(&module), spvReflectGetCodeSize(&module) / sizeof(std::uint32_t)};
        for (auto i = header_words; i < words.size(); i += words[i] >> 16) {
            if ((words[i] & 0xFFFFU) != SpvOpExecutionModeId || words[i + 1] != entry.id ||
                words[i + 2] != SpvExecutionModeLocalSizeId) {
                continue;
            }

            for (auto axis = 0uz; axis < size.size(); axis++) {
                const auto constant = std::ranges::find(constants, words[i + 3 + axis],
                                                        &SpvReflectSpecializationConstant::spirv_id);
                if (constant != constants.end()) {
                    std::memcpy(&size[axis], constant->default_value, sizeof(std::uint32_t));
                }
            }
        }

        return size;
    }
} // namespace rei::gpu::vk::detail
