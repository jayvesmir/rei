#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ranges>
#include <span>
#include <unordered_map>

#include "spirv_reflect/spirv_reflect.h"

namespace rei::gpu::vk::detail {
    [[nodiscard]] inline auto shared_memory_of(const SpvReflectShaderModule& module,
                                               const SpvReflectEntryPoint& entry) -> std::uint64_t {
        constexpr auto header_words = std::size_t{5};
        constexpr auto first_with_whole_interfaces = 0x00010400U;

        const auto words =
            std::span{spvReflectGetCode(&module), spvReflectGetCodeSize(&module) / sizeof(std::uint32_t)};
        const auto shares_all = words[1] < first_with_whole_interfaces && module.entry_point_count == 1;

        auto known = std::unordered_map<std::uint32_t, std::uint64_t>{};
        auto listed = std::span<const std::uint32_t>{};
        auto total = std::uint64_t{};
        for (auto i = header_words; i < words.size(); i += words[i] >> 16U) {
            const auto given = words.subspan(i, words[i] >> 16U);
            switch (words[i] & 0xFFFFU) {
            case SpvOpCapability:
                if (given[1] == SpvCapabilityWorkgroupMemoryExplicitLayoutKHR) {
                    return 0;
                }
                break;
            case SpvOpEntryPoint:
                if (given[2] == entry.id) {
                    listed = given.subspan(4 + (std::strlen(entry.name) / sizeof(std::uint32_t)));
                }
                break;
            case SpvOpTypeBool:
                known[given[1]] = 4;
                break;
            case SpvOpTypeInt:
            case SpvOpTypeFloat:
                known[given[1]] = given[2] / 8;
                break;
            case SpvOpTypeVector:
            case SpvOpTypeMatrix:
                known[given[1]] = known[given[2]] * given[3];
                break;
            case SpvOpTypeArray:
                known[given[1]] = known[given[2]] * known[given[3]];
                break;
            case SpvOpTypeStruct:
                for (const auto member : given | std::views::drop(2)) {
                    known[given[1]] += known[member];
                }
                break;
            case SpvOpTypePointer:
                known[given[1]] = given[2] == SpvStorageClassPhysicalStorageBuffer ? 8 : known[given[3]];
                break;
            case SpvOpConstant:
            case SpvOpSpecConstant:
                known[given[2]] = given[3];
                break;
            case SpvOpVariable:
                if (given[3] == SpvStorageClassWorkgroup &&
                    (shares_all || std::ranges::contains(listed, given[2]))) {
                    total += known[given[1]];
                }
                break;
            case SpvOpFunction:
                return total;
            default:
                break;
            }
        }

        return total;
    }
} // namespace rei::gpu::vk::detail
