#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"

namespace rei::gpu::tests {
    inline auto loops_to_unroll(std::span<const std::uint32_t> spirv) -> std::size_t {
        constexpr auto header_words = 5uz;
        constexpr auto loop_merge = 246U;
        constexpr auto unroll = 1U;

        auto found = 0uz;
        for (auto i = header_words; i < spirv.size(); i += spirv[i] >> 16U) {
            if ((spirv[i] & 0xFFFFU) == loop_merge && (spirv[i + 3] & unroll) != 0) {
                found++;
            }
        }

        return found;
    }

    inline auto loops_with_a_hint(std::string_view text) -> std::size_t {
        constexpr auto hint = std::string_view{"_Pragma(\"clang loop unroll(full)\")"};

        auto found = 0uz;
        for (auto place = text.find(hint); place != std::string_view::npos;
             place = text.find(hint, place + hint.size())) {
            found++;
        }

        return found;
    }

    inline auto loops_that_end_in_continue(std::string_view text) -> std::size_t {
        auto opened_by = std::vector<std::string_view>{};
        auto before = std::string_view{};
        auto found = 0uz;
        for (const auto part : text | std::views::split('\n')) {
            auto line = std::string_view{part};
            line.remove_prefix(std::min(line.find_first_not_of(' '), line.size()));
            if (line == "{") {
                opened_by.push_back(before);
            } else if (line.starts_with('}') && !opened_by.empty()) {
                const auto opening = opened_by.back();
                const auto is_loop =
                    opening == "do" || opening.starts_with("for (") || opening.starts_with("while (");
                found += is_loop && before == "continue;" ? 1 : 0;
                opened_by.pop_back();
            }
            before = line;
        }

        return found;
    }

    inline auto stays_right(const metal::device& device, const metal::shader_text& shader,
                            std::span<const std::uint32_t> spirv) -> testing::AssertionResult {
        const auto wanted = tests::loops_to_unroll(spirv);
        const auto hints = tests::loops_with_a_hint(shader.text);
        if (hints != wanted) {
            return testing::AssertionFailure()
                   << shader.name << " has " << hints << " loop hints, and its SPIR-V " << wanted
                   << " loops to unroll";
        }
        if (const auto ended = tests::loops_that_end_in_continue(shader.text); ended != 0) {
            return testing::AssertionFailure()
                   << shader.name << " has " << ended
                   << " loops that end in 'continue;', which Metal does not unroll";
        }
        if (const auto made = metal::compute_pipeline::make(device, metal::specialized(shader, {})); !made) {
            return testing::AssertionFailure() << made.error();
        }

        return testing::AssertionSuccess();
    }
} // namespace rei::gpu::tests
