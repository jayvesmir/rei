#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/metal/rules.hpp"
#include "rei/ml/tests/devices.hpp"

namespace rei::ml::tests {
    struct noted_dispatch {
        std::string kernel;
        std::uint32_t variant;
        std::vector<backend::constant> constants;
        std::vector<std::uint32_t> pushed;
        std::array<std::uint32_t, 3> groups;
    };

    class noting_target {
      private:
        std::uintptr_t m_lent{};
        std::vector<tests::noted_dispatch> m_noted{};

      public:
        [[nodiscard]] auto lend(std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error> {
            m_lent++;
            return backend::lent_memory{.memory = {.handle = m_lent, .size = bytes}};
        }

        auto run(const backend::dispatch& dispatch) -> backend::recorded {
            const auto& [kernel, variant, constants, lanes] = dispatch.program;
            auto words = std::vector<std::uint32_t>(dispatch.pushed.size() / sizeof(std::uint32_t));
            std::memcpy(words.data(), dispatch.pushed.data(), dispatch.pushed.size());
            m_noted.push_back({
                .kernel = std::string{kernel},
                .variant = variant,
                .constants = {constants.begin(), constants.end()},
                .pushed = std::move(words),
                .groups = dispatch.groups,
            });

            return {};
        }

        auto wait_for_writes() -> void {}

        [[nodiscard]] auto noted() const noexcept -> std::span<const tests::noted_dispatch> {
            return m_noted;
        }
    };

    inline auto m4_with_matrices() -> backend::facts {
        auto facts = tests::m4();
        facts.rules = backend::metal::rules;
        for (const auto& tiling : facts.rules.products) {
            backend::metal::add_matrices_of(tiling, facts);
        }

        return facts;
    }
} // namespace rei::ml::tests
