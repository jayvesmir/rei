#include "rei/ml/backend/gpu/dispatch.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <format>
#include <iterator>
#include <string>

namespace rei::ml::backend {
    auto write_key(const backend::program& program, std::string& key) -> void {
        const auto add = [&](std::uint32_t word) -> void {
            const auto bytes = std::bit_cast<std::array<char, sizeof(word)>>(word);
            key.append(bytes.data(), bytes.size());
        };

        key.assign(program.kernel);
        key.push_back('\0');
        add(program.variant);
        for (const auto& constant : program.constants) {
            add(constant.id);
            add(constant.bits);
        }
        if (program.lanes) {
            add(*program.lanes);
        }
    }

    auto name_of(const backend::program& program) -> std::string {
        auto name = std::format("{} {}", program.kernel, program.variant);
        for (const auto& [number, bits] : program.constants) {
            std::format_to(std::back_inserter(name), " {}={}", number, bits);
        }
        if (program.lanes) {
            std::format_to(std::back_inserter(name), " lanes={}", *program.lanes);
        }

        return name;
    }
} // namespace rei::ml::backend
