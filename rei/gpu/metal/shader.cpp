#include "rei/gpu/metal/shader.hpp"

#include <format>
#include <ranges>
#include <span>
#include <string>

#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    auto specialized(const metal::shader_text& shader, std::span<const metal::specialization> constants)
        -> metal::compute_pipeline_options {
        auto options = metal::compute_pipeline_options{
            .text = std::string{shader.text},
            .function = std::string{shader.function},
            .name = std::string{shader.name},
        };
        for (const auto& [axis, threads] : std::views::zip(shader.group, options.threads)) {
            threads = axis.threads;
        }

        for (const auto& [id, bits] : constants) {
            options.macros.push_back({.name = std::format("REI_{}", id), .value = std::format("{}u", bits)});
            for (const auto& [axis, threads] : std::views::zip(shader.group, options.threads)) {
                if (axis.constant == id) {
                    threads = bits;
                }
            }
        }

        return options;
    }
} // namespace rei::gpu::metal
