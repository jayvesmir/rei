#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::slang {
    class compiler;
} // namespace rei::gpu::slang

namespace rei::gpu::metal {
    struct group_axis {
        std::uint32_t threads;
        std::optional<std::uint32_t> constant{};
    };

    struct shader_text {
        std::string_view name;
        std::string_view text;
        std::string_view function;
        std::array<metal::group_axis, 3> group;
    };

    struct specialization {
        std::uint32_t id;
        std::uint32_t bits;
    };

    [[nodiscard]] auto specialized(const metal::shader_text& shader,
                                   std::span<const metal::specialization> constants)
        -> metal::compute_pipeline_options;

    struct shader_array {
        std::string name;
        std::uint32_t set;
        std::uint32_t binding;
        std::uint32_t buffer;
    };

    struct compiled_shader {
        std::string text;
        std::array<std::uint32_t, 3> threads;
        std::vector<metal::shader_array> arrays;
        std::optional<std::uint32_t> push_constants;
    };

    struct shader_compiler_options {
        std::filesystem::path library{};
        std::vector<std::filesystem::path> search_paths{};
    };

    class shader_compiler {
      private:
        std::shared_ptr<const gpu::slang::compiler> m_slang;

      public:
        explicit shader_compiler(metal::shader_compiler_options options = {});

        [[nodiscard]] auto compile(std::string_view source, std::string_view entry_point = {}) const
            -> std::expected<metal::compiled_shader, rei::error>;
    };
} // namespace rei::gpu::metal
