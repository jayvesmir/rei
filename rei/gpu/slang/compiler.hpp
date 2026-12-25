#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "rei/core/error.hpp"

namespace rei::gpu::slang {
    struct error_codes {
        std::error_code not_found;
        std::error_code failed;
        std::error_code invalid_argument;
    };

    struct compiler_options {
        std::filesystem::path library;
        std::vector<std::filesystem::path> search_paths;
        slang::error_codes codes;
    };

    enum class format : std::uint8_t {
        spirv,
        spirv_with_lines,
        metal,
    };

    struct shader_source {
        std::span<const std::byte> text;
        std::filesystem::path file{};
        std::span<const std::string_view> entry_points{};
    };

    enum class parameter_kind : std::uint8_t {
        binding,
        push_constants,
        other,
    };

    struct parameter {
        std::string name;
        slang::parameter_kind kind;
        std::uint32_t space;
        std::uint32_t index;
        std::uint32_t count;
    };

    struct translation {
        std::string code;
        std::vector<slang::parameter> parameters;
        std::array<std::uint32_t, 3> threads;
    };

    class compiler {
      private:
        struct state;

        std::shared_ptr<compiler::state> m_state;

      public:
        explicit compiler(slang::compiler_options options);

        [[nodiscard]] auto version() const -> std::expected<std::string, rei::error>;
        [[nodiscard]] auto compile(slang::format format, const slang::shader_source& source) const
            -> std::expected<std::string, rei::error>;
        [[nodiscard]] auto translate(slang::format format, const slang::shader_source& source) const
            -> std::expected<slang::translation, rei::error>;
    };
} // namespace rei::gpu::slang
