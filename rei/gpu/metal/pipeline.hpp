#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/device.hpp"

namespace rei::gpu::metal {
    struct macro {
        std::string name;
        std::string value;
    };

    struct compute_pipeline_options {
        std::string text;
        std::string function{};
        std::vector<metal::macro> macros{};
        std::array<std::uint32_t, 3> threads{1, 1, 1};
        std::string name{};
    };

    struct shader_binding {
        std::uint32_t index;
        std::uint64_t size;
        std::uint64_t alignment;
        bool writable;
        std::string name;
    };

    class compute_pipeline {
      private:
        friend class commands;

        struct state;

        std::shared_ptr<const compute_pipeline::state> m_state;

        explicit compute_pipeline(std::shared_ptr<const compute_pipeline::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(const metal::device& device,
                                       const metal::compute_pipeline_options& options)
            -> std::expected<metal::compute_pipeline, rei::error>;

        [[nodiscard]] auto lanes() const noexcept -> std::uint32_t;
        [[nodiscard]] auto shared_memory() const noexcept -> std::uint64_t;
        [[nodiscard]] auto bindings() const noexcept -> std::span<const metal::shader_binding>;
        [[nodiscard]] auto handle() const noexcept -> void*;
    };
} // namespace rei::gpu::metal
