#include "rei/ml/backend/metal/shaders.hpp"

#include <algorithm>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/backend/metal/texts.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend::metal {
    auto text_of(std::string_view kernel, std::uint32_t variant)
        -> std::expected<std::reference_wrapper<const gpu::metal::shader_text>, rei::error> {
        const auto name = std::format("{}/{}", kernel, variant);
        const auto found = std::ranges::find(kernels::texts, name, &gpu::metal::shader_text::name);
        if (found == kernels::texts.end()) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                std::format("the kernel {} has no variant {} in Metal's language", kernel, variant),
            });
        }

        return *found;
    }
} // namespace rei::ml::backend::metal
