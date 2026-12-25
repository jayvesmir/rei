#include "rei/ml/vk/detail/shaders.hpp"

#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::vk::detail {
    auto module_of(std::string_view kernel, std::uint32_t variant)
        -> std::expected<std::span<const std::uint32_t>, rei::error> {
        const auto modules = detail::modules_of(kernel);
        if (variant >= modules.size()) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                modules.empty() ? std::format("there is no kernel {}", kernel)
                                : std::format("the kernel {} has no variant {}", kernel, variant),
            });
        }

        return modules[variant];
    }
} // namespace rei::ml::vk::detail
