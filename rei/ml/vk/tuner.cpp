#include <expected>
#include <initializer_list>
#include <span>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk {
    auto tune(const gpu::vk::device& device, std::initializer_list<ml::array> arrays,
              const vk::tune_options& options) -> std::expected<vk::tuning_report, rei::error> {
        return vk::tune(device, std::span{arrays.begin(), arrays.size()}, options);
    }

    auto tune([[maybe_unused]] const gpu::vk::device& device,
              [[maybe_unused]] std::span<const ml::array> arrays,
              [[maybe_unused]] const vk::tune_options& options)
        -> std::expected<vk::tuning_report, rei::error> {
        return std::unexpected(rei::error{ml::error_code::no_kernel, "the tuner is not built yet"});
    }
} // namespace rei::ml::vk
