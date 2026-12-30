#include "rei/ml/backend/open.hpp"

#include <expected>
#include <format>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/instance.hpp"
#include "rei/ml/backend/engines.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/vk/engine.hpp"

namespace rei::ml::backend {
    auto open_gpu(const ml::engine_options& options) -> std::expected<backend::engines, rei::error> {
        return gpu::vk::instance::make()
            .and_then([](const gpu::vk::instance& instance) -> std::expected<gpu::vk::device, rei::error> {
                return gpu::vk::device::make(instance, ml::vk::engine::device_options());
            })
            .and_then([&](const gpu::vk::device& device) -> std::expected<ml::vk::engine, rei::error> {
                return ml::vk::engine::make(device, {
                                                        .narrow_float64 = options.narrow_float64,
                                                        .fuse = options.fuse,
                                                        .prefer = options.prefer,
                                                        .memory_limit = options.memory_limit,
                                                        .overwrite_freed = options.overwrite_freed,
                                                        .name = options.name,
                                                    });
            })
            .transform(&backend::held<ml::vk::engine>)
            .transform_error([](const rei::error& error) -> rei::error {
                if (error.code() != gpu::vk::error_code::loader_not_found &&
                    error.code() != gpu::vk::error_code::no_suitable_device) {
                    return error;
                }

                return rei::error{
                    error.code(),
                    std::format("{}; ml::engine::make({{.kind = ml::engine_kind::cpu}}) needs no Vulkan",
                                error.detail()),
                    error.location(),
                };
            });
    }
} // namespace rei::ml::backend
