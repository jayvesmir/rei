#include "rei/ml/backend/open.hpp"

#include <expected>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/instance.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/vk/engine.hpp"

namespace rei::ml::backend {
    auto open(const ml::engine_options& options) -> std::expected<backend::engine, rei::error> {
        return gpu::vk::instance::make()
            .and_then([](const gpu::vk::instance& instance) -> std::expected<gpu::vk::device, rei::error> {
                return gpu::vk::device::make(instance,
                                             {.prefer = ml::vk::engine::features(), .compute = true});
            })
            .and_then([&](const gpu::vk::device& device) -> std::expected<backend::engine, rei::error> {
                return ml::vk::engine::make(device, {
                                                        .narrow_float64 = options.narrow_float64,
                                                        .fuse = options.fuse,
                                                        .prefer = options.prefer,
                                                        .memory_limit = options.memory_limit,
                                                        .overwrite_freed = options.overwrite_freed,
                                                        .name = options.name,
                                                    });
            });
    }
} // namespace rei::ml::backend
