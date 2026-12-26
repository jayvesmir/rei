#include "rei/ml/backend/open.hpp"

#include <expected>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/metal/engine.hpp"

namespace rei::ml::backend {
    auto open(const ml::engine_options& options) -> std::expected<backend::engine, rei::error> {
        return gpu::metal::device::make().and_then(
            [&](const gpu::metal::device& device) -> std::expected<backend::engine, rei::error> {
                return ml::metal::engine::make(device, {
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
