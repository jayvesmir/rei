#include "rei/ml/backend/open.hpp"

#include <expected>

#include "rei/core/error.hpp"
#include "rei/ml/cpu/engine.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    auto open(const ml::engine_options& options) -> std::expected<backend::engine, rei::error> {
        return ml::cpu::engine::make({
            .fuse = options.fuse,
            .prefer = options.prefer,
            .memory_limit = options.memory_limit,
            .overwrite_freed = options.overwrite_freed,
        });
    }
} // namespace rei::ml::backend
