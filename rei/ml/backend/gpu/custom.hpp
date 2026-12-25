#pragma once

#include <functional>
#include <span>

#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"

namespace rei::ml::backend {
    using shader_runner =
        std::function<auto(std::span<const backend::bound_memory> arrays)->backend::recorded>;

    auto record(backend::recorder& recorder, const nodes::kernel& node,
                std::span<const backend::tensor> inputs, std::span<const backend::tensor> results,
                const backend::shader_runner& run) -> backend::recorded;
} // namespace rei::ml::backend
