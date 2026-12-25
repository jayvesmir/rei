#pragma once

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"

namespace rei::ml::backend {
    [[nodiscard]] auto choose(const backend::facts& facts, const ml::array& array) -> backend::chosen;
    auto record(backend::recorder& recorder, const backend::work& work) -> backend::recorded;
} // namespace rei::ml::backend
