#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
    enum class way : std::int32_t { back = -1, none, up };

    struct scaling {
        std::vector<backend::tensor> exponents{};
        std::uint32_t top{};
        backend::way way{backend::way::up};
        bool hides_nan{false};
    };

    auto largest_exponents(backend::recorder& recorder, std::span<const backend::tensor> sources)
        -> std::expected<std::vector<backend::tensor>, rei::error>;
    auto convert(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result,
                 const backend::scaling& scaling) -> backend::recorded;
    auto converted(backend::recorder& recorder, const backend::tensor& source, ml::dtype dtype,
                   const backend::scaling& scaling = {}) -> std::expected<backend::tensor, rei::error>;
} // namespace rei::ml::backend
