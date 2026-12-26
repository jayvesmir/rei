#pragma once

#include <cstdint>
#include <expected>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    enum class summing : std::uint8_t { whole, floating };

    struct sums {
        backend::tensor shares;
        backend::tensor totals;
        float unit{1};
        backend::scaling back{};
    };

    [[nodiscard]] auto choose_summing(const backend::facts& facts, std::string_view what, ml::dtype dtype,
                                      std::uint64_t elements, std::uint64_t shares)
        -> std::expected<backend::summing, rei::error>;
    [[nodiscard]] auto path_of(backend::summing summing, ml::dtype dtype) noexcept -> ml::path;
    [[nodiscard]] auto begin_sums(backend::recorder& recorder, backend::summing summing,
                                  const backend::tensor& shares, std::uint64_t most_shares,
                                  const backend::tensor& result) -> std::expected<backend::sums, rei::error>;
    auto end_sums(backend::recorder& recorder, backend::summing summing, const backend::sums& sums,
                  const backend::tensor& result) -> backend::recorded;
} // namespace rei::ml::backend
