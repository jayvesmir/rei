#pragma once

#include <cstdint>
#include <expected>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/vk/detail/facts.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/detail/scaling.hpp"

namespace rei::ml::vk::detail {
    enum class summing : std::uint8_t { whole, floating };

    struct sums {
        detail::tensor shares;
        detail::tensor totals;
        float unit{1};
        detail::scaling back{};
    };

    [[nodiscard]] auto choose_summing(const detail::facts& facts, std::string_view what, ml::dtype dtype,
                                      std::uint64_t elements, std::uint64_t shares)
        -> std::expected<detail::summing, rei::error>;
    [[nodiscard]] auto path_of(detail::summing summing, ml::dtype dtype) noexcept -> ml::path;
    [[nodiscard]] auto begin_sums(detail::recorder& recorder, detail::summing summing,
                                  const detail::tensor& shares, std::uint64_t most_shares,
                                  const detail::tensor& result) -> std::expected<detail::sums, rei::error>;
    auto end_sums(detail::recorder& recorder, detail::summing summing, const detail::sums& sums,
                  const detail::tensor& result) -> detail::recorded;
} // namespace rei::ml::vk::detail
