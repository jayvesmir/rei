#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    enum class way : std::int32_t { back = -1, none, up };

    struct scaling {
        std::vector<detail::tensor> exponents{};
        std::uint32_t top{};
        detail::way way{detail::way::up};
        bool hides_nan{false};
    };

    auto add_up(detail::recorder& recorder, const detail::tensor& parts, detail::tensor result)
        -> detail::recorded;
    auto largest_exponents(detail::recorder& recorder, std::span<const detail::tensor> sources)
        -> std::expected<std::vector<detail::tensor>, rei::error>;
    auto convert(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result,
                 const detail::scaling& scaling) -> detail::recorded;
    auto converted(detail::recorder& recorder, const detail::tensor& source, ml::dtype dtype,
                   const detail::scaling& scaling = {}) -> std::expected<detail::tensor, rei::error>;
} // namespace rei::ml::vk::detail
