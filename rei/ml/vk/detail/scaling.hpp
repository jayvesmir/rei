#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    struct scaling {
        std::vector<detail::tensor> exponents{};
        std::uint32_t top{};
        bool back{false};
    };

    auto add_up(detail::recorder& recorder, const detail::tensor& parts, detail::tensor result)
        -> detail::recorded;
    auto largest_exponent(detail::recorder& recorder, const detail::tensor& source)
        -> std::expected<detail::tensor, rei::error>;
    auto convert(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result,
                 const detail::scaling& scaling) -> detail::recorded;
} // namespace rei::ml::vk::detail
