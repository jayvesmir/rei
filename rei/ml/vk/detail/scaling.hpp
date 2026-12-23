#pragma once

#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    auto add_up(detail::recorder& recorder, const detail::tensor& parts, detail::tensor result)
        -> detail::recorded;
} // namespace rei::ml::vk::detail
