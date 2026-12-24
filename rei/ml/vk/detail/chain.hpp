#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "rei/ml/vk/detail/kernels.hpp"

namespace rei::ml::vk::detail {
    struct plan;

    struct link {
        std::size_t step;
        std::uint32_t word;
    };

    using chain = std::vector<detail::link>;

    auto join_chains(detail::plan& plan) -> void;

    auto record(detail::recorder& recorder, const detail::chain& chain,
                std::span<const detail::tensor> inputs, const detail::tensor& result) -> detail::recorded;
} // namespace rei::ml::vk::detail
