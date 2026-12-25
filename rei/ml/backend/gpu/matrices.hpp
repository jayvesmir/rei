#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend {
    struct layers_in_memory {
        std::uint64_t left;
        std::uint64_t right;
        std::uint64_t result;

        auto operator==(const layers_in_memory& other) const noexcept -> bool = default;
    };

    struct product_size {
        backend::layers_in_memory layers;
        std::uint64_t rows;
        std::uint64_t columns;
        std::uint64_t inner;

        auto operator==(const product_size& other) const noexcept -> bool = default;
    };

    enum class dense : std::uint32_t { in_neither, in_columns, in_rows };

    struct strips {
        std::uint32_t lanes;
        std::uint32_t subgroups;
        std::uint32_t split;
        std::uint32_t rows;
        std::uint32_t columns;
        bool packs;
        bool pinned;
    };

    [[nodiscard]] auto turned(backend::tensor stack) -> backend::tensor;
    [[nodiscard]] auto multiplies(const backend::facts& facts, std::uint32_t side, ml::dtype element,
                                  ml::dtype total, ml::dtype result) -> bool;
    [[nodiscard]] auto tiled_candidate(std::string_view kernel, std::uint32_t variant, std::uint32_t lanes)
        -> backend::candidate;
    [[nodiscard]] auto lanes_of(const backend::facts& facts, std::uint32_t wanted, std::uint32_t fewest = 1)
        -> std::vector<std::uint32_t>;
    [[nodiscard]] auto subgroups_within(const backend::facts& facts, std::uint32_t lanes) noexcept
        -> std::uint64_t;
    [[nodiscard]] auto is_one_matrix(const ml::array& stack) -> bool;
    [[nodiscard]] auto choose_for_stacks(const backend::facts& facts, const backend::product_size& size,
                                         bool adds_in_parts) -> backend::choice;
    auto multiply_stacks(backend::recorder& recorder, std::span<const backend::tensor> operands,
                         bool adds_in_parts, const backend::tensor& result) -> backend::recorded;
    [[nodiscard]] auto strips_of(const backend::facts& facts, const backend::product_size& size,
                                 backend::dense right, std::uint64_t bytes_of_a_sum) -> backend::strips;
} // namespace rei::ml::backend
