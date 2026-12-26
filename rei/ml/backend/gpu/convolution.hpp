#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/gpu/scaling.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"

namespace rei::ml::backend {
    constexpr auto largest_int = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
    constexpr auto most_products_in_int8 = largest_int / (127 * 127);

    struct axis {
        std::uint32_t stride;
        std::uint32_t padding;
        std::uint32_t dilation;
        std::uint32_t taps;
        std::uint32_t apart;
        std::uint32_t phases;
        std::uint64_t pixels;
    };

    [[nodiscard]] auto axis_of(const nodes::convolve& node, std::size_t place, std::uint64_t taps,
                               std::uint64_t extent) -> backend::axis;
    [[nodiscard]] auto largest_part(std::uint64_t whole, std::uint32_t most) noexcept -> std::uint32_t;
    [[nodiscard]] auto evenly(std::uint64_t whole, std::uint64_t most) noexcept -> std::uint64_t;
    [[nodiscard]] auto packed(backend::recorder& recorder, const backend::tensor& source)
        -> std::expected<backend::tensor, rei::error>;

    template <typename ExtentsType>
    auto extents_of(std::uint64_t channels, const backend::tensor& pictures) -> ExtentsType {
        return {
            .channels = static_cast<std::uint32_t>(channels),
            .height = static_cast<std::uint32_t>(pictures.extents[2]),
            .width = static_cast<std::uint32_t>(pictures.extents[3]),
        };
    }

    auto convolve_plainly(backend::recorder& recorder, const nodes::convolve& node,
                          const backend::choice& choice, std::span<const backend::tensor> inputs,
                          const backend::tail& tail, const backend::tensor& result) -> backend::recorded;
    auto correlate_plainly(backend::recorder& recorder, const nodes::convolve& node,
                           const backend::choice& choice, std::span<const backend::tensor> pictures,
                           const backend::tensor& result) -> backend::recorded;

    [[nodiscard]] auto tiled_candidates(const backend::facts& facts, const nodes::convolve& node,
                                        const ml::array& array) -> std::vector<backend::candidate>;
    [[nodiscard]] auto convolution_tiling_of(const backend::facts& facts, const backend::choice& choice)
        -> const backend::convolution_tiling&;
    [[nodiscard]] auto pays_on_tiles(const backend::convolution_tiling& tiling, const nodes::convolve& node,
                                     const ml::array& array) -> bool;
    auto cut(backend::recorder& recorder, const nodes::convolve& node, backend::tensor weight,
             std::uint64_t side) -> std::expected<backend::tensor, rei::error>;
    auto convolve_in_tiles(backend::recorder& recorder, const nodes::convolve& node,
                           const backend::convolution_tiling& tiling, std::uint32_t lanes,
                           std::span<const backend::tensor> operands, const backend::scaling& scaling,
                           const backend::tail& tail, const backend::tensor& result) -> backend::recorded;

    [[nodiscard]] auto slope_candidates(const backend::facts& facts, const nodes::convolve& node,
                                        const ml::array& array) -> std::vector<backend::candidate>;
    auto correlate_in_tiles(backend::recorder& recorder, const nodes::convolve& node,
                            const backend::slope_tiling& tiling, std::uint32_t lanes,
                            std::span<const backend::tensor> pictures, const backend::scaling& scaling,
                            const backend::tensor& result) -> backend::recorded;
} // namespace rei::ml::backend
