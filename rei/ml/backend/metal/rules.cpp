#include <cstdint>
#include <future>
#include <limits>
#include <ranges>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/pipeline.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels/take_slope.hpp"
#include "rei/ml/backend/gpu/rules.hpp"
#include "rei/ml/backend/metal/device.hpp"
#include "rei/ml/backend/metal/rules.hpp"
#include "rei/ml/backend/metal/shaders.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::metal {
    namespace {
        constexpr auto widest_alignment = std::uint64_t{16};
        constexpr auto dtypes = backend::dtype_set{
            ml::dtype::boolean, ml::dtype::int8,      ml::dtype::uint8, ml::dtype::int16,
            ml::dtype::uint16,  ml::dtype::float16,   ml::dtype::int32, ml::dtype::uint32,
            ml::dtype::float32, ml::dtype::complex64, ml::dtype::int64, ml::dtype::uint64,
        };

        auto runs(const gpu::metal::device& device, std::string_view kernel, std::uint32_t variant) -> bool {
            return metal::text_of(kernel, variant)
                .and_then([&](const gpu::metal::shader_text& text) -> auto {
                    return gpu::metal::compute_pipeline::make(device, gpu::metal::specialized(text, {}));
                })
                .has_value();
        }
    } // namespace

    auto facts_of(const gpu::metal::device& device) -> backend::facts {
        const auto& limits = device.limits();
        const auto most_groups = std::numeric_limits<std::uint32_t>::max() / limits.threads_of_a_group;
        auto facts = backend::facts{
            .stored = dtypes,
            .computed = dtypes,
            .lanes = {.min = limits.lanes, .max = limits.lanes},
            .offset_alignment = widest_alignment,
            .shared_memory = limits.shared_memory,
            .threads_of_a_group = limits.threads_of_a_group,
            .subgroups_of_a_group = limits.threads_of_a_group / limits.lanes,
            .most_groups = {most_groups, most_groups, most_groups},
            .rules = metal::rules,
        };

        const auto asked = [&](std::string_view kernel, std::uint32_t variant) -> std::future<bool> {
            return std::async(std::launch::async | std::launch::deferred,
                              [&device, kernel, variant] -> bool { return runs(device, kernel, variant); });
        };
        auto sums = asked("take_slope", std::to_underlying(kernels::take_slope::variant::float32));
        auto tiles = metal::rules.products |
                     std::views::transform([&](const backend::product_tiling& tiling) -> auto {
                         return asked("matrices", tiling.variant);
                     }) |
                     std::ranges::to<std::vector>();

        facts.adds_float32 = sums.get();
        for (const auto& [tiling, answer] : std::views::zip(metal::rules.products, tiles)) {
            if (answer.get() && limits.lanes == tiling.lanes) {
                metal::add_matrices_of(tiling, facts);
            }
        }

        return facts;
    }
} // namespace rei::ml::backend::metal
