#include <algorithm>
#include <cstdint>
#include <vector>

#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/matrices.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/kernels/copy.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
        return (whole + part - 1) / part;
    }

    auto grid_over(const gpu::vk::device& device, std::uint64_t down, std::uint64_t across) -> detail::grid {
        const auto& most = device.limits().maxComputeWorkGroupCount;
        if (across > most[0] || down > most[1]) {
            return detail::grid_of(down * across, 1);
        }

        const auto row = static_cast<std::uint32_t>(across);
        return {.row = row, .groups = {row, static_cast<std::uint32_t>(down), 1}};
    }

    auto multiplies(const detail::facts& facts, const detail::block& tile, ml::dtype element, ml::dtype total,
                    ml::dtype result) -> bool {
        const auto needed = vk::matrix_features(element);
        const auto has_features =
            needed && std::ranges::all_of(*needed, [&](gpu::vk::feature feature) -> bool {
                return std::ranges::contains(facts.features, feature);
            });
        if (!has_features || !detail::word_variant_of<kernels::copy::variant>(facts, element) ||
            (!facts.subgroups.selectable && facts.subgroups.min != facts.subgroups.max)) {
            return false;
        }

        const auto factor = vk::component(element);
        const auto sum = vk::component(total);
        const auto stored = vk::component(result);
        auto has_product = false;
        auto has_store = false;
        for (const auto& entry : facts.matrices) {
            if (entry.rows != tile.rows || entry.columns != tile.columns ||
                entry.scope != gpu::vk::scope::subgroup) {
                continue;
            }

            has_store = has_store || entry.addend == stored || entry.result == stored;
            has_product =
                has_product || (entry.inner == tile.inner && entry.left == factor && entry.right == factor &&
                                entry.addend == sum && entry.result == sum && !entry.saturating);
        }

        return has_product && has_store;
    }

    auto lanes_of(const detail::facts& facts, std::uint32_t wanted, std::uint32_t fewest)
        -> std::vector<std::uint32_t> {
        const auto& subgroups = facts.subgroups;
        auto lanes = std::vector{std::clamp(wanted, subgroups.min, subgroups.max)};
        for (const auto other : {subgroups.min, subgroups.max}) {
            if (subgroups.selectable && other >= fewest && !std::ranges::contains(lanes, other)) {
                lanes.push_back(other);
            }
        }

        return lanes;
    }
} // namespace rei::ml::vk::detail
