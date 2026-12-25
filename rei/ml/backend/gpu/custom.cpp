#include "rei/ml/backend/gpu/custom.hpp"

#include <algorithm>
#include <expected>
#include <format>
#include <functional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/error_code.hpp"

namespace rei::ml::backend {
    auto record(backend::recorder& recorder, const nodes::kernel& node,
                std::span<const backend::tensor> inputs, std::span<const backend::tensor> results,
                const backend::shader_runner& run) -> backend::recorded {
        const auto& groups = node.kernel->groups;
        const auto& most_groups = recorder.facts().most_groups;
        if (!std::ranges::equal(groups, most_groups, std::ranges::less_equal{})) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                std::format("it asks for {} work groups, and the device runs {} at most", groups,
                            most_groups),
            });
        }

        auto packed = std::vector<backend::tensor>{};
        for (const auto& input : inputs) {
            if (backend::contiguous(input) && recorder.bind(input).offset == 0) {
                packed.push_back(input);
                continue;
            }

            auto copy = backend::copied(recorder, input, input.extents);
            if (!copy) {
                return std::unexpected(std::move(copy).error());
            }
            packed.push_back(std::move(*copy));
        }
        for (const auto index : node.zeroed) {
            if (auto cleared = backend::clear(recorder, results[index]); !cleared) {
                return cleared;
            }
        }

        auto bound = std::vector<backend::bound_memory>{};
        for (const auto arrays : {std::span<const backend::tensor>{packed}, results}) {
            bound.append_range(
                arrays | std::views::transform([&](const backend::tensor& array) -> backend::bound_memory {
                    return recorder.bind(array).range;
                }));
        }
        recorder.touch(packed, results);

        return run(bound);
    }
} // namespace rei::ml::backend
