#include "rei/ml/backend/gpu/steps.hpp"

#include <utility>
#include <variant>

#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/chain.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"

namespace rei::ml::backend {
    auto choose(const backend::facts& facts, const ml::array& array) -> backend::chosen {
        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> backend::chosen {
                if constexpr (requires { backend::choose(facts, node, array); }) {
                    return backend::choose(facts, node, array);
                } else {
                    std::unreachable();
                }
            },
            ml::detail::operation::of(array).node());
    }

    auto record(backend::recorder& recorder, const backend::work& work) -> backend::recorded {
        const auto& [array, source, choice, reads, results, tail, chain, sum, group] = work;
        const auto& result = results.front();
        if (tail) {
            return backend::record(recorder, std::get<nodes::convolve>(source.get()), choice, reads, *tail,
                                   result);
        }
        if (!chain.empty()) {
            const auto* const reduce = std::get_if<nodes::reduce>(&source.get());
            return reduce == nullptr ? backend::record(recorder, chain, reads, result)
                                     : backend::record(recorder, chain, *reduce, choice, reads, result);
        }

        return std::visit(
            [&]<typename NodeType>(const NodeType& node) -> backend::recorded {
                if constexpr (requires { backend::record(recorder, node, choice, reads, result); }) {
                    return backend::record(recorder, node, choice, reads, result);
                } else {
                    std::unreachable();
                }
            },
            source.get());
    }
} // namespace rei::ml::backend
