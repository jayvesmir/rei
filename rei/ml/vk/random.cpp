#include <expected>
#include <span>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    auto choose([[maybe_unused]] const detail::facts& facts, [[maybe_unused]] const nodes::random& node,
                [[maybe_unused]] const ml::array& array) -> detail::chosen {
        return std::unexpected(rei::error{ml::error_code::no_kernel, "it has no kernel"});
    }

    auto record([[maybe_unused]] detail::recorder& recorder, [[maybe_unused]] const nodes::random& node,
                [[maybe_unused]] const detail::choice& choice,
                [[maybe_unused]] std::span<const detail::tensor> inputs,
                [[maybe_unused]] const detail::tensor& result) -> detail::recorded {
        return std::unexpected(rei::error{ml::error_code::no_kernel, "it has no kernel"});
    }
} // namespace rei::ml::vk::detail
