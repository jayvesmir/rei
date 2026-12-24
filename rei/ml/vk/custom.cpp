#include <expected>
#include <span>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    auto choose([[maybe_unused]] const detail::facts& facts, [[maybe_unused]] const nodes::kernel& node,
                [[maybe_unused]] const ml::array& array) -> detail::chosen {
        return detail::choice{};
    }

    auto record([[maybe_unused]] detail::recorder& recorder, [[maybe_unused]] const nodes::kernel& node,
                [[maybe_unused]] std::span<const detail::tensor> inputs,
                [[maybe_unused]] std::span<const detail::tensor> results) -> detail::recorded {
        return std::unexpected(rei::error{ml::error_code::no_kernel, "it is not built yet"});
    }
} // namespace rei::ml::vk::detail
