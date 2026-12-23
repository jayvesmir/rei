#include <expected>
#include <format>
#include <span>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/recorder.hpp"

namespace rei::ml::vk::detail {
    auto choose([[maybe_unused]] const detail::facts& facts, [[maybe_unused]] const nodes::resize& node,
                const ml::array& array) -> detail::chosen {
        return std::unexpected(rei::error{
            ml::error_code::no_kernel,
            std::format("no kernel computes it in {}", array.dtype()),
        });
    }

    auto record([[maybe_unused]] detail::recorder& recorder, [[maybe_unused]] const nodes::resize& node,
                [[maybe_unused]] const detail::choice& choice,
                [[maybe_unused]] std::span<const detail::tensor> inputs, const detail::tensor& result)
        -> detail::recorded {
        return std::unexpected(rei::error{
            ml::error_code::no_kernel,
            std::format("no kernel computes it in {}", result.dtype),
        });
    }

    auto choose([[maybe_unused]] const detail::facts& facts, [[maybe_unused]] const nodes::sample& node,
                const ml::array& array) -> detail::chosen {
        return std::unexpected(rei::error{
            ml::error_code::no_kernel,
            std::format("no kernel computes it in {}", array.dtype()),
        });
    }

    auto record([[maybe_unused]] detail::recorder& recorder, [[maybe_unused]] const nodes::sample& node,
                [[maybe_unused]] const detail::choice& choice,
                [[maybe_unused]] std::span<const detail::tensor> inputs, const detail::tensor& result)
        -> detail::recorded {
        return std::unexpected(rei::error{
            ml::error_code::no_kernel,
            std::format("no kernel computes it in {}", result.dtype),
        });
    }
} // namespace rei::ml::vk::detail
