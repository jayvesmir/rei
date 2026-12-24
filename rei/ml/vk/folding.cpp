#include <optional>

#include "rei/ml/array.hpp"
#include "rei/ml/vk/detail/folding.hpp"

namespace rei::ml::vk::detail {
    auto fold([[maybe_unused]] const ml::array& last, [[maybe_unused]] const detail::is_private& is_private)
        -> std::optional<detail::folded> {
        return std::nullopt;
    }
} // namespace rei::ml::vk::detail
