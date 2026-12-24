#include <algorithm>
#include <span>
#include <string>
#include <string_view>

#include "rei/ml/array.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    auto table_of([[maybe_unused]] const vk::tuning& tuning, [[maybe_unused]] std::string_view device)
        -> detail::table {
        return {};
    }

    auto pick(const detail::facts& facts, [[maybe_unused]] const ml::array& array,
              std::span<const detail::candidate> candidates) -> detail::choice {
        if (facts.prefer == vk::preference::speed) {
            return candidates.front().choice;
        }

        const auto wanted = facts.prefer == vk::preference::matrices;
        const auto found = std::ranges::find_if(candidates, [&](const detail::candidate& each) -> bool {
            return (each.choice.path == ml::path::hardware) == wanted;
        });

        return found == candidates.end() ? candidates.front().choice : found->choice;
    }
} // namespace rei::ml::vk::detail
