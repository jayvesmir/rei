#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

namespace rei::ml::detail {
    template <typename EntryType>
    [[nodiscard]] auto find_tensor(std::span<const EntryType> sorted, std::string_view name) noexcept
        -> std::optional<std::reference_wrapper<const decltype(EntryType::tensor)>> {
        const auto found = std::ranges::lower_bound(sorted, name, {}, &EntryType::name);
        if (found == sorted.end() || found->name != name) {
            return std::nullopt;
        }

        return std::cref(found->tensor);
    }

    template <typename EntryType>
    [[nodiscard]] auto group_of(std::span<const EntryType> sorted, std::string_view prefix) noexcept
        -> std::span<const EntryType> {
        const auto first = std::ranges::lower_bound(sorted, prefix, {}, &EntryType::name);
        const auto last =
            std::ranges::partition_point(first, sorted.end(), [prefix](const EntryType& entry) -> bool {
                return entry.name.starts_with(prefix);
            });

        return {first, last};
    }
} // namespace rei::ml::detail
