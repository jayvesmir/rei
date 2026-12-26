#include <algorithm>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/mapped_file.hpp"
#include "rei/ml/detail/entries.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    static_assert(std::is_nothrow_move_constructible_v<ml::tensor>);

    auto model::make(std::vector<model::entry> entries) -> std::expected<ml::model, rei::error> {
        std::ranges::sort(entries, {}, &model::entry::name);
        if (std::ranges::adjacent_find(entries, {}, &model::entry::name) != entries.end()) {
            return std::unexpected(rei::error{
                ml::error_code::duplicate_name,
                std::format("two of the {} entries have one name", entries.size()),
            });
        }

        auto made = ml::model{};
        made.m_entries = std::move(entries);
        return made;
    }

    auto model::add(std::string name, ml::tensor_view tensor) -> std::expected<void, rei::error> {
        const auto position = std::ranges::lower_bound(m_entries, name, {}, &model::entry::name);
        if (position != m_entries.end() && position->name == name) {
            return std::unexpected(rei::error{
                ml::error_code::duplicate_name,
                std::format("one of the model's {} tensors has the name", m_entries.size()),
            });
        }

        m_entries.insert(position, model::entry{.name = std::move(name), .tensor = std::move(tensor)});
        return {};
    }

    auto model::add(std::string name, ml::tensor tensor) -> std::expected<void, rei::error> {
        const auto& owned = m_owned.emplace_back(std::move(tensor));

        auto added = add(std::move(name), owned.view());
        if (!added) {
            m_owned.pop_back();
        }

        return added;
    }

    auto model::keep(core::mapped_file mapping) -> void {
        m_mappings.push_back(std::move(mapping));
    }

    auto model::entries() const noexcept -> std::span<const model::entry> {
        return m_entries;
    }

    auto model::find(std::string_view name) const noexcept
        -> std::optional<std::reference_wrapper<const ml::tensor_view>> {
        return detail::find_tensor(entries(), name);
    }

    auto model::group(std::string_view prefix) const noexcept -> std::span<const model::entry> {
        return detail::group_of(entries(), prefix);
    }

    auto model::metadata() const noexcept -> const std::map<std::string, std::string, std::less<>>& {
        return m_metadata;
    }

    auto model::metadata() noexcept -> std::map<std::string, std::string, std::less<>>& {
        return m_metadata;
    }

    auto total(std::span<const model::entry> entries) noexcept -> ml::totals {
        auto result = ml::totals{};
        for (const auto& entry : entries) {
            result.tensors++;
            result.parameters += entry.tensor.elements();
            result.bytes += entry.tensor.bytes().size();
        }

        return result;
    }
} // namespace rei::ml
