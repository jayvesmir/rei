#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    auto parameters::item::_append(std::string_view name, const ml::parameters& inner) -> void {
        for (const auto& entry : inner.entries()) {
            m_entries.push_back({
                .name = std::format("{}.{}", name, entry.name),
                .array = entry.array,
                .kind = entry.kind,
            });
        }
    }

    parameters::item::item(std::string name, ml::array& array, parameters::kind kind) {
        m_entries.push_back({.name = std::move(name), .array = array, .kind = kind});
    }

    parameters::item::item(std::string name, std::optional<ml::array>& array) {
        if (array) {
            m_entries.push_back({.name = std::move(name), .array = *array});
        }
    }

    parameters::parameters(std::initializer_list<parameters::item> items) {
        for (const auto& item : items) {
            m_entries.append_range(item.m_entries);
        }
    }

    parameters::parameters(std::vector<parameters::entry> entries) noexcept : m_entries(std::move(entries)) {}

    auto parameters::entries() const noexcept -> std::span<const parameters::entry> {
        return m_entries;
    }

    auto parameters::trained() const -> std::vector<parameters::entry> {
        return m_entries | std::views::filter([](const parameters::entry& entry) -> bool {
                   return entry.kind == parameters::kind::trained;
               }) |
               std::ranges::to<std::vector>();
    }

    auto detail::arrays_of(const ml::parameters& parameters) -> std::vector<ml::array> {
        return parameters.entries() |
               std::views::transform(
                   [](const ml::parameters::entry& entry) -> ml::array { return entry.array.get(); }) |
               std::ranges::to<std::vector>();
    }

    auto assign(const ml::parameters& parameters, const ml::model& model)
        -> std::expected<std::vector<std::string>, rei::error> {
        auto found = std::vector<std::reference_wrapper<const ml::tensor_view>>{};
        auto left = std::vector<std::string>{};
        for (const auto& entry : model.entries()) {
            left.push_back(entry.name);
        }

        for (const auto& [name, array, kind] : parameters.entries()) {
            if (const auto& error = array.get().error()) {
                return std::unexpected(*error);
            }

            const auto tensor = model.find(name);
            if (!tensor) {
                return std::unexpected(rei::error{
                    ml::error_code::invalid_argument,
                    std::format("the file has no {}", name),
                });
            }
            if (tensor->get().dtype() != array.get().dtype() ||
                tensor->get().shape() != array.get().shape()) {
                return std::unexpected(rei::error{
                    ml::error_code::shape_mismatch,
                    std::format("{} is {} in the file and {} {} in the model", name, tensor->get(),
                                array.get().dtype(), array.get().shape()),
                });
            }

            found.push_back(*tensor);
            std::erase(left, name);
        }

        for (auto i = 0uz; i < found.size(); i++) {
            parameters.entries()[i].array.get() = ml::array{ml::tensor{found[i].get()}};
        }

        return left;
    }
} // namespace rei::ml
