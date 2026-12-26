#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace rei::ml::vk::detail {
    template <typename ValueType, std::size_t most_inside>
        requires std::is_trivially_copyable_v<ValueType>
    class small_vector {
      private:
        std::array<ValueType, most_inside> m_inside{};
        std::size_t m_size{};
        std::vector<ValueType> m_outside{};

        [[nodiscard]] auto _values() noexcept -> std::span<ValueType> {
            return m_outside.empty() ? std::span{m_inside}.first(m_size) : std::span{m_outside};
        }
        [[nodiscard]] auto _values() const noexcept -> std::span<const ValueType> {
            return m_outside.empty() ? std::span{m_inside}.first(m_size) : std::span{m_outside};
        }

      public:
        using value_type = ValueType;
        using iterator = std::span<ValueType>::iterator;
        using const_iterator = std::span<const ValueType>::iterator;

        small_vector() = default;
        explicit small_vector(std::size_t count, ValueType value = {}) { resize(count, value); }
        small_vector(std::initializer_list<ValueType> values) { append_range(values); }

        template <std::ranges::sized_range RangeType>
            requires(!std::is_same_v<std::remove_cvref_t<RangeType>, small_vector>)
        explicit small_vector(RangeType&& values) {
            append_range(std::forward<RangeType>(values));
        }

        [[nodiscard]] auto size() const noexcept -> std::size_t { return _values().size(); }
        [[nodiscard]] auto empty() const noexcept -> bool { return _values().empty(); }
        [[nodiscard]] auto begin() noexcept -> iterator { return _values().begin(); }
        [[nodiscard]] auto begin() const noexcept -> const_iterator { return _values().begin(); }
        [[nodiscard]] auto end() noexcept -> iterator { return _values().end(); }
        [[nodiscard]] auto end() const noexcept -> const_iterator { return _values().end(); }
        [[nodiscard]] auto front() noexcept -> ValueType& { return _values().front(); }
        [[nodiscard]] auto front() const noexcept -> const ValueType& { return _values().front(); }
        [[nodiscard]] auto back() noexcept -> ValueType& { return _values().back(); }
        [[nodiscard]] auto back() const noexcept -> const ValueType& { return _values().back(); }
        [[nodiscard]] auto operator[](std::size_t index) noexcept -> ValueType& { return _values()[index]; }
        [[nodiscard]] auto operator[](std::size_t index) const noexcept -> const ValueType& {
            return _values()[index];
        }

        auto resize(std::size_t count, ValueType value = {}) -> void {
            if (m_outside.empty() && count <= most_inside) {
                for (auto i = m_size; i < count; i++) {
                    m_inside[i] = value;
                }
                m_size = count;
                return;
            }

            if (m_outside.empty()) {
                m_outside.assign_range(_values());
                m_size = 0;
            }
            m_outside.resize(count, value);
        }

        auto assign(std::size_t count, ValueType value) -> void {
            resize(0);
            resize(count, value);
        }

        auto push_back(ValueType value) -> void { resize(size() + 1, value); }
        auto pop_back() -> void { resize(size() - 1); }

        template <std::ranges::sized_range RangeType> auto append_range(RangeType&& values) -> void {
            const auto before = size();
            resize(before + std::ranges::size(values));
            std::ranges::copy(std::forward<RangeType>(values), _values().subspan(before).begin());
        }

        auto insert(iterator place, std::size_t count, ValueType value) -> void {
            const auto before = place - begin();
            const auto added = static_cast<std::ptrdiff_t>(count);
            resize(size() + count, value);
            std::ranges::rotate(begin() + before, end() - added, end());
        }
        auto insert(iterator place, ValueType value) -> void { insert(place, 1, value); }

        auto erase(iterator from, iterator until) -> void {
            const auto count = static_cast<std::size_t>(until - from);
            std::ranges::copy(until, end(), from);
            resize(size() - count);
        }

        [[nodiscard]] auto operator==(const small_vector& other) const noexcept -> bool {
            return std::ranges::equal(_values(), other._values());
        }
    };
} // namespace rei::ml::vk::detail
