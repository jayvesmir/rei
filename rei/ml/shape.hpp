#pragma once

#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <vector>

namespace rei::ml {
    class shape {
      private:
        std::vector<std::uint64_t> m_extents{};

      public:
        shape() = default;
        shape(std::initializer_list<std::uint64_t> extents);
        explicit shape(std::vector<std::uint64_t> extents) noexcept;

        [[nodiscard]] auto extents() const noexcept -> std::span<const std::uint64_t>;
        [[nodiscard]] auto elements() const noexcept -> std::optional<std::uint64_t>;
        [[nodiscard]] auto strides() const -> std::optional<std::vector<std::uint64_t>>;
        [[nodiscard]] auto offset(std::span<const std::uint64_t> index) const noexcept
            -> std::optional<std::uint64_t>;

        [[nodiscard]] auto operator==(const shape& other) const noexcept -> bool = default;
    };
} // namespace rei::ml

template <> struct std::formatter<rei::ml::shape> {
    static constexpr auto parse(std::format_parse_context& context) -> std::format_parse_context::iterator {
        return context.begin();
    }

    template <typename Context>
    static auto format(const rei::ml::shape& shape, Context& context) -> typename Context::iterator {
        return std::format_to(context.out(), "{}", shape.extents());
    }
};
