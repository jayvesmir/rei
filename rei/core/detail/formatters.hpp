#pragma once

#include <format>
#include <iterator>
#include <string>
#include <string_view>

namespace rei::core::detail {
    template <typename Enum> [[nodiscard]] auto enum_text(Enum value) -> std::string;

    struct enum_formatter : std::formatter<std::string_view> {
        template <typename Enum, typename Context>
        auto format(Enum value, Context& context) const -> typename Context::iterator {
            if constexpr (requires { std::string_view{to_string(value)}; }) {
                return std::formatter<std::string_view>::format(to_string(value), context);
            } else {
                return std::formatter<std::string_view>::format(detail::enum_text(value), context);
            }
        }
    };

    struct extent_formatter : std::formatter<std::string_view> {
        template <typename Extent, typename Context>
        auto format(const Extent& extent, Context& context) const -> typename Context::iterator {
            auto text = std::format("{}x{}", extent.width, extent.height);
            if constexpr (requires { extent.depth; }) {
                if (extent.depth != 1) {
                    std::format_to(std::back_inserter(text), "x{}", extent.depth);
                }
            }

            return std::formatter<std::string_view>::format(text, context);
        }
    };
} // namespace rei::core::detail
