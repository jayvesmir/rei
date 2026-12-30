#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/format_string.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"

namespace rei::log::detail {
    struct draft {
        log::record record;
        std::uint64_t skipped{};
        std::span<const log::any_sink> sinks{};
        const detail::error_handler& on_error;
    };

    struct arguments {
        std::format_args values;
        std::size_t first_field{};
        std::span<const std::string_view> field_names{};
        std::span<const std::optional<log::error_value>> errors{};
    };

    struct kept_fields {
        std::vector<std::byte> bytes;
        std::vector<log::named_value> fields;
    };

    auto compose(const detail::draft& draft, const detail::site& site, std::span<const detail::hole> holes,
                 const detail::arguments& arguments) -> void;
    auto fail_message(const detail::draft& draft, const detail::site& site) noexcept -> void;
    [[nodiscard]] auto keep(std::span<const log::named_value> kept, const detail::arguments& arguments)
        -> std::shared_ptr<const detail::kept_fields>;

    template <typename Value> auto error_of(const Value& value) -> std::optional<log::error_value> {
        if constexpr (std::same_as<Value, rei::error>) {
            return log::error_value{.code = value.code(), .detail = value.detail()};
        } else if constexpr (std::same_as<Value, std::error_code>) {
            return log::error_value{.code = value};
        } else {
            return std::nullopt;
        }
    }

    template <typename Value> auto shown(Value& value) noexcept -> Value& {
        return value;
    }

    template <typename Value>
        requires detail::failure<std::remove_const_t<Value>>
    auto shown(Value& value) -> std::string {
        auto text = std::string{};
        detail::append_value_text(text, *detail::error_of(value));
        return text;
    }

    template <typename Value>
        requires std::same_as<std::remove_const_t<Value>, std::filesystem::path>
    auto shown(Value& value) -> std::string {
        return core::detail::path_text(value);
    }

    template <typename Receive, typename... Args>
    auto erase_types(const Receive& receive, Args&... args) -> void {
        constexpr auto fields = (std::size_t{detail::is_field<std::remove_const_t<Args>>} + ... + 0uz);

        auto names = std::array<std::string_view, fields>{};
        [[maybe_unused]] auto keep_name = [&names, next = 0uz](const auto& arg) mutable -> void {
            if constexpr (detail::is_field<std::remove_cvref_t<decltype(arg)>>) {
                names[next++] = arg.name;
            }
        };
        (keep_name(args), ...);

        [&](auto&&... values) -> void {
            constexpr auto has_error = (detail::failure<std::remove_cvref_t<decltype(values)>> || ...);

            auto errors = std::array<std::optional<log::error_value>, has_error ? sizeof...(Args) : 0>{};
            if constexpr (has_error) {
                errors = {detail::error_of(values)...};
            }

            [&](auto&&... texts) -> void {
                receive(detail::arguments{
                    .values = std::make_format_args(texts...),
                    .first_field = sizeof...(Args) - fields,
                    .field_names = names,
                    .errors = errors,
                });
            }(detail::shown(values)...);
        }(detail::resolved(detail::value_of(args))...);
    }

    template <typename... Args>
    auto build(const detail::draft& draft, const detail::site& site, std::span<const detail::hole> holes,
               Args&... args) noexcept -> void {
        const auto compose = [&](const detail::arguments& arguments) -> void {
            detail::compose(draft, site, holes, arguments);
        };

#if defined(__cpp_exceptions)
        try {
            detail::erase_types(compose, args...);
        } catch (...) {
            detail::fail_message(draft, site);
        }
#else
        detail::erase_types(compose, args...);
#endif
    }
} // namespace rei::log::detail
