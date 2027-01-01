#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"

namespace rei::log {
    namespace detail {
        template <typename Value> struct field_argument {
            std::string_view name;
            Value value;
        };

        template <typename Arg> inline constexpr auto is_field = false;
        template <typename Value> inline constexpr auto is_field<detail::field_argument<Value>> = true;

        template <typename Arg> constexpr auto value_of(Arg& arg) noexcept -> auto& {
            if constexpr (detail::is_field<std::remove_const_t<Arg>>) {
                return arg.value;
            } else {
                return arg;
            }
        }

        template <typename Value>
        concept formattable = std::semiregular<std::formatter<std::remove_cvref_t<Value>>> &&
                              requires(const std::formatter<std::remove_cvref_t<Value>>& formatter,
                                       Value& value, std::format_context& context) {
                                  {
                                      formatter.format(value, context)
                                  } -> std::same_as<std::format_context::iterator>;
                              };

        template <typename Value>
        concept failure = std::same_as<Value, rei::error> || std::same_as<Value, std::error_code>;

        template <typename Value>
        concept shown_as_text = detail::failure<Value> || std::same_as<Value, std::filesystem::path>;

        template <typename Value> constexpr auto resolved(Value& value) noexcept -> Value& {
            return value;
        }

        template <typename Value>
            requires(std::invocable<Value&> && !detail::formattable<Value>)
        constexpr auto resolved(Value& value) -> std::invoke_result_t<Value&> {
            return value();
        }

        template <typename Value>
        using resolved_t = decltype(detail::resolved(std::declval<std::remove_reference_t<Value>&>()));
    } // namespace detail

    template <typename T>
    concept loggable = detail::shown_as_text<std::remove_cvref_t<detail::resolved_t<T>>> ||
                       detail::formattable<detail::resolved_t<T>>;

    template <log::loggable Value>
    constexpr auto field(std::string_view name, Value&& content) -> detail::field_argument<Value> {
        return {.name = name, .value = std::forward<Value>(content)};
    }

    namespace detail {
        template <typename Arg>
        using value_t = decltype(detail::value_of(std::declval<std::remove_reference_t<Arg>&>()));

        template <typename Arg>
        using shown_t = std::conditional_t<
            detail::shown_as_text<std::remove_cvref_t<detail::resolved_t<detail::value_t<Arg>>>>, std::string,
            std::remove_cvref_t<detail::resolved_t<detail::value_t<Arg>>>>;

        enum class text_fault : std::uint8_t {
            no_formatter,
            field_before_argument,
            more_holes_than_arguments,
            more_arguments_than_holes,
            repeated_name,
            bad_name,
            open_brace,
            single_closing_brace,
            too_long,
        };

        struct hole {
            std::uint16_t open{};
            std::uint16_t colon{};
            std::uint16_t close{};
            std::uint16_t argument{};
        };

        struct site {
            std::string_view text{};
            std::source_location location{};
            std::uint16_t holes{};
            bool escaped{};
        };

        template <std::size_t Size> struct parsed_text {
            std::array<detail::hole, Size> holes{};
            std::uint16_t count{};
            bool escaped{};
        };

        template <typename... Args>
        [[nodiscard]] consteval auto count_arguments() -> std::expected<std::size_t, detail::text_fault> {
            if (!(log::loggable<detail::value_t<Args>> && ...)) {
                return std::unexpected(text_fault::no_formatter);
            }

            const auto fields =
                std::array<bool, sizeof...(Args)>{detail::is_field<std::remove_cvref_t<Args>>...};
            if (!std::ranges::is_sorted(fields)) {
                return std::unexpected(text_fault::field_before_argument);
            }

            return std::ranges::count(fields, false);
        }

        template <std::size_t Size>
        [[nodiscard]] constexpr auto parse_text(std::string_view text,
                                                std::expected<std::size_t, detail::text_fault> arguments)
            -> std::expected<detail::parsed_text<Size>, detail::text_fault> {
            if (!arguments) {
                return std::unexpected(arguments.error());
            }
            if (text.size() > std::numeric_limits<std::uint16_t>::max()) {
                return std::unexpected(text_fault::too_long);
            }

            const auto next_of = [text](char one, char other, std::size_t from) -> std::size_t {
                return std::min(text.find(one, from), text.find(other, from));
            };

            auto names = std::array<std::string_view, Size>{};
            auto taken = 0uz;
            const auto take = [&](std::string_view name) -> std::optional<detail::text_fault> {
                for (auto i = 0uz; i < name.size(); i++) {
                    const auto symbol = name[i];
                    const auto starts_a_name =
                        (symbol >= 'a' && symbol <= 'z') || (symbol >= 'A' && symbol <= 'Z') || symbol == '_';
                    const auto goes_on = (symbol >= '0' && symbol <= '9') || symbol == '.';
                    if (!starts_a_name && (i == 0 || !goes_on)) {
                        return text_fault::bad_name;
                    }
                }
                for (auto i = 0uz; i < taken; i++) {
                    if (!name.empty() && names[i] == name) {
                        return text_fault::repeated_name;
                    }
                }
                if (taken == *arguments) {
                    return text_fault::more_holes_than_arguments;
                }

                names[taken++] = name;
                return std::nullopt;
            };

            auto parsed = detail::parsed_text<Size>{};
            for (auto i = next_of('{', '}', 0); i < text.size(); i = next_of('{', '}', i + 1)) {
                if (i + 1 < text.size() && text[i + 1] == text[i]) {
                    parsed.escaped = true;
                    i++;
                    continue;
                }
                if (text[i] == '}') {
                    return std::unexpected(text_fault::single_closing_brace);
                }

                const auto colon = next_of(':', '}', i);
                if (colon == std::string_view::npos) {
                    return std::unexpected(text_fault::open_brace);
                }
                const auto argument = taken;
                if (const auto fault = take(text.substr(i + 1, colon - i - 1))) {
                    return std::unexpected(*fault);
                }

                auto close = next_of('{', '}', colon);
                while (close != std::string_view::npos && text[close] == '{') {
                    const auto end = text.find('}', close);
                    if (end == std::string_view::npos) {
                        return std::unexpected(text_fault::open_brace);
                    }
                    if (const auto fault = take(text.substr(close + 1, end - close - 1))) {
                        return std::unexpected(*fault);
                    }
                    close = next_of('{', '}', end + 1);
                }
                if (close == std::string_view::npos) {
                    return std::unexpected(text_fault::open_brace);
                }

                parsed.holes[parsed.count++] = {
                    .open = static_cast<std::uint16_t>(i),
                    .colon = static_cast<std::uint16_t>(colon),
                    .close = static_cast<std::uint16_t>(close),
                    .argument = static_cast<std::uint16_t>(argument),
                };
                i = close;
            }

            if (taken < *arguments) {
                return std::unexpected(text_fault::more_arguments_than_holes);
            }

            return parsed;
        }

        template <typename Out>
        constexpr auto write_numbered_hole(Out out, std::string_view spec, std::size_t argument) -> Out {
            const auto write_number = [&out, &argument] -> void {
                auto unit = 1uz;
                while (argument / unit >= 10) {
                    unit *= 10;
                }
                for (; unit > 0; unit /= 10) {
                    *out++ = static_cast<char>('0' + (argument / unit % 10));
                }
                argument++;
            };

            *out++ = '{';
            write_number();
            auto in_name = false;
            for (const auto symbol : spec) {
                in_name = in_name && symbol != '}';
                if (!in_name) {
                    *out++ = symbol;
                }
                if (symbol == '{') {
                    write_number();
                    in_name = true;
                }
            }
            *out++ = '}';
            return out;
        }

        auto an_argument_has_no_formatter() -> void;
        auto fields_go_after_the_arguments() -> void;
        auto the_text_has_more_holes_than_arguments() -> void;
        auto the_text_has_fewer_holes_than_arguments() -> void;
        auto a_name_is_in_the_text_twice() -> void;
        auto a_name_starts_with_a_letter_and_has_letters_digits_dots_and_underscores() -> void;
        auto a_brace_in_the_text_is_not_closed() -> void;
        auto a_closing_brace_in_the_text_is_written_twice() -> void;
        auto the_text_is_too_long() -> void;
    } // namespace detail

    template <typename... Args> class format_string {
      private:
        static constexpr auto argument_count = detail::count_arguments<Args...>();

        detail::site m_site;
        std::array<detail::hole, sizeof...(Args)> m_holes{};

      public:
        template <std::size_t Size>
        consteval format_string(const char (&text)[Size],
                                std::source_location location = std::source_location::current())
            : m_site{.text = {text, Size - 1}, .location = location} {
            const auto parsed = detail::parse_text<sizeof...(Args)>(m_site.text, argument_count);
            if (!parsed) {
                switch (parsed.error()) {
                case detail::text_fault::no_formatter:
                    detail::an_argument_has_no_formatter();
                    break;
                case detail::text_fault::field_before_argument:
                    detail::fields_go_after_the_arguments();
                    break;
                case detail::text_fault::more_holes_than_arguments:
                    detail::the_text_has_more_holes_than_arguments();
                    break;
                case detail::text_fault::more_arguments_than_holes:
                    detail::the_text_has_fewer_holes_than_arguments();
                    break;
                case detail::text_fault::repeated_name:
                    detail::a_name_is_in_the_text_twice();
                    break;
                case detail::text_fault::bad_name:
                    detail::a_name_starts_with_a_letter_and_has_letters_digits_dots_and_underscores();
                    break;
                case detail::text_fault::open_brace:
                    detail::a_brace_in_the_text_is_not_closed();
                    break;
                case detail::text_fault::single_closing_brace:
                    detail::a_closing_brace_in_the_text_is_written_twice();
                    break;
                case detail::text_fault::too_long:
                    detail::the_text_is_too_long();
                    break;
                }
            }

            m_holes = parsed->holes;
            m_site.holes = parsed->count;
            m_site.escaped = parsed->escaped;

            if constexpr (argument_count.has_value()) {
                constexpr auto longest_number = std::numeric_limits<std::uint16_t>::digits10 + 1uz;

                auto numbered = std::array<char, Size + (sizeof...(Args) * longest_number)>{};
                auto end = numbered.begin();
                for (const auto& hole : holes()) {
                    end = detail::write_numbered_hole(
                        end, m_site.text.substr(hole.colon, hole.close - hole.colon), hole.argument);
                }

                [[maybe_unused]] const auto checked =
                    std::format_string<detail::shown_t<Args>...>{std::string_view{numbered.begin(), end}};
            }
        }

        [[nodiscard]] constexpr auto site() const noexcept -> const detail::site& { return m_site; }

        [[nodiscard]] constexpr auto holes() const noexcept -> std::span<const detail::hole> {
            return std::span{m_holes}.first(m_site.holes);
        }
    };
} // namespace rei::log
