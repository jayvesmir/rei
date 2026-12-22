#include <algorithm>
#include <cstddef>
#include <string_view>

#include "rei/log/detail/text.hpp"

namespace rei::log::detail {
    namespace {
        constexpr auto operator_word = std::string_view{"operator"};
        constexpr auto operator_symbols = std::string_view{"+-*/%^&|~!=<>,\"[]"};

        constexpr auto opens_group(char symbol) noexcept -> bool {
            return symbol == '(' || symbol == '<' || symbol == '[' || symbol == '{';
        }

        auto group_size(std::string_view text) noexcept -> std::size_t {
            auto depth = 0uz;
            for (auto i = 0uz; i < text.size(); i++) {
                const auto symbol = text[i];
                if (opens_group(symbol)) {
                    depth++;
                } else if (symbol == ')' || symbol == ']' || symbol == '}' ||
                           (symbol == '>' && text[i - 1] != '-')) {
                    depth--;
                    if (depth == 0) {
                        return i + 1;
                    }
                }
            }

            return text.size();
        }
    } // namespace

    auto function_name(std::string_view signature) noexcept -> std::string_view {
        auto from = 0uz;
        auto in_operator = false;

        for (auto i = 0uz; i < signature.size();) {
            const auto rest = signature.substr(i);
            const auto symbol = rest.front();

            if (symbol == 'o' && rest.starts_with(operator_word) && (i == from || signature[i - 1] == ':')) {
                const auto next = rest.substr(operator_word.size(), 1);
                if (next == " " || next == "(" || operator_symbols.contains(next)) {
                    in_operator = true;
                    i += operator_word.size() + (next == " " ? 1 : 0);
                    i = signature.substr(i).starts_with("()")
                            ? i + 2
                            : std::min(signature.find_first_not_of(operator_symbols, i), signature.size());
                    continue;
                }
            }

            if (opens_group(symbol)) {
                const auto size = group_size(rest);
                const auto name = signature.substr(from, i - from);
                auto after = rest.substr(size);
                const auto in_return_type = after.starts_with(' ') && (name.empty() || name == "decltype");

                for (const std::string_view qualifier :
                     {" const", " volatile", " &&", " &", " mutable", " static"}) {
                    if (after.starts_with(qualifier)) {
                        after.remove_prefix(qualifier.size());
                    }
                }
                if (after.starts_with("::")) {
                    i = signature.size() - after.size() + 2;
                    continue;
                }

                if (rest.starts_with("<lambda(")) {
                    return signature.substr(from, i + size - from);
                }
                if (symbol == '(' && !in_return_type) {
                    return name.empty() ? signature : name;
                }
                i += size;
                continue;
            }

            if (!in_operator && (symbol == ' ' || symbol == '*' || symbol == '&')) {
                from = i + 1;
            }
            i++;
        }

        return signature;
    }
} // namespace rei::log::detail
