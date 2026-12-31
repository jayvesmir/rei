#include <algorithm>
#include <iterator>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/url.hpp"
#include "rei/core/url/detail.hpp"
#include "rei/core/utf8.hpp"

namespace rei::core {
    namespace {
        auto decode_form(std::string_view text) -> std::string {
            std::string bytes{text};
            std::ranges::replace(bytes, '+', ' ');
            bytes = core::percent_decode(bytes);

            std::string decoded;
            std::string_view rest = bytes;
            while (true) {
                const auto valid = utf8::valid_prefix(rest);
                decoded += valid;
                rest.remove_prefix(valid.size());
                if (rest.empty()) {
                    return decoded;
                }

                utf8::validator validator;
                auto malformed_size = 0uz;
                while (malformed_size < rest.size() && validator.feed(rest.substr(malformed_size, 1))) {
                    malformed_size++;
                }

                decoded += "\uFFFD";
                rest.remove_prefix(std::max(malformed_size, 1uz));
            }
        }

        auto encode_form(std::string& output, std::string_view text) -> void {
            for (char unit : text) {
                if (unit == ' ') {
                    output += '+';
                } else {
                    detail::percent_encode(output, unit, detail::encode_set::form);
                }
            }
        }
    } // namespace

    auto url_params::parse(std::string_view text) -> core::url_params {
        core::url_params parsed;
        for (const auto part : std::views::split(text, '&')) {
            const std::string_view pair{part};
            if (pair.empty()) {
                continue;
            }

            const auto equals = std::min(pair.find('='), pair.size());
            parsed.m_params.emplace_back(decode_form(pair.substr(0, equals)),
                                         decode_form(pair.substr(std::min(equals + 1, pair.size()))));
        }

        return parsed;
    }

    auto url_params::serialize() const -> std::string {
        std::string output;
        for (const auto& [name, value] : m_params) {
            if (!output.empty()) {
                output += '&';
            }

            encode_form(output, name);
            output += '=';
            encode_form(output, value);
        }

        return output;
    }

    auto url_params::find(std::string_view name) const noexcept -> std::optional<std::string_view> {
        const auto found = std::ranges::find(m_params, name, &url_params::param::first);
        return found == m_params.end() ? std::nullopt : std::optional<std::string_view>{found->second};
    }

    auto url_params::add(std::string_view name, std::string_view value) -> void {
        m_params.emplace_back(name, value);
    }

    auto url_params::set(std::string_view name, std::string_view value) -> void {
        const auto first = std::ranges::find(m_params, name, &url_params::param::first);
        if (first == m_params.end()) {
            add(name, value);
            return;
        }

        first->second = value;
        const auto repeated =
            std::ranges::remove(std::next(first), m_params.end(), first->first, &url_params::param::first);
        m_params.erase(repeated.begin(), repeated.end());
    }

    auto url_params::remove(std::string_view name) -> void {
        std::erase_if(m_params, [name = std::string{name}](const url_params::param& param) -> bool {
            return param.first == name;
        });
    }
} // namespace rei::core
