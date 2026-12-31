#include <cmath>
#include <cstddef>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/formats/convert.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/formats/json.hpp"
#include "rei/formats/toml.hpp"

namespace rei::formats {
    namespace {
        auto convert(const toml::value& value, std::string_view path)
            -> std::expected<json::value, rei::error> {
            const auto located = [&](const rei::error& error) -> rei::error {
                return path.empty() ? error : error.context(path);
            };

            switch (value.kind()) {
            case toml::kind::string:
                return *value.as_string();
            case toml::kind::integer:
                return *value.as_integer();
            case toml::kind::boolean:
                return *value.as_boolean();
            case toml::kind::floating: {
                const auto number = *value.as_floating();
                if (!std::isfinite(number)) {
                    return std::unexpected(located(rei::error{
                        error_code::invalid_value,
                        std::isnan(number) ? "nan can't be written as JSON"
                                           : "an infinite number can't be written as JSON",
                    }));
                }

                return number;
            }
            case toml::kind::date:
            case toml::kind::time:
            case toml::kind::date_time:
                return toml::serialize(value).transform_error(located);
            case toml::kind::array: {
                const auto items = *value.as_array();
                json::array made;
                made.reserve(items.size());

                for (auto i = 0uz; i < items.size(); i++) {
                    auto item = convert(items[i], std::format("{}[{}]", path, i));
                    if (!item) {
                        return item;
                    }

                    made.push_back(*std::move(item));
                }

                return made;
            }
            case toml::kind::table: {
                json::object made;

                for (const auto& [key, entry] : value.as_table()->get()) {
                    auto member = convert(entry, std::format("{}{}{}", path, path.empty() ? "" : ".", key));
                    if (!member) {
                        return member;
                    }

                    made.set(key, *std::move(member));
                }

                return made;
            }
            }

            std::unreachable();
        }
    } // namespace

    auto to_json(const toml::value& value) -> std::expected<json::value, rei::error> {
        return convert(value, {});
    }
} // namespace rei::formats
