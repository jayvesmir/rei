#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "rei/log/detail/text.hpp"
#include "rei/log/format.hpp"
#include "rei/log/format/clock.hpp"
#include "rei/log/format/render.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    namespace detail {
        namespace {
            constexpr auto level_width = 8uz;
            constexpr auto color_end = std::string_view{"\x1b[0m"};
            constexpr auto level_colors = std::to_array<std::string_view>({
                "\x1b[90m",
                "\x1b[36m",
                "\x1b[32m",
                "\x1b[33m",
                "\x1b[31m",
                "\x1b[1;31m",
            });

            auto quote(std::string& out, std::size_t from) -> void {
                const auto written = std::string_view{out}.substr(from);
                const auto splits = [](char unit) -> bool {
                    return unit == ' ' || unit == '=' || unit == '\\';
                };
                if (written.empty() || std::ranges::any_of(written, splits)) {
                    out.insert(from, 1, '"');
                    out += '"';
                }
            }
        } // namespace

        auto append_value_text(std::string& out, const log::value& value) -> void {
            std::visit(
                [&out](const auto& held) -> void {
                    using type = std::remove_cvref_t<decltype(held)>;
                    if constexpr (std::same_as<type, bool>) {
                        out += held ? "true" : "false";
                    } else if constexpr (std::same_as<type, std::string_view>) {
                        out += held;
                    } else if constexpr (std::same_as<type, log::error_value>) {
                        out += held.code.message();
                        if (!held.detail.empty()) {
                            out += ": ";
                            out += held.detail;
                        }
                    } else if (std::isfinite(static_cast<double>(held))) {
                        auto digits = std::array<char, 32>{};
                        const auto written =
                            std::to_chars(digits.data(), digits.data() + digits.size(), held);
                        out.append(digits.data(), written.ptr);
                    } else {
                        std::format_to(std::back_inserter(out), "{}", held);
                    }
                },
                value);
        }

        auto append_level(std::string& out, log::level level, bool color) -> void {
            if (!color) {
                out += to_string(level);
                return;
            }

            out += level_colors[std::to_underlying(level)];
            out += to_string(level);
            out += color_end;
        }

        auto append_fields(std::string& out, std::span<const log::named_value> fields) -> void {
            for (const auto& field : fields) {
                if (field.in_message) {
                    continue;
                }

                out += ' ';
                const auto name = out.size();
                detail::append_escaped(out, field.name, escape_style::text);
                quote(out, name);

                out += '=';
                const auto value = out.size();
                if (const auto* const text = std::get_if<std::string_view>(&field.value)) {
                    detail::append_escaped(out, *text, escape_style::text);
                    quote(out, value);
                } else if (const auto* const failed = std::get_if<log::error_value>(&field.value)) {
                    detail::append_escaped(out, failed->code.message(), escape_style::text);
                    if (!failed->detail.empty()) {
                        out += ": ";
                        detail::append_escaped(out, failed->detail, escape_style::text);
                    }
                    quote(out, value);
                } else {
                    detail::append_value_text(out, field.value);
                }
            }
        }

        auto render_text(const log::record& record, bool color, std::string& out) -> void {
            const auto& now = detail::read_clock(record.time).local;
            out += std::string_view{now.date};
            out += ' ';
            detail::append_time(out, now, record.time, 3);
            out += ' ';
            detail::append_level(out, record.level, color);
            out.append(level_width + 1 - to_string(record.level).size(), ' ');

            if (record.logger) {
                detail::append_message(out, *record.logger);
                out += ": ";
            }
            detail::append_message(out, record.message);
            detail::append_fields(out, record.fields);

            if (record.location) {
                const auto path = std::string_view{record.location->file_name()};
                out += " (";
                out += path.substr(path.find_last_of("/\\") + 1);
                out += ':';
                detail::append_value_text(out, std::uint64_t{record.location->line()});
                out += ')';
            }
        }

        auto render(const log::any_format& format, const log::record& record, bool color, std::string& out)
            -> void {
            std::visit(
                [&](const auto& held) -> void {
                    using type = std::remove_cvref_t<decltype(held)>;
                    if constexpr (std::same_as<type, log::text>) {
                        detail::render_text(record, color, out);
                    } else if constexpr (std::same_as<type, log::json>) {
                        detail::render_json(record, out);
                    } else if constexpr (std::same_as<type, log::pattern>) {
                        detail::render_pattern(held, record, color, out);
                    } else {
                        out += held(record);
                    }
                },
                format.m_format);
        }
    } // namespace detail

    auto text::operator()(const log::record& record) const -> std::string {
        auto line = std::string{};
        detail::render_text(record, false, line);
        return line;
    }

    auto any_format::operator()(const log::record& record) const -> std::string {
        auto line = std::string{};
        detail::render(*this, record, false, line);
        return line;
    }
} // namespace rei::log
