#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/pattern_parser.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/format.hpp"
#include "rei/log/format/clock.hpp"
#include "rei/log/format/render.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    namespace detail {
        namespace {
            constexpr auto fault_texts = std::to_array<std::string_view>({
                "the pattern has an unknown name",
                "a precision is a dot and a digit from 1 to 9",
                "a width is an alignment and a number from 1 to 99",
                "this part takes nothing after its name",
                "a brace is not closed",
                "a closing brace is written twice",
                "the pattern is too long",
            });
        } // namespace

        auto render_pattern(const log::pattern& pattern, const log::record& record, bool color,
                            std::string& out) -> void {
            for (const auto& part : pattern.m_parts) {
                const auto from = out.size();
                switch (part.kind) {
                case part_kind::literal:
                    out.append(pattern.m_text, part.offset, part.size);
                    break;
                case part_kind::time:
                    detail::append_time(out, detail::read_clock(record.time).local, record.time, part.number);
                    continue;
                case part_kind::date:
                    out += std::string_view{detail::read_clock(record.time).local.date};
                    break;
                case part_kind::utc_time:
                    detail::append_time(out, detail::read_clock(record.time).utc, record.time, part.number);
                    continue;
                case part_kind::utc_date:
                    out += std::string_view{detail::read_clock(record.time).utc.date};
                    break;
                case part_kind::timestamp:
                    detail::append_timestamp(out, record.time, part.number);
                    continue;
                case part_kind::offset:
                    out += std::string_view{detail::read_clock(record.time).offset_text};
                    break;
                case part_kind::level:
                    detail::append_level(out, record.level, color);
                    break;
                case part_kind::logger:
                    detail::append_message(out, record.logger.value_or(""));
                    break;
                case part_kind::message:
                    detail::append_message(out, record.message);
                    break;
                case part_kind::fields:
                    detail::append_fields(out, record.fields);
                    break;
                case part_kind::file:
                    if (record.location) {
                        const auto path = std::string_view{record.location->file_name()};
                        out += path.substr(path.find_last_of("/\\") + 1);
                    }
                    break;
                case part_kind::path:
                    if (record.location) {
                        out += record.location->file_name();
                    }
                    break;
                case part_kind::line:
                    if (record.location) {
                        detail::append_value_text(out, std::uint64_t{record.location->line()});
                    }
                    break;
                case part_kind::function:
                    if (record.location) {
                        out += detail::function_name(record.location->function_name());
                    }
                    break;
                case part_kind::thread:
                    detail::append_value_text(out, record.thread);
                    break;
                }

                if (!part.number) {
                    continue;
                }

                const auto shown = part.kind == part_kind::level ? to_string(record.level)
                                                                 : std::string_view{out}.substr(from);
                const auto ascii = std::ranges::all_of(
                    shown, [](char unit) -> bool { return static_cast<std::uint8_t>(unit) < 0x80; });
                const auto width = std::size_t{*part.number};
                const auto padded =
                    ascii ? std::max(shown.size(), width) : std::formatted_size("{:{}}", shown, width);

                const auto room = padded - shown.size();
                auto before = 0uz;
                if (part.align == '>') {
                    before = room;
                } else if (part.align == '^') {
                    before = room / 2;
                }
                out.insert(from, before, part.fill);
                out.append(room - before, part.fill);
            }
        }
    } // namespace detail

    pattern::pattern(std::string_view text, std::vector<detail::pattern_part> parts)
        : m_text(text), m_parts(std::move(parts)) {}

    pattern::pattern(detail::checked_pattern text)
        : pattern(text.text(), *detail::parse_pattern(text.text())) {}

    auto pattern::parse(std::string_view text) -> std::expected<log::pattern, rei::error> {
        auto parts = detail::parse_pattern(text);
        if (!parts) {
            const auto [fault, position] = parts.error();
            return std::unexpected(rei::error{
                error_code::bad_pattern,
                std::format("{}, at position {}", detail::fault_texts[std::to_underlying(fault)], position),
            });
        }

        return log::pattern{text, std::move(*parts)};
    }

    auto pattern::operator()(const log::record& record) const -> std::string {
        auto line = std::string{};
        detail::render_pattern(*this, record, false, line);
        return line;
    }
} // namespace rei::log
