#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iterator>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

namespace rei::log::detail {
    enum class part_kind : std::uint8_t {
        literal,
        time,
        date,
        utc_time,
        utc_date,
        timestamp,
        offset,
        level,
        logger,
        message,
        fields,
        file,
        path,
        line,
        function,
        thread,
    };

    enum class pattern_fault : std::uint8_t {
        unknown_name,
        bad_precision,
        bad_width,
        takes_no_spec,
        open_brace,
        single_closing_brace,
        too_long,
    };

    struct pattern_failure {
        detail::pattern_fault fault;
        std::size_t position;
    };

    struct pattern_part {
        detail::part_kind kind{};
        char fill{' '};
        char align{'<'};
        std::optional<std::uint8_t> number{};
        std::uint16_t offset{};
        std::uint16_t size{};
    };

    struct part_name {
        std::string_view text;
        detail::part_kind kind;
    };

    inline constexpr auto part_names = std::array{
        detail::part_name{.text = "time", .kind = part_kind::time},
        detail::part_name{.text = "date", .kind = part_kind::date},
        detail::part_name{.text = "utc_time", .kind = part_kind::utc_time},
        detail::part_name{.text = "utc_date", .kind = part_kind::utc_date},
        detail::part_name{.text = "timestamp", .kind = part_kind::timestamp},
        detail::part_name{.text = "offset", .kind = part_kind::offset},
        detail::part_name{.text = "level", .kind = part_kind::level},
        detail::part_name{.text = "logger", .kind = part_kind::logger},
        detail::part_name{.text = "message", .kind = part_kind::message},
        detail::part_name{.text = "fields", .kind = part_kind::fields},
        detail::part_name{.text = "file", .kind = part_kind::file},
        detail::part_name{.text = "path", .kind = part_kind::path},
        detail::part_name{.text = "line", .kind = part_kind::line},
        detail::part_name{.text = "function", .kind = part_kind::function},
        detail::part_name{.text = "thread", .kind = part_kind::thread},
    };

    constexpr auto parse_part(detail::pattern_part& part, std::string_view spec)
        -> std::optional<detail::pattern_fault> {
        const auto aligns = [](char symbol) -> bool {
            return symbol == '<' || symbol == '>' || symbol == '^';
        };
        const auto digit = [](char symbol) -> bool { return symbol >= '0' && symbol <= '9'; };

        switch (part.kind) {
        case part_kind::time:
        case part_kind::utc_time:
        case part_kind::timestamp:
            if (spec.size() != 2 || spec[0] != '.' || !digit(spec[1]) || spec[1] == '0') {
                return pattern_fault::bad_precision;
            }
            part.number = static_cast<std::uint8_t>(spec[1] - '0');
            return std::nullopt;
        case part_kind::literal:
        case part_kind::date:
        case part_kind::utc_date:
        case part_kind::offset:
        case part_kind::fields:
            return pattern_fault::takes_no_spec;
        default:
            break;
        }

        if (part.kind == part_kind::line || part.kind == part_kind::thread) {
            part.align = '>';
        }
        if (spec.size() > 1 && aligns(spec[1])) {
            part.fill = spec[0];
            part.align = spec[1];
            spec.remove_prefix(2);
        } else if (!spec.empty() && aligns(spec[0])) {
            part.align = spec[0];
            spec.remove_prefix(1);
        }

        if (spec.empty() || spec.size() > 2 || spec[0] == '0' || !std::ranges::all_of(spec, digit)) {
            return pattern_fault::bad_width;
        }
        auto width = std::int32_t{};
        for (const auto symbol : spec) {
            width = (width * 10) + (symbol - '0');
        }

        part.number = static_cast<std::uint8_t>(width);
        return std::nullopt;
    }

    [[nodiscard]] constexpr auto parse_pattern(std::string_view text)
        -> std::expected<std::vector<detail::pattern_part>, detail::pattern_failure> {
        constexpr auto longest = std::size_t{std::numeric_limits<std::uint16_t>::max()};
        if (text.size() > longest) {
            return std::unexpected(pattern_failure{.fault = pattern_fault::too_long, .position = longest});
        }

        auto parts = std::vector<detail::pattern_part>{};
        const auto keep = [&parts](std::size_t from, std::size_t until) -> void {
            if (until > from) {
                parts.push_back({
                    .kind = part_kind::literal,
                    .offset = static_cast<std::uint16_t>(from),
                    .size = static_cast<std::uint16_t>(until - from),
                });
            }
        };

        auto from = 0uz;
        for (auto i = 0uz; i < text.size(); i++) {
            if (text[i] != '{' && text[i] != '}') {
                continue;
            }
            if (i + 1 < text.size() && text[i + 1] == text[i]) {
                keep(from, i + 1);
                i++;
                from = i + 1;
                continue;
            }
            if (text[i] == '}') {
                return std::unexpected(
                    pattern_failure{.fault = pattern_fault::single_closing_brace, .position = i});
            }

            keep(from, i);
            const auto close = text.find('}', i);
            if (close == std::string_view::npos) {
                return std::unexpected(pattern_failure{.fault = pattern_fault::open_brace, .position = i});
            }

            const auto body = text.substr(i + 1, close - i - 1);
            const auto colon = body.find(':');
            const auto known =
                std::ranges::find(part_names, body.substr(0, colon), &part_name::text) - part_names.begin();
            if (known == std::ssize(part_names)) {
                return std::unexpected(
                    pattern_failure{.fault = pattern_fault::unknown_name, .position = i + 1});
            }

            auto part = detail::pattern_part{.kind = part_names[static_cast<std::size_t>(known)].kind};
            if (colon != std::string_view::npos) {
                if (const auto fault = detail::parse_part(part, body.substr(colon + 1))) {
                    return std::unexpected(pattern_failure{.fault = *fault, .position = i + colon + 2});
                }
            }
            parts.push_back(part);
            i = close;
            from = close + 1;
        }
        keep(from, text.size());

        return parts;
    }

    auto the_pattern_has_an_unknown_name() -> void;
    auto a_precision_is_a_dot_and_a_digit_from_1_to_9() -> void;
    auto a_width_is_an_alignment_and_a_number_from_1_to_99() -> void;
    auto this_part_takes_nothing_after_its_name() -> void;
    auto a_brace_in_the_pattern_is_not_closed() -> void;
    auto a_closing_brace_is_written_twice() -> void;
    auto the_pattern_is_too_long() -> void;

    class checked_pattern {
      private:
        std::string_view m_text;

      public:
        template <std::size_t Size>
        consteval checked_pattern(const char (&text)[Size]) : m_text(text, Size - 1) {
            const auto parts = detail::parse_pattern(m_text);
            if (parts) {
                return;
            }

            switch (parts.error().fault) {
            case pattern_fault::unknown_name:
                detail::the_pattern_has_an_unknown_name();
                break;
            case pattern_fault::bad_precision:
                detail::a_precision_is_a_dot_and_a_digit_from_1_to_9();
                break;
            case pattern_fault::bad_width:
                detail::a_width_is_an_alignment_and_a_number_from_1_to_99();
                break;
            case pattern_fault::takes_no_spec:
                detail::this_part_takes_nothing_after_its_name();
                break;
            case pattern_fault::open_brace:
                detail::a_brace_in_the_pattern_is_not_closed();
                break;
            case pattern_fault::single_closing_brace:
                detail::a_closing_brace_is_written_twice();
                break;
            case pattern_fault::too_long:
                detail::the_pattern_is_too_long();
                break;
            }
        }

        [[nodiscard]] constexpr auto text() const noexcept -> std::string_view { return m_text; }
    };
} // namespace rei::log::detail
