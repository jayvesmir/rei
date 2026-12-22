#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "rei/formats/json.hpp"
#include "rei/log/detail/text.hpp"
#include "rei/log/otlp/detail.hpp"

namespace rei::log::detail {
    namespace {
        inline constexpr auto usual_record_size = 1024uz;
    } // namespace

    json_writer::json_writer() {
        m_out.reserve(usual_record_size);
        m_out += '{';
    }

    auto json_writer::_separate() -> void {
        if (m_out.back() != '{' && m_out.back() != '[') {
            m_out += ',';
        }
    }

    auto json_writer::_name(wire::field field) -> void {
        _separate();
        m_out += '"';
        m_out += field.name;
        m_out += "\":";
    }

    auto json_writer::text(wire::field field, std::string_view text) -> void {
        _name(field);
        detail::append_json_text(m_out, text);
    }

    auto json_writer::boolean(wire::field field, bool flag) -> void {
        _name(field);
        detail::append_value_text(m_out, flag);
    }

    auto json_writer::integer(wire::field field, std::int64_t number) -> void {
        _name(field);
        m_out += '"';
        detail::append_value_text(m_out, number);
        m_out += '"';
    }

    auto json_writer::enumerator(wire::field field, std::uint32_t number) -> void {
        _name(field);
        detail::append_value_text(m_out, std::uint64_t{number});
    }

    auto json_writer::fixed(wire::field field, std::uint64_t number) -> void {
        _name(field);
        m_out += '"';
        detail::append_value_text(m_out, number);
        m_out += '"';
    }

    auto json_writer::floating(wire::field field, double number) -> void {
        _name(field);
        detail::append_json_number(m_out, number);
    }

    auto json_writer::encoded_message(wire::field field, std::string_view encoded) -> void {
        _name(field);
        m_out += encoded;
    }

    auto json_writer::encoded_item(wire::field /*field*/, std::string_view encoded) -> void {
        _separate();
        m_out += encoded;
    }

    auto json_writer::finish() && -> std::string {
        m_out += '}';
        return std::move(m_out);
    }

    auto read_json_rejections(std::string_view answer) -> std::optional<std::int64_t> {
        const auto parsed = formats::json::parse(answer);
        if (!parsed || parsed->kind() != formats::json::kind::object) {
            return std::nullopt;
        }

        const auto found = parsed->find(wire::partial_success.name, wire::rejected_log_records.name);
        if (!found) {
            return 0;
        }

        const auto text = found->get().as_string();
        if (!text) {
            return found->get().as_integer();
        }

        auto rejections = std::int64_t{};
        const auto* const end = text->data() + text->size();
        const auto read = std::from_chars(text->data(), end, rejections);
        return read.ec == std::errc{} && read.ptr == end ? std::optional{rejections} : std::nullopt;
    }
} // namespace rei::log::detail
