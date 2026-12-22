#include <concepts>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include "rei/log/detail/text.hpp"
#include "rei/log/format.hpp"
#include "rei/log/format/render.hpp"
#include "rei/log/record.hpp"

namespace rei::log {
    namespace detail {
        namespace {
            auto append_value(std::string& out, const log::value& value) -> void {
                std::visit(
                    [&out](const auto& held) -> void {
                        using type = std::remove_cvref_t<decltype(held)>;
                        if constexpr (std::same_as<type, std::string_view>) {
                            detail::append_json_text(out, held);
                        } else if constexpr (std::same_as<type, log::error_value>) {
                            out += R"({"type":")";
                            detail::append_escaped(out, held.code.category().name(), escape_style::json);
                            out += ':';
                            detail::append_value_text(out, std::int64_t{held.code.value()});
                            out += R"(","message":)";
                            detail::append_json_text(out, held.code.message());
                            if (!held.detail.empty()) {
                                out += R"(,"detail":)";
                                detail::append_json_text(out, held.detail);
                            }
                            out += '}';
                        } else if constexpr (std::floating_point<type>) {
                            detail::append_json_number(out, held);
                        } else {
                            detail::append_value_text(out, held);
                        }
                    },
                    value);
            }
        } // namespace

        auto render_json(const log::record& record, std::string& out) -> void {
            out += R"({"time":")";
            detail::append_timestamp(out, record.time, 6);
            out += R"(","level":")";
            out += to_string(record.level);
            out += '"';

            if (record.logger) {
                out += R"(,"logger":)";
                detail::append_json_text(out, *record.logger);
            }
            out += R"(,"message":)";
            detail::append_json_text(out, record.message);

            if (!record.fields.empty()) {
                out += R"(,"fields":)";
                auto before = '{';
                for (const auto& field : record.fields) {
                    out += before;
                    detail::append_json_text(out, field.name);
                    out += ':';
                    append_value(out, field.value);
                    before = ',';
                }
                out += '}';
            }

            if (record.location) {
                out += R"(,"file":)";
                detail::append_json_text(out, record.location->file_name());
                out += R"(,"line":)";
                detail::append_value_text(out, std::uint64_t{record.location->line()});

                const auto function = detail::function_name(record.location->function_name());
                if (!function.empty()) {
                    out += R"(,"function":)";
                    detail::append_json_text(out, function);
                }
            }

            out += R"(,"thread":)";
            detail::append_value_text(out, record.thread);
            out += '}';
        }
    } // namespace detail

    auto json::operator()(const log::record& record) const -> std::string {
        auto line = std::string{};
        detail::render_json(record, line);
        return line;
    }
} // namespace rei::log
