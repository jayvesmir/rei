#include "rei/log/detail/compose.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/log/detail/deliver.hpp"
#include "rei/log/detail/pack.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/format_string.hpp"
#include "rei/log/record.hpp"

namespace rei::log::detail {
    namespace {
        inline constexpr auto stack_size = 2'048uz;
        inline constexpr auto usual_text_size = 512uz;
        inline constexpr auto longest_number = 32uz;

        inline constexpr auto every_char = [] -> std::array<char, 256> {
            auto all = std::array<char, 256>{};
            for (auto i = 0uz; i < all.size(); i++) {
                all[i] = static_cast<char>(i);
            }
            return all;
        }();

        struct shown_field {
            std::string_view name;
            std::size_t argument{};
            std::size_t from{};
            std::size_t size{};
            bool in_message{};
        };

        auto append_number(std::pmr::string& out, auto number) -> void {
            auto digits = std::array<char, longest_number>{};
            const auto end = std::to_chars(digits.data(), digits.data() + digits.size(), number).ptr;
            out += std::string_view{digits.data(), end};
        }

        auto append_literal(std::pmr::string& out, std::string_view text, bool escaped) -> void {
            while (escaped) {
                const auto brace = text.find_first_of("{}");
                if (brace == std::string_view::npos) {
                    break;
                }
                out += text.substr(0, brace + 1);
                text.remove_prefix(brace + 2);
            }
            out += text;
        }

        auto append_formatted(std::pmr::string& out, std::string_view spec, std::size_t argument,
                              std::format_args values) -> void {
            auto numbered = std::pmr::string{out.get_allocator()};
            detail::write_numbered_hole(std::back_inserter(numbered), spec, argument);
            std::vformat_to(std::back_inserter(out), numbered, values);
        }

        auto plain_value(std::format_args values, std::size_t argument) -> std::optional<log::value> {
            return std::visit_format_arg(
                [](const auto& held) -> std::optional<log::value> {
                    using type = std::remove_cvref_t<decltype(held)>;
                    if constexpr (std::same_as<type, bool> || std::same_as<type, float>) {
                        return held;
                    } else if constexpr (std::same_as<type, char>) {
                        return std::string_view{every_char}.substr(static_cast<std::uint8_t>(held), 1);
                    } else if constexpr (std::floating_point<type>) {
                        return static_cast<double>(held);
                    } else if constexpr (std::integral<type> && sizeof(type) <= sizeof(std::int64_t)) {
                        return std::conditional_t<std::is_signed_v<type>, std::int64_t, std::uint64_t>{held};
                    } else if constexpr (std::convertible_to<type, std::string_view>) {
                        return std::string_view{held};
                    } else {
                        return std::nullopt;
                    }
                },
                values.get(argument));
        }

        auto append_value(std::pmr::string& out, std::size_t argument, std::format_args values) -> void {
            const auto written = std::visit_format_arg(
                [&out](const auto& held) -> bool {
                    using type = std::remove_cvref_t<decltype(held)>;
                    if constexpr (std::same_as<type, bool>) {
                        out += held ? "true" : "false";
                    } else if constexpr (std::same_as<type, char>) {
                        out += held;
                    } else if constexpr (std::integral<type> && sizeof(type) <= sizeof(std::int64_t)) {
                        append_number(out, held);
                    } else if constexpr (std::same_as<type, float> || std::same_as<type, double>) {
                        if (!std::isfinite(held)) {
                            return false;
                        }
                        append_number(out, held);
                    } else if constexpr (std::convertible_to<type, std::string_view>) {
                        out += std::string_view{held};
                    } else {
                        return false;
                    }

                    return true;
                },
                values.get(argument));

            if (!written) {
                append_formatted(out, {}, argument, values);
            }
        }

        template <typename Finish>
        auto complete(log::record record, std::uint64_t skipped, const detail::site& site,
                      std::span<const detail::hole> holes, const detail::arguments& arguments,
                      const Finish& finish) -> void {
            record.location = site.location;

            std::array<std::byte, stack_size> stack;
            auto arena = std::pmr::monotonic_buffer_resource{stack.data(), stack.size(),
                                                             std::pmr::new_delete_resource()};
            auto text = std::pmr::string{&arena};
            text.reserve(usual_text_size);
            auto shown = std::pmr::vector<shown_field>{&arena};
            shown.reserve(holes.size() + arguments.field_names.size());

            auto from = 0uz;
            for (const auto& hole : holes) {
                append_literal(text, site.text.substr(from, hole.open - from), site.escaped);
                from = hole.close + 1uz;

                const auto begin = text.size();
                if (hole.colon == hole.close) {
                    append_value(text, hole.argument, arguments.values);
                } else {
                    append_formatted(text, site.text.substr(hole.colon, hole.close - hole.colon),
                                     hole.argument, arguments.values);
                }
                if (hole.colon > hole.open + 1) {
                    shown.push_back({
                        .name = site.text.substr(hole.open + 1uz, hole.colon - hole.open - 1uz),
                        .argument = hole.argument,
                        .from = begin,
                        .size = text.size() - begin,
                        .in_message = true,
                    });
                }
            }
            append_literal(text, site.text.substr(from), site.escaped);
            const auto message_size = text.size();

            for (auto i = 0uz; i < arguments.field_names.size(); i++) {
                const auto argument = arguments.first_field + i;
                const auto begin = text.size();
                if (!plain_value(arguments.values, argument)) {
                    append_formatted(text, {}, argument, arguments.values);
                }
                shown.push_back({
                    .name = arguments.field_names[i],
                    .argument = argument,
                    .from = begin,
                    .size = text.size() - begin,
                });
            }

            auto fields = std::pmr::vector<log::named_value>{&arena};
            fields.reserve(record.fields.size() + shown.size() + 1);
            fields.assign(record.fields.begin(), record.fields.end());
            const auto put = [&fields](const log::named_value& field) -> void {
                const auto same = std::ranges::find(fields, field.name, &log::named_value::name);
                if (same == fields.end()) {
                    fields.push_back(field);
                } else {
                    *same = field;
                }
            };
            for (const auto& field : shown) {
                auto value = plain_value(arguments.values, field.argument)
                                 .value_or(std::string_view{text}.substr(field.from, field.size));
                if (!arguments.errors.empty() && arguments.errors[field.argument]) {
                    value = *arguments.errors[field.argument];
                }
                put({.name = field.name, .value = value, .in_message = field.in_message});
            }
            if (skipped > 0) {
                put({.name = "skipped", .value = skipped});
            }

            record.message = std::string_view{text}.substr(0, message_size);
            record.fields = fields;
            finish(record);
        }
    } // namespace

    auto compose(const detail::draft& draft, const detail::site& site, std::span<const detail::hole> holes,
                 const detail::arguments& arguments) -> void {
        complete(draft.record, draft.skipped, site, holes, arguments,
                 [&draft](const log::record& completed) -> void {
                     detail::deliver(draft.sinks, completed, draft.on_error);
                 });
    }

    auto fail_message(const detail::draft& draft, const detail::site& site) noexcept -> void {
        detail::fail(rei::error{log::error_code::message_failed, std::string{site.text}, site.location},
                     draft.on_error);
    }

    auto keep(std::span<const log::named_value> kept, const detail::arguments& arguments)
        -> std::shared_ptr<const detail::kept_fields> {
        auto made = std::make_shared<detail::kept_fields>();
        complete({.fields = kept}, 0, {}, {}, arguments, [&made](const log::record& completed) -> void {
            made->bytes.resize(detail::packed_size(completed));
            detail::pack(completed, made->bytes);
            [[maybe_unused]] const auto unpacked = detail::unpack(made->bytes, made->fields);
        });
        return made;
    }
} // namespace rei::log::detail
