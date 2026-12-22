#include "rei/log/detail/pack.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <source_location>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rei/log/record.hpp"

namespace rei::log::detail {
    namespace {
        struct record_head {
            std::size_t size;
            std::size_t logger_size;
            std::size_t message_size;
            std::size_t fields;
            std::chrono::system_clock::time_point time;
            std::uint64_t thread;
            std::source_location location;
            log::level level;
            log::when_full when_full;
            bool has_logger;
            bool has_location;
        };

        struct field_head {
            std::size_t name_size;
            std::size_t text_size;
            std::error_code code;
            std::uint64_t bits;
            std::uint8_t kind;
            bool in_message;
        };

        static_assert(std::is_trivially_copyable_v<record_head>);
        static_assert(std::is_trivially_copyable_v<field_head>);

        auto text_of(const log::value& value) noexcept -> std::string_view {
            if (const auto* const text = std::get_if<std::string_view>(&value)) {
                return *text;
            }
            if (const auto* const failed = std::get_if<log::error_value>(&value)) {
                return failed->detail;
            }

            return {};
        }

        template <std::size_t Kind = 0>
        auto value_of(const field_head& head, std::string_view text) noexcept -> log::value {
            if constexpr (Kind == std::variant_size_v<log::value>) {
                std::unreachable();
            } else {
                if (head.kind != Kind) {
                    return value_of<Kind + 1>(head, text);
                }

                using held = std::variant_alternative_t<Kind, log::value>;
                if constexpr (std::is_same_v<held, std::string_view>) {
                    return text;
                } else if constexpr (std::is_same_v<held, log::error_value>) {
                    return log::error_value{.code = head.code, .detail = text};
                } else {
                    auto number = held{};
                    std::memcpy(&number, &head.bits, sizeof(number));
                    return number;
                }
            }
        }
    } // namespace

    auto packed_size(const log::record& record) noexcept -> std::size_t {
        auto size = sizeof(record_head) + record.logger.value_or("").size() + record.message.size();
        for (const auto& field : record.fields) {
            size += sizeof(field_head) + field.name.size() + text_of(field.value).size();
        }

        return size;
    }

    auto pack(const log::record& record, std::span<std::byte> out) noexcept -> void {
        const auto put = [&out](const void* from, std::size_t size) -> void {
            if (size != 0) {
                std::memcpy(out.data(), from, size);
                out = out.subspan(size);
            }
        };

        const auto logger = record.logger.value_or("");
        const auto head = record_head{
            .size = packed_size(record),
            .logger_size = logger.size(),
            .message_size = record.message.size(),
            .fields = record.fields.size(),
            .time = record.time,
            .thread = record.thread,
            .location = record.location.value_or(std::source_location{}),
            .level = record.level,
            .when_full = record.when_full,
            .has_logger = record.logger.has_value(),
            .has_location = record.location.has_value(),
        };
        put(&head, sizeof(head));
        put(logger.data(), logger.size());
        put(record.message.data(), record.message.size());

        for (const auto& field : record.fields) {
            const auto text = text_of(field.value);
            auto each = field_head{
                .name_size = field.name.size(),
                .text_size = text.size(),
                .code = {},
                .bits = 0,
                .kind = static_cast<std::uint8_t>(field.value.index()),
                .in_message = field.in_message,
            };
            std::visit(
                [&each](const auto& held) -> void {
                    using type = std::remove_cvref_t<decltype(held)>;
                    if constexpr (std::is_same_v<type, log::error_value>) {
                        each.code = held.code;
                    } else if constexpr (std::is_arithmetic_v<type>) {
                        std::memcpy(&each.bits, &held, sizeof(held));
                    }
                },
                field.value);
            put(&each, sizeof(each));
            put(field.name.data(), field.name.size());
            put(text.data(), text.size());
        }
    }

    auto unpack(std::span<const std::byte> bytes, std::vector<log::named_value>& fields) -> detail::unpacked {
        const auto take = [&bytes](std::size_t size) -> std::string_view {
            const auto taken = std::string_view{reinterpret_cast<const char*>(bytes.data()), size};
            bytes = bytes.subspan(size);
            return taken;
        };

        auto head = record_head{};
        std::memcpy(&head, take(sizeof(head)).data(), sizeof(head));
        const auto logger = take(head.logger_size);
        const auto message = take(head.message_size);

        fields.clear();
        fields.reserve(head.fields);
        for (auto i = 0uz; i < head.fields; i++) {
            auto each = field_head{};
            std::memcpy(&each, take(sizeof(each)).data(), sizeof(each));
            const auto name = take(each.name_size);
            const auto text = take(each.text_size);
            fields.push_back({
                .name = name,
                .value = value_of(each, text),
                .in_message = each.in_message,
            });
        }

        return {
            .record =
                {
                    .time = head.time,
                    .level = head.level,
                    .logger = head.has_logger ? std::optional{logger} : std::nullopt,
                    .message = message,
                    .fields = fields,
                    .location = head.has_location ? std::optional{head.location} : std::nullopt,
                    .thread = head.thread,
                    .when_full = head.when_full,
                },
            .size = head.size,
        };
    }
} // namespace rei::log::detail
