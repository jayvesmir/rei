#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/formats/json.hpp"

namespace rei::log::tests {
    struct proto_field {
        std::uint32_t number;
        std::string_view name;
        std::string_view type;
        bool repeated{};
    };

    using proto_message = std::vector<proto_field>;

    inline const auto proto_messages = std::map<std::string_view, proto_message>{
        {
            "ExportLogsServiceRequest",
            {
                {.number = 1, .name = "resourceLogs", .type = "ResourceLogs", .repeated = true},
            },
        },
        {
            "ResourceLogs",
            {
                {.number = 1, .name = "resource", .type = "Resource"},
                {.number = 2, .name = "scopeLogs", .type = "ScopeLogs", .repeated = true},
                {.number = 3, .name = "schemaUrl", .type = "string"},
            },
        },
        {
            "Resource",
            {
                {.number = 1, .name = "attributes", .type = "KeyValue", .repeated = true},
                {.number = 2, .name = "droppedAttributesCount", .type = "uint32"},
            },
        },
        {
            "ScopeLogs",
            {
                {.number = 1, .name = "scope", .type = "InstrumentationScope"},
                {.number = 2, .name = "logRecords", .type = "LogRecord", .repeated = true},
                {.number = 3, .name = "schemaUrl", .type = "string"},
            },
        },
        {
            "InstrumentationScope",
            {
                {.number = 1, .name = "name", .type = "string"},
                {.number = 2, .name = "version", .type = "string"},
                {.number = 3, .name = "attributes", .type = "KeyValue", .repeated = true},
                {.number = 4, .name = "droppedAttributesCount", .type = "uint32"},
            },
        },
        {
            "LogRecord",
            {
                {.number = 1, .name = "timeUnixNano", .type = "fixed64"},
                {.number = 2, .name = "severityNumber", .type = "enum"},
                {.number = 3, .name = "severityText", .type = "string"},
                {.number = 5, .name = "body", .type = "AnyValue"},
                {.number = 6, .name = "attributes", .type = "KeyValue", .repeated = true},
                {.number = 7, .name = "droppedAttributesCount", .type = "uint32"},
                {.number = 8, .name = "flags", .type = "fixed32"},
                {.number = 9, .name = "traceId", .type = "bytes"},
                {.number = 10, .name = "spanId", .type = "bytes"},
                {.number = 11, .name = "observedTimeUnixNano", .type = "fixed64"},
                {.number = 12, .name = "eventName", .type = "string"},
            },
        },
        {
            "KeyValue",
            {
                {.number = 1, .name = "key", .type = "string"},
                {.number = 2, .name = "value", .type = "AnyValue"},
            },
        },
        {
            "AnyValue",
            {
                {.number = 1, .name = "stringValue", .type = "string"},
                {.number = 2, .name = "boolValue", .type = "bool"},
                {.number = 3, .name = "intValue", .type = "int64"},
                {.number = 4, .name = "doubleValue", .type = "double"},
                {.number = 5, .name = "arrayValue", .type = "ArrayValue"},
                {.number = 6, .name = "kvlistValue", .type = "KeyValueList"},
                {.number = 7, .name = "bytesValue", .type = "bytes"},
            },
        },
        {"ArrayValue", {{.number = 1, .name = "values", .type = "AnyValue", .repeated = true}}},
        {"KeyValueList", {{.number = 1, .name = "values", .type = "KeyValue", .repeated = true}}},
    };

    inline auto put(formats::json::object& out, const proto_field& field, formats::json::value value)
        -> void {
        if (!field.repeated) {
            EXPECT_FALSE(out.contains(field.name)) << field.name << " twice";
            out.set(field.name, std::move(value));
            return;
        }

        if (!out.contains(field.name)) {
            out.set(field.name, formats::json::array{});
        }
        out.find(field.name)->get().edit_array()->get().push_back(std::move(value));
    }

    inline auto take_bytes(std::string_view& bytes, std::uint64_t size) -> std::string_view {
        EXPECT_LE(size, bytes.size()) << "a field that ends behind its message";
        const auto taken = bytes.substr(0, static_cast<std::size_t>(size));
        bytes.remove_prefix(taken.size());
        return taken;
    }

    inline auto take_varint(std::string_view& bytes) -> std::uint64_t {
        auto number = std::uint64_t{};
        for (auto shift = 0U; shift < 64; shift += 7) {
            const auto taken = take_bytes(bytes, 1);
            const auto byte = taken.empty() ? std::uint8_t{} : static_cast<std::uint8_t>(taken.front());
            number |= std::uint64_t{byte & 0x7FU} << shift;
            if (byte < 0x80) {
                return number;
            }
        }

        ADD_FAILURE() << "a varint of more than ten bytes";
        return number;
    }

    inline auto take_fixed(std::string_view& bytes, std::size_t size) -> std::uint64_t {
        auto number = std::uint64_t{};
        for (auto shift = 0U; const auto unit : take_bytes(bytes, size)) {
            number |= std::uint64_t{static_cast<std::uint8_t>(unit)} << shift;
            shift += 8;
        }

        return number;
    }

    inline auto wire_type_of(std::string_view type) -> std::uint32_t {
        if (type == "fixed64" || type == "double") {
            return 1;
        }
        if (type == "string" || type == "bytes" || proto_messages.contains(type)) {
            return 2;
        }

        return type == "fixed32" ? 5 : 0;
    }

    inline auto read_protobuf(std::string_view message, std::string_view bytes) -> formats::json::value;

    inline auto read_protobuf_value(std::string_view type, std::string_view& bytes) -> formats::json::value {
        if (type == "bool") {
            return take_varint(bytes) != 0;
        }
        if (type == "int64") {
            return std::to_string(static_cast<std::int64_t>(take_varint(bytes)));
        }
        if (type == "fixed64") {
            return std::to_string(take_fixed(bytes, sizeof(std::uint64_t)));
        }
        if (type == "fixed32") {
            return take_fixed(bytes, sizeof(std::uint32_t));
        }
        if (type == "double") {
            const auto number = std::bit_cast<double>(take_fixed(bytes, sizeof(double)));
            if (std::isnan(number)) {
                return "NaN";
            }
            if (std::isinf(number)) {
                return number > 0 ? "Infinity" : "-Infinity";
            }

            return number;
        }
        if (wire_type_of(type) == 0) {
            return take_varint(bytes);
        }

        const auto content = take_bytes(bytes, take_varint(bytes));
        return proto_messages.contains(type) ? read_protobuf(type, content) : content;
    }

    inline auto read_protobuf(std::string_view message, std::string_view bytes) -> formats::json::value {
        const auto& fields = proto_messages.at(message);
        auto out = formats::json::object{};
        while (!bytes.empty()) {
            const auto tag = take_varint(bytes);
            const auto field = std::ranges::find(fields, tag >> 3, &proto_field::number);
            if (field == fields.end() || (tag & 7) != wire_type_of(field->type)) {
                ADD_FAILURE() << message << " has no field " << (tag >> 3) << " of wire type " << (tag & 7);
                break;
            }

            put(out, *field, read_protobuf_value(field->type, bytes));
        }

        return out;
    }

    inline auto read_json(std::string_view message, const formats::json::value& written)
        -> formats::json::value;

    inline auto read_json_value(std::string_view type, const formats::json::value& written)
        -> formats::json::value {
        if (proto_messages.contains(type)) {
            return read_json(type, written);
        }
        if (type == "bool") {
            EXPECT_TRUE(written.as_boolean()) << "a bool that is none";
        } else if (type == "double" && !written.as_string()) {
            EXPECT_TRUE(written.as_floating()) << "a double that is neither a number nor text";
            return written.as_floating().value_or(0);
        } else if (type == "enum" || type == "uint32" || type == "fixed32") {
            EXPECT_TRUE(written.as_unsigned()) << type << " that is no number";
        } else {
            EXPECT_TRUE(written.as_string()) << type << " that is no text";
        }

        return written;
    }

    inline auto read_json(std::string_view message, const formats::json::value& written)
        -> formats::json::value {
        auto out = formats::json::object{};
        const auto members = written.as_object();
        if (!members) {
            ADD_FAILURE() << message << " that is no object";
            return out;
        }

        const auto& fields = proto_messages.at(message);
        for (const auto& [name, value] : members->get()) {
            const auto field = std::ranges::find(fields, name, &proto_field::name);
            if (field == fields.end() || value.as_array().has_value() != field->repeated) {
                ADD_FAILURE() << message << " has no field " << name << " of this shape";
            } else if (!field->repeated) {
                put(out, *field, read_json_value(field->type, value));
            } else {
                for (const auto& item : *value.as_array()) {
                    put(out, *field, read_json_value(field->type, item));
                }
            }
        }

        return out;
    }
} // namespace rei::log::tests
