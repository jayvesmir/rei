#pragma once

#include <concepts>
#include <memory>
#include <utility>
#include <variant>

namespace rei::ml::backend {
    template <typename EngineType, typename TicketType> struct submission {
        std::shared_ptr<const EngineType> engine;
        TicketType ticket;
    };

    template <typename EngineType> auto held(EngineType engine) -> std::shared_ptr<const EngineType> {
        return std::make_shared<const EngineType>(std::move(engine));
    }

    template <typename ValueType, typename VariantType> inline constexpr auto is_one_of = false;
    template <typename ValueType, typename... AlternativeTypes>
    inline constexpr auto is_one_of<ValueType, std::variant<AlternativeTypes...>> =
        (... || std::same_as<ValueType, AlternativeTypes>);
} // namespace rei::ml::backend
