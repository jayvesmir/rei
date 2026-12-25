#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include "rei/core/error.hpp"
#include "rei/ml/backend/memory.hpp"

namespace rei::ml::backend {
    struct threads {
        std::uint32_t width;
        std::uint32_t height;
        std::uint32_t depth;
    };

    struct constant {
        std::uint32_t id;
        std::uint32_t bits;

        template <typename ValueType>
            requires(std::same_as<ValueType, bool> ||
                     (std::is_arithmetic_v<ValueType> && sizeof(ValueType) == sizeof(std::uint32_t)))
        constexpr constant(std::uint32_t number, ValueType value) noexcept : id(number) {
            if constexpr (std::same_as<ValueType, bool>) {
                bits = value ? 1U : 0U;
            } else {
                bits = std::bit_cast<std::uint32_t>(value);
            }
        }
    };

    struct bound_memory {
        std::reference_wrapper<const backend::memory> memory;
        std::uint64_t offset;
        std::uint64_t size;
    };

    struct program {
        std::string_view kernel;
        std::uint32_t variant;
        std::span<const backend::constant> constants;
        std::optional<std::uint32_t> lanes{};
    };

    auto write_key(const backend::program& program, std::string& key) -> void;
    [[nodiscard]] auto name_of(const backend::program& program) -> std::string;

    struct dispatch {
        backend::program program;
        std::span<const backend::bound_memory> arrays;
        std::span<const std::byte> pushed;
        std::array<std::uint32_t, 3> groups;
    };

    template <typename TargetType>
    concept runs_kernels =
        requires(TargetType& target, const backend::dispatch& dispatch, std::uint64_t bytes) {
            { target.lend(bytes) } -> std::same_as<std::expected<backend::lent_memory, rei::error>>;
            { target.run(dispatch) } -> std::same_as<backend::recorded>;
            { target.wait_for_writes() } -> std::same_as<void>;
        };
} // namespace rei::ml::backend
