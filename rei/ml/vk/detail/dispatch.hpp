#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>

#include "rei/core/error.hpp"

namespace rei::ml::vk::detail {
    using recorded = std::expected<void, rei::error>;

    struct memory {
        std::shared_ptr<const void> owner{};
        std::uintptr_t handle{};
        std::uint64_t size{};
    };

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
        std::reference_wrapper<const detail::memory> memory;
        std::uint64_t offset;
        std::uint64_t size;
    };

    struct program {
        std::string_view kernel;
        std::uint32_t variant;
        std::span<const detail::constant> constants;
        std::optional<std::uint32_t> lanes{};
    };

    struct dispatch {
        detail::program program;
        std::span<const detail::bound_memory> arrays;
        std::span<const std::byte> pushed;
        std::array<std::uint32_t, 3> groups;
    };

    struct lent_memory {
        detail::memory memory;
        std::uint64_t begin{};
    };

    template <typename TargetType>
    concept runs_kernels =
        requires(TargetType& target, const detail::dispatch& dispatch, std::uint64_t bytes) {
            { target.lend(bytes) } -> std::same_as<std::expected<detail::lent_memory, rei::error>>;
            { target.run(dispatch) } -> std::same_as<detail::recorded>;
            { target.wait_for_writes() } -> std::same_as<void>;
        };
} // namespace rei::ml::vk::detail
