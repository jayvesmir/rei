#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <system_error>

#include "rei/core/error.hpp"
#include "rei/ml/backend/memory.hpp"

namespace rei::ml::backend {
    enum class use : std::uint8_t { arrays, numbers, workspaces, readbacks };

    struct lender {
        std::function<auto(std::uint64_t bytes)->std::expected<backend::lent_memory, rei::error>> lend;
        std::function<auto()->void> pass_ended;
    };

    template <typename DeviceType>
    concept allocates_memory =
        std::movable<typename DeviceType::allocation> && std::copyable<typename DeviceType::ticket> &&
        requires(const DeviceType& device, DeviceType::allocation& allocation,
                 const DeviceType::ticket& ticket, std::uint64_t size, std::span<const std::byte> content) {
            { make_error_code(DeviceType::out_of_memory) } -> std::same_as<std::error_code>;
            { DeviceType::memory_of(allocation) } -> std::same_as<backend::memory>;
            { device.limits() } -> std::same_as<backend::limits>;
            {
                device.allocate(size, backend::use::arrays)
            } -> std::same_as<std::expected<typename DeviceType::allocation, rei::error>>;
            { device.write(allocation, content) } -> std::same_as<std::expected<void, rei::error>>;
            { device.done(ticket) } -> std::same_as<bool>;
            { device.collect() } -> std::same_as<void>;
        };
} // namespace rei::ml::backend
