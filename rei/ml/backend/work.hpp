#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend {
    enum class use : std::uint8_t { arrays, numbers, workspaces, readbacks };

    struct lender {
        std::function<auto(std::uint64_t bytes)->std::expected<backend::lent_memory, rei::error>> lend;
        std::function<auto()->void> pass_ended;
        std::function<auto(std::uint64_t bytes)->std::expected<backend::memory, rei::error>> lend_alone;
    };

    using constant_reader =
        std::function<auto(const ml::array& array)->std::expected<ml::tensor, rei::error>>;

    struct work {
        std::reference_wrapper<const ml::array> array;
        std::reference_wrapper<const ml::detail::node> node;
        std::reference_wrapper<const backend::choice> choice;
        std::span<const backend::tensor> reads;
        std::span<const backend::tensor> results;
        std::optional<backend::tail> tail{};
        std::span<const backend::link> chain{};
        std::span<const backend::product> sum{};
        std::optional<std::reference_wrapper<const backend::group>> group{};
    };

    template <typename DeviceType>
    concept allocates_memory =
        std::movable<typename DeviceType::allocation> && std::copyable<typename DeviceType::ticket> &&
        requires(const DeviceType& device, DeviceType::allocation& allocation,
                 const DeviceType::ticket& ticket, std::uint64_t size) {
            { make_error_code(DeviceType::out_of_memory) } -> std::same_as<std::error_code>;
            { DeviceType::memory_of(allocation) } -> std::same_as<backend::memory>;
            { device.limits() } -> std::same_as<backend::limits>;
            {
                device.allocate(size, backend::use::arrays)
            } -> std::same_as<std::expected<typename DeviceType::allocation, rei::error>>;
            { device.done(ticket) } -> std::same_as<bool>;
            { device.collect() } -> std::same_as<void>;
        };

    template <typename DeviceType>
    concept moves_bytes =
        requires(DeviceType::allocation& allocation, std::span<const std::byte> content,
                 const backend::memory& memory, std::uint64_t offset, std::span<std::byte> into) {
            { DeviceType::write(allocation, content) } -> std::same_as<std::expected<void, rei::error>>;
            { DeviceType::read(memory, offset, into) } -> std::same_as<std::expected<void, rei::error>>;
        };

    template <typename RecordingType>
    concept records_steps =
        std::movable<RecordingType> &&
        requires(RecordingType& recording, const RecordingType& recorded, const backend::work& work,
                 const backend::tensor& tensor, std::span<const backend::tensor> tensors) {
            { recording.ready(tensors) } -> std::same_as<void>;
            { recording.compute(work) } -> std::same_as<backend::recorded>;
            { recording.copy(tensor, tensor) } -> std::same_as<backend::recorded>;
            { recorded.dispatches() } -> std::same_as<std::size_t>;
        };

    template <typename RecordingType>
    concept records_uploads = requires(RecordingType& recording, const backend::memory& memory,
                                       std::span<const std::byte> content) {
        { recording.upload(memory, content) } -> std::same_as<void>;
    };

    template <typename DeviceType>
    concept makes_programs =
        requires(DeviceType& device, const backend::plan& plan, const backend::constant_reader& read) {
            { device.make_programs(plan, read) } -> std::same_as<bool>;
        };

    template <typename DeviceType>
    concept runs_steps =
        backend::allocates_memory<DeviceType> && backend::records_steps<typename DeviceType::recording> &&
        std::default_initializable<typename DeviceType::ticket> &&
        requires(DeviceType& device, const DeviceType& asked, const ml::array& array, backend::plan& plan,
                 backend::lender lender, DeviceType::recording recording, const DeviceType::ticket& ticket,
                 std::span<const typename DeviceType::ticket> after) {
            { asked.choose(array) } -> std::same_as<backend::chosen>;
            { asked.join(plan) } -> std::same_as<void>;
            {
                device.record(std::string_view{}, std::move(lender))
            } -> std::same_as<typename DeviceType::recording>;
            {
                device.submit(std::move(recording), after)
            } -> std::same_as<std::expected<typename DeviceType::ticket, rei::error>>;
            { asked.wait(ticket) } -> std::same_as<std::expected<void, rei::error>>;
        };
} // namespace rei::ml::backend
