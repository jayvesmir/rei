#include "rei/ml/metal/engine.hpp"

#include <cstdint>
#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/engine.hpp"
#include "rei/ml/backend/metal/device.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::metal {
    using ml::detail::operation;

    struct engine::state : backend::engine_state<backend::metal::device> {
        using engine_state::engine_state;
    };

    engine::engine(std::shared_ptr<engine::state> state) noexcept : m_state(std::move(state)) {}

    auto engine::make(const gpu::metal::device& device, const metal::engine_options& options)
        -> std::expected<metal::engine, rei::error> {
        return backend::metal::device::make(device, options)
            .transform([&](backend::metal::device made) -> metal::engine {
                return metal::engine{std::make_shared<engine::state>(std::move(made), options)};
            });
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays,
                          std::initializer_list<engine::ticket> after) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(std::span{arrays.begin(), arrays.size()}, after);
    }

    auto engine::evaluate(std::span<const ml::array> arrays,
                          std::initializer_list<engine::ticket> after) const
        -> std::expected<engine::ticket, rei::error> {
        return m_state->evaluate(arrays, {after.begin(), after.size()});
    }

    auto engine::evaluate(const ml::array& array, std::initializer_list<engine::ticket> after) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(std::span{&array, 1}, after);
    }

    auto engine::evaluate(const ml::parameters& parameters, std::initializer_list<engine::ticket> after) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(ml::detail::arrays_of(parameters), after);
    }

    auto engine::wait(engine::ticket ticket) const -> std::expected<void, rei::error> {
        return m_state->wait(ticket);
    }

    auto engine::wait(engine::ticket ticket, ml::wait_handler then) const -> void {
        m_state->wait(ticket, std::move(then));
    }

    auto engine::done(engine::ticket ticket) const noexcept -> bool {
        return m_state->done(ticket);
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        return m_state->read(array);
    }

    auto engine::read(const ml::parameters& parameters) const -> std::expected<ml::model, rei::error> {
        return m_state->read(parameters);
    }

    auto engine::read(const ml::array& array, ml::read_handler then) const -> void {
        m_state->read(array, std::move(then));
    }

    auto engine::wrap(std::shared_ptr<const gpu::metal::buffer> buffer, ml::dtype dtype, ml::shape shape,
                      std::uint64_t offset, std::source_location location) const -> ml::array {
        auto made = operation::make(ml::detail::nodes::leaf{}, {}, dtype, std::move(shape), location);
        if (made.error()) {
            return made;
        }
        if (!buffer) {
            return operation::failed(
                ml::detail::error_of(made, ml::error_code::invalid_argument, "there is no buffer to wrap"));
        }

        const auto owner = std::make_shared<const backend::metal::device::allocation>(
            backend::metal::allocation{.buffer = std::move(buffer)});
        auto memory = backend::metal::device::memory_of(*owner);
        memory.owner = owner;

        return m_state->wrap(std::move(made), std::move(memory), offset);
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        return m_state->path(array);
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return explain(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return m_state->explain(arrays);
    }

    auto engine::device_name() const -> std::string_view {
        return m_state->device().native().name();
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_state->memory();
    }

    auto engine::trim() const -> void {
        m_state->trim();
    }
} // namespace rei::ml::metal
