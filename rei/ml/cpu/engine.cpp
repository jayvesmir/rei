#include "rei/ml/cpu/engine.hpp"

#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/device.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/engine.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::cpu {
    struct engine::state : backend::engine_state<backend::cpu::device> {
        using engine_state::engine_state;
    };

    engine::engine(std::shared_ptr<engine::state> state) noexcept : m_state(std::move(state)) {}

    auto engine::make(const cpu::engine_options& options) -> std::expected<cpu::engine, rei::error> {
        const auto threads = options.threads.value_or(backend::cpu::fast_cores());
        if (threads == 0) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                "an engine computes on one thread at least, and engine_options::threads is 0",
            });
        }

        auto device = backend::cpu::device{threads, options.prefer};
        if (options.threads && device.threads() < threads) {
            return std::unexpected(rei::error{
                make_error_code(std::errc::resource_unavailable_try_again),
                std::format("the system gives {} of the {} threads that engine_options::threads asks for",
                            device.threads(), threads),
            });
        }

        return cpu::engine{std::make_shared<engine::state>(std::move(device), options)};
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::evaluate(std::span<const ml::array> arrays) const
        -> std::expected<engine::ticket, rei::error> {
        return m_state->evaluate(arrays, {});
    }

    auto engine::evaluate(const ml::array& array) const -> std::expected<engine::ticket, rei::error> {
        return evaluate(std::span{&array, 1});
    }

    auto engine::evaluate(const ml::parameters& parameters) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(ml::detail::arrays_of(parameters));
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
        return m_state->device().name();
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_state->memory();
    }

    auto engine::trim() const -> void {
        m_state->trim();
    }
} // namespace rei::ml::cpu
