#include "rei/ml/engine.hpp"

#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/awaiter.hpp"
#include "rei/ml/backend/engines.hpp"
#include "rei/ml/backend/native.hpp"
#include "rei/ml/backend/open.hpp"
#include "rei/ml/cpu/engine.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    namespace {
        auto open_cpu(const ml::engine_options& options) -> std::expected<backend::engines, rei::error> {
            const auto given = ml::cpu::engine_options{
                .fuse = options.fuse,
                .prefer = options.prefer,
                .memory_limit = options.memory_limit,
                .overwrite_freed = options.overwrite_freed,
            };
            return ml::cpu::engine::make(given).transform(&backend::held<ml::cpu::engine>);
        }
    } // namespace

    engine::ticket::ticket(backend::submissions native) noexcept : m_native(std::move(native)) {}

    auto engine::ticket::operator co_await() const -> backend::awaiter {
        return std::visit(
            [](const auto& native) -> backend::awaiter {
                return backend::awaited(native.engine, native.ticket);
            },
            m_native);
    }

    engine::engine(backend::engines native) noexcept : m_native(std::move(native)) {}

    auto engine::make(const ml::engine_options& options) -> std::expected<ml::engine, rei::error> {
        const auto kind = options.kind.value_or(backend::own_kind);
        if (kind != ml::engine_kind::cpu && kind != backend::own_kind) {
            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                std::format("this build has no {0} engine, --@rei//rei/ml:backend={0} makes one that has",
                            ml::to_string(kind)),
            });
        }

        return (kind == ml::engine_kind::cpu ? open_cpu(options) : backend::open_gpu(options))
            .transform([](backend::engines native) -> ml::engine { return ml::engine{std::move(native)}; });
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::evaluate(std::span<const ml::array> arrays) const
        -> std::expected<engine::ticket, rei::error> {
        return std::visit(
            [&]<typename EngineType>(const std::shared_ptr<const EngineType>& native)
                -> std::expected<engine::ticket, rei::error> {
                using native_ticket = EngineType::ticket;
                return native->evaluate(arrays).transform([&](const native_ticket& ticket) -> engine::ticket {
                    return engine::ticket{backend::submission<EngineType, native_ticket>{native, ticket}};
                });
            },
            m_native);
    }

    auto engine::evaluate(const ml::array& array) const -> std::expected<engine::ticket, rei::error> {
        return evaluate(std::span{&array, 1});
    }

    auto engine::evaluate(const ml::parameters& parameters) const
        -> std::expected<engine::ticket, rei::error> {
        return evaluate(ml::detail::arrays_of(parameters));
    }

    auto engine::wait(const engine::ticket& ticket) const -> std::expected<void, rei::error> {
        return std::visit(
            [&](const auto& native) -> std::expected<void, rei::error> {
                return native.engine->wait(native.ticket);
            },
            ticket.m_native);
    }

    auto engine::wait(const engine::ticket& ticket, ml::wait_handler then) const -> void {
        std::visit([&](const auto& native) -> void { native.engine->wait(native.ticket, std::move(then)); },
                   ticket.m_native);
    }

    auto engine::done(const engine::ticket& ticket) const noexcept -> bool {
        return std::visit([&](const auto& native) -> bool { return native.engine->done(native.ticket); },
                          ticket.m_native);
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        return std::visit(
            [&](const auto& native) -> std::expected<ml::tensor, rei::error> { return native->read(array); },
            m_native);
    }

    auto engine::read(const ml::parameters& parameters) const -> std::expected<ml::model, rei::error> {
        return std::visit(
            [&](const auto& native) -> std::expected<ml::model, rei::error> {
                return native->read(parameters);
            },
            m_native);
    }

    auto engine::read(const ml::array& array, ml::read_handler then) const -> void {
        std::visit([&](const auto& native) -> void { native->read(array, std::move(then)); }, m_native);
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        return std::visit([&](const auto& native) -> std::optional<ml::path> { return native->path(array); },
                          m_native);
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return explain(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return std::visit(
            [&](const auto& native) -> std::expected<std::vector<ml::engine_step>, rei::error> {
                return native->explain(arrays);
            },
            m_native);
    }

    auto engine::device_name() const -> std::string_view {
        return std::visit([&](const auto& native) -> std::string_view { return native->device_name(); },
                          m_native);
    }

    auto engine::memory() const -> ml::engine_memory {
        return std::visit([&](const auto& native) -> ml::engine_memory { return native->memory(); },
                          m_native);
    }

    auto engine::trim() const -> void {
        std::visit([&](const auto& native) -> void { native->trim(); }, m_native);
    }
} // namespace rei::ml
