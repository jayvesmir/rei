#include "rei/ml/engine.hpp"

#include <concepts>
#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/native.hpp"
#include "rei/ml/backend/open.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    static_assert(std::same_as<backend::ticket, backend::engine::ticket>);

    engine::engine(backend::engine native)
        : m_native(std::make_shared<const backend::engine>(std::move(native))) {}

    auto engine::make(const ml::engine_options& options) -> std::expected<ml::engine, rei::error> {
        return backend::open(options).transform(
            [](backend::engine native) -> ml::engine { return ml::engine{std::move(native)}; });
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays) const
        -> std::expected<engine::ticket, rei::error> {
        return m_native->evaluate(arrays);
    }

    auto engine::evaluate(std::span<const ml::array> arrays) const
        -> std::expected<engine::ticket, rei::error> {
        return m_native->evaluate(arrays);
    }

    auto engine::wait(engine::ticket ticket) const -> std::expected<void, rei::error> {
        return m_native->wait(ticket);
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        return m_native->read(array);
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        return m_native->path(array);
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return m_native->explain(arrays);
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return m_native->explain(arrays);
    }

    auto engine::device_name() const -> std::string_view {
        return m_native->device_name();
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_native->memory();
    }

    auto engine::trim() const -> void {
        m_native->trim();
    }

    auto engine::native() const noexcept -> const backend::engine& {
        return *m_native;
    }
} // namespace rei::ml
