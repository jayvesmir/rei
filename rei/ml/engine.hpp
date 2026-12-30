#pragma once

#include <expected>
#include <functional>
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
#include "rei/ml/backend/open.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    class engine {
      private:
        backend::engines m_native;

        explicit engine(backend::engines native) noexcept;

      public:
        class ticket {
          private:
            friend class engine;

            backend::submissions m_native;

            explicit ticket(backend::submissions native) noexcept;

          public:
            template <typename EngineType>
            [[nodiscard]] auto native() const noexcept -> std::optional<typename EngineType::ticket> {
                using submission = backend::submission<EngineType, typename EngineType::ticket>;
                if constexpr (backend::is_one_of<submission, backend::submissions>) {
                    if (const auto* const held = std::get_if<submission>(&m_native)) {
                        return held->ticket;
                    }
                }

                return std::nullopt;
            }
            [[nodiscard]] auto operator co_await() const -> backend::awaiter;
        };

        template <typename EngineType>
            requires backend::is_one_of<std::shared_ptr<const EngineType>, backend::engines>
        explicit engine(EngineType native) : m_native(backend::held(std::move(native))) {}

        static auto make(const ml::engine_options& options = {}) -> std::expected<ml::engine, rei::error>;

        [[nodiscard]] auto evaluate(std::initializer_list<ml::array> arrays) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(std::span<const ml::array> arrays) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(const ml::array& array) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(const ml::parameters& parameters) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto wait(const engine::ticket& ticket) const -> std::expected<void, rei::error>;
        auto wait(const engine::ticket& ticket, ml::wait_handler then) const -> void;
        [[nodiscard]] auto done(const engine::ticket& ticket) const noexcept -> bool;
        [[nodiscard]] auto read(const ml::array& array) const -> std::expected<ml::tensor, rei::error>;
        [[nodiscard]] auto read(const ml::parameters& parameters) const
            -> std::expected<ml::model, rei::error>;
        auto read(const ml::array& array, ml::read_handler then) const -> void;

        [[nodiscard]] auto path(const ml::array& array) const -> std::optional<ml::path>;
        [[nodiscard]] auto explain(std::initializer_list<ml::array> arrays) const
            -> std::expected<std::vector<ml::engine_step>, rei::error>;
        [[nodiscard]] auto explain(std::span<const ml::array> arrays) const
            -> std::expected<std::vector<ml::engine_step>, rei::error>;
        [[nodiscard]] auto device_name() const -> std::string_view;
        [[nodiscard]] auto memory() const -> ml::engine_memory;
        auto trim() const -> void;

        template <typename EngineType>
        [[nodiscard]] auto native() const noexcept
            -> std::optional<std::reference_wrapper<const EngineType>> {
            if constexpr (backend::is_one_of<std::shared_ptr<const EngineType>, backend::engines>) {
                if (const auto* const held = std::get_if<std::shared_ptr<const EngineType>>(&m_native)) {
                    return **held;
                }
            }

            return std::nullopt;
        }
    };
} // namespace rei::ml
