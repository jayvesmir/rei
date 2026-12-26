#pragma once

#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/awaiter.hpp"
#include "rei/ml/backend/open.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    class engine {
      private:
        std::shared_ptr<const backend::engine> m_native;

      public:
        class ticket {
          private:
            friend class engine;

            std::shared_ptr<const backend::engine> m_engine;
            backend::ticket m_native;

            ticket(std::shared_ptr<const backend::engine> engine, backend::ticket native) noexcept;

          public:
            [[nodiscard]] auto native() const noexcept -> backend::ticket;
            [[nodiscard]] auto operator co_await() const -> backend::awaiter;
        };

        explicit engine(backend::engine native);

        static auto make(const ml::engine_options& options = {}) -> std::expected<ml::engine, rei::error>;

        [[nodiscard]] auto evaluate(std::initializer_list<ml::array> arrays) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(std::span<const ml::array> arrays) const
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

        [[nodiscard]] auto native() const noexcept -> const backend::engine&;
    };
} // namespace rei::ml
