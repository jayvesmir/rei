#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::cpu {
    struct engine_options {
        bool fuse{true};
        ml::preference prefer{ml::preference::speed};
        std::optional<std::uint64_t> memory_limit{};
        bool overwrite_freed{false};
        std::optional<std::size_t> threads{};
    };

    class engine {
      private:
        struct state;

        std::shared_ptr<engine::state> m_state;

        explicit engine(std::shared_ptr<engine::state> state) noexcept;

      public:
        using ticket = std::monostate;

        [[nodiscard]] static auto make(const cpu::engine_options& options = {})
            -> std::expected<cpu::engine, rei::error>;

        [[nodiscard]] auto evaluate(std::initializer_list<ml::array> arrays) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(std::span<const ml::array> arrays) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(const ml::array& array) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(const ml::parameters& parameters) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto wait(engine::ticket ticket) const -> std::expected<void, rei::error>;
        auto wait(engine::ticket ticket, ml::wait_handler then) const -> void;
        [[nodiscard]] auto done(engine::ticket ticket) const noexcept -> bool;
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
    };
} // namespace rei::ml::cpu
