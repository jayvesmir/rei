#pragma once

#include <cstdint>
#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::metal {
    struct engine_options {
        bool narrow_float64{false};
        bool fuse{true};
        ml::preference prefer{ml::preference::speed};
        ml::matrix_units matrices{ml::matrix_units::where_faster};
        std::optional<std::uint64_t> memory_limit{};
        bool overwrite_freed{false};
        bool neural_engine{false};
        gpu::metal::shader_compiler_options compiler{};
        std::string name{};
    };

    class engine {
      private:
        struct state;

        std::shared_ptr<engine::state> m_state;

        explicit engine(std::shared_ptr<engine::state> state) noexcept;

      public:
        using ticket = gpu::metal::ticket;

        [[nodiscard]] static auto make(const gpu::metal::device& device,
                                       const metal::engine_options& options = {})
            -> std::expected<metal::engine, rei::error>;

        [[nodiscard]] auto evaluate(std::initializer_list<ml::array> arrays,
                                    std::initializer_list<engine::ticket> after = {}) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(std::span<const ml::array> arrays,
                                    std::initializer_list<engine::ticket> after = {}) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(const ml::array& array,
                                    std::initializer_list<engine::ticket> after = {}) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto evaluate(const ml::parameters& parameters,
                                    std::initializer_list<engine::ticket> after = {}) const
            -> std::expected<engine::ticket, rei::error>;
        [[nodiscard]] auto wait(engine::ticket ticket) const -> std::expected<void, rei::error>;
        auto wait(engine::ticket ticket, ml::wait_handler then) const -> void;
        [[nodiscard]] auto done(engine::ticket ticket) const noexcept -> bool;
        [[nodiscard]] auto read(const ml::array& array) const -> std::expected<ml::tensor, rei::error>;
        [[nodiscard]] auto read(const ml::parameters& parameters) const
            -> std::expected<ml::model, rei::error>;
        auto read(const ml::array& array, ml::read_handler then) const -> void;

        [[nodiscard]] auto wrap(std::shared_ptr<const gpu::metal::buffer> buffer, ml::dtype dtype,
                                ml::shape shape, std::uint64_t offset = 0,
                                std::source_location location = std::source_location::current()) const
            -> ml::array;

        [[nodiscard]] auto path(const ml::array& array) const -> std::optional<ml::path>;
        [[nodiscard]] auto explain(std::initializer_list<ml::array> arrays) const
            -> std::expected<std::vector<ml::engine_step>, rei::error>;
        [[nodiscard]] auto explain(std::span<const ml::array> arrays) const
            -> std::expected<std::vector<ml::engine_step>, rei::error>;
        [[nodiscard]] auto device_name() const -> std::string_view;
        [[nodiscard]] auto memory() const -> ml::engine_memory;
        auto trim() const -> void;
    };
} // namespace rei::ml::metal
