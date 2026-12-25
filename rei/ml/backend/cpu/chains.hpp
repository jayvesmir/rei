#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <variant>
#include <vector>

#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace nodes = ml::detail::nodes;

    using loop_node = std::variant<nodes::unary, nodes::binary, nodes::comparison, nodes::select>;

    struct link {
        cpu::loop_node node;
        std::array<std::uint32_t, 3> reads{0, 1, 2};
    };

    [[nodiscard]] auto dtype_of_values(std::span<const cpu::view> inputs) noexcept -> ml::dtype;

    template <typename ValueType> class chain_reader {
      private:
        std::vector<cpu::link> m_chain;
        std::span<const cpu::view> m_inputs;
        const cpu::layout& m_layout;
        ml::dtype m_dtype;
        cpu::scratch<ValueType> m_held{};
        std::vector<std::size_t> m_blocks{};
        std::vector<bool> m_is_constant{};
        std::vector<std::span<const ValueType>> m_values{};

        [[nodiscard]] auto _block(std::size_t index) const -> std::span<ValueType>;
        [[nodiscard]] auto _blocks_of_links() const -> std::vector<std::size_t>;
        auto _read_input(std::size_t input, std::uint64_t first, std::span<ValueType> held) -> void;
        auto _compute(const cpu::link& link, std::span<ValueType> into) const -> void;

      public:
        chain_reader(std::span<const cpu::link> chain, std::span<const cpu::view> inputs,
                     const cpu::layout& layout, ml::dtype dtype);

        [[nodiscard]] auto read(std::uint64_t first, std::span<ValueType> held) -> std::span<const ValueType>;
    };
} // namespace rei::ml::backend::cpu
