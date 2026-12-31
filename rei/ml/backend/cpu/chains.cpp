#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ranges>
#include <span>
#include <variant>

#include "hwy/aligned_allocator.h"

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        auto reads_of(const cpu::link& link) -> std::span<const std::uint32_t> {
            constexpr auto reads = std::array{1uz, 2uz, 2uz, 3uz};
            return std::span{link.reads}.first(reads[link.node.index()]);
        }

        template <typename ValueType> auto rounded_to(ml::dtype dtype, double value) -> ValueType {
            auto word = std::array<std::byte, sizeof(double)>{};
            auto rounded = ValueType{};
            const auto bytes = std::span{word}.first(ml::bits(dtype) / 8);
            cpu::convert(ml::dtype::float64, std::as_bytes(std::span{&value, 1}), dtype, bytes);
            cpu::convert(dtype, bytes, cpu::dtype_of<ValueType>,
                         std::as_writable_bytes(std::span{&rounded, 1}));
            return rounded;
        }

        template <typename ValueType, typename OperationType, typename... FromType>
        auto each(std::span<ValueType> into, const OperationType& operation, FromType... from) -> void {
            for (auto i = 0uz; i < into.size(); i++) {
                into[i] = operation(from[i]...);
            }
        }

        template <typename ValueType, typename OperationType>
        auto wrapping(ValueType left, ValueType right, OperationType operation) -> ValueType {
            if constexpr (std::integral<ValueType>) {
                return static_cast<ValueType>(
                    operation(static_cast<std::uint64_t>(left), static_cast<std::uint64_t>(right)));
            } else {
                return operation(left, right);
            }
        }

        template <typename ValueType> auto quotient(ValueType left, ValueType right) -> ValueType {
            if constexpr (std::integral<ValueType>) {
                if (right == 0) {
                    return 0;
                }
            }
            if constexpr (std::signed_integral<ValueType>) {
                if (right == -1) {
                    return wrapping(ValueType{0}, left, std::minus{});
                }
            }

            return static_cast<ValueType>(left / right);
        }

        template <typename ValueType> auto is_no_number(ValueType value) -> bool {
            if constexpr (std::floating_point<ValueType>) {
                return std::isnan(value);
            } else {
                return false;
            }
        }

        template <std::floating_point ValueType>
        auto apply(nodes::function function, ValueType slope, std::span<const ValueType> from,
                   std::span<ValueType> into) -> void {
            const auto with = [&](const auto& operation) -> void { each(into, operation, from); };
            switch (function) {
            case nodes::function::exp:
                with([](ValueType value) -> ValueType { return std::exp(value); });
                break;
            case nodes::function::log:
                with([](ValueType value) -> ValueType { return std::log(value); });
                break;
            case nodes::function::sqrt:
                with([](ValueType value) -> ValueType { return std::sqrt(value); });
                break;
            case nodes::function::reciprocal:
                with([](ValueType value) -> ValueType { return 1 / value; });
                break;
            case nodes::function::tanh:
                with([](ValueType value) -> ValueType { return std::tanh(value); });
                break;
            case nodes::function::sigmoid:
                with([](ValueType value) -> ValueType {
                    const auto decay = std::exp(-std::abs(value));
                    return (value < 0 ? decay : 1) / (1 + decay);
                });
                break;
            case nodes::function::relu:
                with([](ValueType value) -> ValueType { return value < 0 ? 0 : value; });
                break;
            case nodes::function::leaky_relu:
                with([=](ValueType value) -> ValueType { return value > 0 ? value : value * slope; });
                break;
            case nodes::function::absolute:
                with([](ValueType value) -> ValueType { return std::abs(value); });
                break;
            case nodes::function::sin:
                with([](ValueType value) -> ValueType { return std::sin(value); });
                break;
            case nodes::function::cos:
                with([](ValueType value) -> ValueType { return std::cos(value); });
                break;
            case nodes::function::floor:
                with([](ValueType value) -> ValueType { return std::floor(value); });
                break;
            case nodes::function::round:
                with([](ValueType value) -> ValueType { return std::nearbyint(value); });
                break;
            case nodes::function::erf:
                with([](ValueType value) -> ValueType { return std::erf(value); });
                break;
            }
        }

        template <typename ValueType>
        auto apply(nodes::binary operation, std::span<const ValueType> left, std::span<const ValueType> right,
                   std::span<ValueType> into) -> void {
            const auto with = [&](const auto& combined) -> void { each(into, combined, left, right); };
            switch (operation) {
            case nodes::binary::add:
                with([](ValueType one, ValueType other) -> ValueType {
                    return wrapping(one, other, std::plus{});
                });
                break;
            case nodes::binary::subtract:
                with([](ValueType one, ValueType other) -> ValueType {
                    return wrapping(one, other, std::minus{});
                });
                break;
            case nodes::binary::multiply:
                with([](ValueType one, ValueType other) -> ValueType {
                    return wrapping(one, other, std::multiplies{});
                });
                break;
            case nodes::binary::divide:
                with([](ValueType one, ValueType other) -> ValueType { return quotient(one, other); });
                break;
            case nodes::binary::maximum:
                with([](ValueType one, ValueType other) -> ValueType {
                    return is_no_number(one) || one < other ? other : one;
                });
                break;
            case nodes::binary::minimum:
                with([](ValueType one, ValueType other) -> ValueType {
                    return is_no_number(one) || other < one ? other : one;
                });
                break;
            case nodes::binary::power:
                if constexpr (std::floating_point<ValueType>) {
                    with([](ValueType one, ValueType other) -> ValueType { return std::pow(one, other); });
                }
                break;
            }
        }

        template <typename ValueType>
        auto apply(nodes::comparison comparison, std::span<const ValueType> left,
                   std::span<const ValueType> right, std::span<ValueType> into) -> void {
            const auto where = [&](const auto& holds) -> void {
                each(
                    into,
                    [&](ValueType one, ValueType other) -> ValueType { return holds(one, other) ? 1 : 0; },
                    left, right);
            };
            switch (comparison) {
            case nodes::comparison::equal:
                where(std::equal_to{});
                break;
            case nodes::comparison::not_equal:
                where(std::not_equal_to{});
                break;
            case nodes::comparison::less:
                where(std::less{});
                break;
            case nodes::comparison::less_equal:
                where(std::less_equal{});
                break;
            }
        }

        template <typename ValueType>
        auto choose(std::span<const ValueType> condition, std::span<const ValueType> if_true,
                    std::span<const ValueType> if_false, std::span<ValueType> into) -> void {
            each(
                into,
                [](ValueType asked, ValueType one, ValueType other) -> ValueType {
                    return asked != 0 ? one : other;
                },
                condition, if_true, if_false);
        }
    } // namespace

    auto dtype_of_values(std::span<const cpu::view> inputs) noexcept -> ml::dtype {
        const auto value = std::ranges::find_if(
            inputs, [](const cpu::view& input) -> bool { return input.dtype != ml::dtype::boolean; });
        return value == inputs.end() ? ml::dtype::boolean : value->dtype;
    }

    template <typename ValueType>
    chain_reader<ValueType>::chain_reader(std::span<const cpu::link> chain, std::span<const cpu::view> inputs,
                                          const cpu::layout& layout, ml::dtype dtype)
        : m_chain(chain), m_inputs(inputs), m_layout(layout) {
        m_blocks = _blocks_of_links();
        const auto of_links = m_blocks.empty() ? 0 : std::ranges::max(m_blocks) + 1;
        m_held = hwy::AllocateAligned<ValueType>((inputs.size() + of_links) * cpu::most_at_once);
        m_values.resize(inputs.size() + chain.size());

        for (auto& link : m_chain) {
            if (auto* const unary = std::get_if<nodes::unary>(&link.node);
                unary != nullptr && unary->function == nodes::function::leaky_relu) {
                unary->parameter = static_cast<double>(rounded_to<ValueType>(dtype, unary->parameter));
            }
        }
        for (auto input = 0uz; input < inputs.size(); input++) {
            if (!cpu::is_constant(layout, input)) {
                m_varying.push_back(input);
                continue;
            }

            const auto block = _block(input);
            cpu::read(inputs[input], layout, input, 0, block.first(1));
            std::ranges::fill(block, block.front());
            m_values[input] = block;
        }
    }

    template <typename ValueType>
    auto chain_reader<ValueType>::_block(std::size_t index) const -> std::span<ValueType> {
        return {m_held.get() + (index * cpu::most_at_once), cpu::most_at_once};
    }

    template <typename ValueType>
    auto chain_reader<ValueType>::block_of_the_last_link() const -> std::span<ValueType> {
        return _block(m_inputs.size() + m_blocks.back());
    }

    template <typename ValueType>
    auto chain_reader<ValueType>::_blocks_of_links() const -> cpu::per_link<std::size_t> {
        auto last_readers = cpu::per_link<std::size_t>(m_chain.size());
        for (auto reader = 0uz; reader < m_chain.size(); reader++) {
            for (const auto read : reads_of(m_chain[reader])) {
                if (read >= m_inputs.size()) {
                    last_readers[read - m_inputs.size()] = reader;
                }
            }
        }

        auto blocks = cpu::per_link<std::size_t>{};
        for (auto link = 0uz; link < m_chain.size(); link++) {
            const auto is_taken = [&](std::size_t block) -> bool {
                return std::ranges::any_of(std::views::iota(0uz, link), [&](std::size_t earlier) -> bool {
                    return blocks[earlier] == block && last_readers[earlier] > link;
                });
            };
            auto block = 0uz;
            while (is_taken(block)) {
                block++;
            }
            blocks.push_back(block);
        }

        return blocks;
    }

    template <typename ValueType>
    auto chain_reader<ValueType>::_read_input(std::size_t input, std::uint64_t first,
                                              const cpu::per_axis& index, std::span<ValueType> held) -> void {
        const auto& view = m_inputs[input];
        const auto place = cpu::place_of_run(m_layout, input, index, held.size());
        if (view.dtype == cpu::dtype_of<ValueType> && place) {
            m_values[input] = cpu::elements_in<ValueType>(view.bytes).subspan(*place, held.size());
            return;
        }

        cpu::read(view, m_layout, input, first, held);
        m_values[input] = held;
    }

    template <typename ValueType>
    auto chain_reader<ValueType>::_compute(const cpu::link& link, std::span<ValueType> into) const -> void {
        const auto value = [&](std::size_t read) -> std::span<const ValueType> {
            return m_values[link.reads[read]].first(into.size());
        };
        std::visit(
            [&]<typename NodeType>(const NodeType& node) -> void {
                if constexpr (std::same_as<NodeType, nodes::select>) {
                    choose(value(0), value(1), value(2), into);
                } else if constexpr (!std::same_as<NodeType, nodes::unary>) {
                    apply(node, value(0), value(1), into);
                } else if constexpr (std::floating_point<ValueType>) {
                    apply(node.function, static_cast<ValueType>(node.parameter), value(0), into);
                }
            },
            link.node);
    }

    template <typename ValueType>
    auto chain_reader<ValueType>::read(std::uint64_t first, std::span<ValueType> held)
        -> std::span<const ValueType> {
        const auto index = cpu::index_of(m_layout, first);
        for (const auto input : m_varying) {
            _read_input(input, first, index, m_chain.empty() ? held : _block(input).first(held.size()));
        }
        for (auto link = 0uz; link < m_chain.size(); link++) {
            const auto is_last = link + 1 == m_chain.size();
            const auto block = _block(m_inputs.size() + m_blocks[link]).first(held.size());
            const auto into = is_last ? held : block;
            _compute(m_chain[link], into);
            m_values[m_inputs.size() + link] = into;
        }

        return m_values.back().first(held.size());
    }

    template class chain_reader<float>;
    template class chain_reader<double>;
    template class chain_reader<std::int8_t>;
    template class chain_reader<std::uint8_t>;
    template class chain_reader<std::int16_t>;
    template class chain_reader<std::uint16_t>;
    template class chain_reader<std::int32_t>;
    template class chain_reader<std::uint32_t>;
    template class chain_reader<std::int64_t>;
    template class chain_reader<std::uint64_t>;
} // namespace rei::ml::backend::cpu
