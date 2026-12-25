#include <algorithm>
#include <array>
#include <cstdint>
#include <ranges>
#include <span>
#include <variant>
#include <vector>

#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/conversions.hpp"
#include "rei/ml/backend/cpu/layouts.hpp"
#include "rei/ml/backend/cpu/loops.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/backend/cpu/types.hpp"
#include "rei/ml/backend/cpu/values.hpp"
#include "rei/ml/backend/cpu/views.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    namespace {
        constexpr auto work_of_a_part = std::uint64_t{2000};
        constexpr auto work_around_a_block = std::uint64_t{50};

        auto work_of_a_block(const cpu::link& link) -> std::uint64_t {
            constexpr auto plain = std::uint64_t{70};
            constexpr auto division = std::uint64_t{110};
            constexpr auto series = std::uint64_t{500};

            if (const auto* const unary = std::get_if<nodes::unary>(&link.node)) {
                switch (unary->function) {
                case nodes::function::exp:
                case nodes::function::log:
                case nodes::function::tanh:
                case nodes::function::sigmoid:
                    return series;
                case nodes::function::sqrt:
                case nodes::function::reciprocal:
                    return division;
                default:
                    return plain;
                }
            }

            const auto* const binary = std::get_if<nodes::binary>(&link.node);
            return binary != nullptr && *binary == nodes::binary::divide ? division : plain;
        }

        template <typename ValueType>
        auto compute_in(ml::dtype dtype, std::span<const cpu::link> chain, std::span<const cpu::view> inputs,
                        const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
            auto strides =
                inputs | std::views::transform(&cpu::view::strides) | std::ranges::to<std::vector>();
            strides.push_back(result.strides);
            const auto layout = cpu::merged(result.extents, strides);

            auto work = work_around_a_block;
            for (const auto& link : chain) {
                work += work_of_a_block(link);
            }
            const auto blocks = (work_of_a_part + work - 1) / work;
            const auto compute_part = [&](std::uint64_t first, std::uint64_t count) -> void {
                auto reader = cpu::chain_reader<ValueType>{chain, inputs, layout, dtype};
                auto held = std::array<ValueType, cpu::most_at_once>{};
                cpu::for_each_block(
                    layout, first, count, [&](std::uint64_t element, std::uint64_t size) -> void {
                        const auto place = cpu::place_of_run(layout, inputs.size(), element, size);
                        if (result.dtype == cpu::dtype_of<ValueType> && place) {
                            static_cast<void>(reader.read(
                                element, cpu::elements_in<ValueType>(result.bytes).subspan(*place, size)));
                            return;
                        }
                        cpu::store(reader.read(element, std::span{held}.first(size)), result, layout,
                                   inputs.size(), element);
                    });
            };
            cpu::in_parts(pool, cpu::elements(result.extents), blocks * cpu::most_at_once, compute_part);
        }
    } // namespace

    auto compute(std::span<const cpu::link> chain, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        if (chain.size() == 1 && std::holds_alternative<nodes::select>(chain.front().node)) {
            cpu::in_words_of(result.dtype, [&]<typename WordType> -> void {
                auto words = std::ranges::to<std::vector>(inputs);
                words[1].dtype = cpu::dtype_of<WordType>;
                words[2].dtype = cpu::dtype_of<WordType>;
                auto into = result;
                into.dtype = cpu::dtype_of<WordType>;
                compute_in<WordType>(into.dtype, chain, words, into, pool);
            });
            return;
        }

        const auto dtype = cpu::dtype_of_values(inputs);
        cpu::in_type_of(dtype, [&]<typename ValueType> -> void {
            compute_in<ValueType>(dtype, chain, inputs, result, pool);
        });
    }

    auto compute(const nodes::unary& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::compute(std::array{cpu::link{.node = node}}, inputs, result, pool);
    }

    auto compute(const nodes::binary& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::compute(std::array{cpu::link{.node = node}}, inputs, result, pool);
    }

    auto compute(const nodes::comparison& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::compute(std::array{cpu::link{.node = node}}, inputs, result, pool);
    }

    auto compute(const nodes::select& node, std::span<const cpu::view> inputs,
                 const cpu::writable_view& result, cpu::thread_pool& pool) -> void {
        cpu::compute(std::array{cpu::link{.node = node}}, inputs, result, pool);
    }
} // namespace rei::ml::backend::cpu
