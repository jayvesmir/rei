#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"

namespace rei::ml::backend {
    struct byte_range {
        std::uint64_t begin;
        std::uint64_t end;
    };

    class byte_ranges {
      private:
        std::vector<backend::byte_range> m_ranges{};

      public:
        auto add(backend::byte_range range) -> void;
        auto clear() noexcept -> void;

        [[nodiscard]] auto meets(backend::byte_range range) const noexcept -> bool;
    };

    struct binding {
        backend::bound_memory range;
        std::uint32_t offset;
    };

    struct loop {
        std::uint32_t count;
        std::uint32_t row;
        std::array<std::uint32_t, 3> groups;
    };

    struct grid {
        std::uint32_t row;
        std::array<std::uint32_t, 3> groups;
    };

    class recorder {
      private:
        using lender =
            std::function<auto(std::uint64_t bytes)->std::expected<backend::lent_memory, rei::error>>;
        using runner = std::function<auto(const backend::dispatch& dispatch)->backend::recorded>;
        using waiter = std::function<auto()->void>;

        struct state;

        std::unique_ptr<recorder::state> m_state;

        recorder(const backend::facts& facts, recorder::lender lend, recorder::runner run,
                 recorder::waiter wait);

        auto _run(const backend::dispatch& dispatch, std::span<const backend::tensor> reads,
                  std::span<const backend::tensor> writes) -> backend::recorded;

      public:
        template <backend::runs_kernels TargetType>
        recorder(const backend::facts& facts, TargetType& target)
            : recorder(
                  facts,
                  [&target](std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error> {
                      return target.lend(bytes);
                  },
                  [&target](const backend::dispatch& dispatch) -> backend::recorded {
                      return target.run(dispatch);
                  },
                  [&target] -> void { target.wait_for_writes(); }) {}
        recorder(recorder&& other) noexcept;
        auto operator=(recorder&& other) noexcept -> recorder&;
        ~recorder();

        [[nodiscard]] auto facts() const noexcept -> const backend::facts&;
        [[nodiscard]] auto bind(const backend::tensor& tensor) const -> backend::binding;
        [[nodiscard]] auto bind(const backend::tensor&& tensor) const -> backend::binding = delete;

        auto scratch(ml::dtype dtype, backend::extents extents) -> std::expected<backend::tensor, rei::error>;
        auto ready(std::span<const backend::tensor> operands) -> void;
        auto touch(std::span<const backend::tensor> reads, std::span<const backend::tensor> writes) -> void;
        auto wait_for_writes() -> void;

        template <typename ArraysType, typename ConstantsType>
            requires(std::is_trivially_copyable_v<ConstantsType>)
        auto run(const backend::program& program, const ArraysType& arrays, const ConstantsType& pushed,
                 std::array<std::uint32_t, 3> groups, std::span<const backend::tensor> reads,
                 std::span<const backend::tensor> writes) -> backend::recorded {
            const auto listed = arrays.listed();

            return _run(
                {
                    .program = program,
                    .arrays = listed,
                    .pushed = std::as_bytes(std::span{&pushed, 1}),
                    .groups = groups,
                },
                reads, writes);
        }

        template <typename ArraysType, typename ConstantsType>
        auto run(const backend::program& program, const ArraysType& arrays, const ConstantsType& pushed,
                 std::array<std::uint32_t, 3> groups, std::span<const backend::tensor> reads,
                 const backend::tensor& result) -> backend::recorded {
            return run(program, arrays, pushed, groups, reads, std::span{&result, 1});
        }
    };

    [[nodiscard]] auto words(std::span<const std::uint64_t> values)
        -> std::array<std::uint32_t, ml::detail::max_rank>;
    [[nodiscard]] auto rounded_to(ml::dtype dtype, double number) -> std::expected<double, rei::error>;
    [[nodiscard]] auto strides_of(const backend::tensor& tensor)
        -> std::array<std::uint32_t, ml::detail::max_rank>;
    [[nodiscard]] auto is_in_place(const backend::tensor& source, const backend::tensor& result) -> bool;
    template <typename RecordType>
    auto in_scratch(backend::recorder& recorder, ml::dtype dtype, backend::extents extents,
                    const RecordType& record) -> std::expected<backend::tensor, rei::error> {
        auto made = recorder.scratch(dtype, std::move(extents));
        if (made) {
            if (auto recorded = record(*made); !recorded) {
                return std::unexpected(std::move(recorded).error());
            }
        }

        return made;
    }

    [[nodiscard]] auto loop_over(std::uint64_t count, std::uint32_t local_size) -> backend::loop;
    [[nodiscard]] auto grid_over(const backend::facts& facts, std::uint64_t down, std::uint64_t across)
        -> backend::grid;
    [[nodiscard]] auto check_words(const backend::facts& facts, ml::dtype dtype)
        -> std::expected<void, rei::error>;
    [[nodiscard]] auto arithmetic(const backend::facts& facts, ml::dtype dtype)
        -> std::expected<ml::path, rei::error>;

    template <typename VariantType>
    constexpr auto variant_of(ml::dtype dtype, ml::path path) noexcept -> VariantType {
        switch (dtype) {
        case ml::dtype::float16:
            if constexpr (requires { VariantType::float16; }) {
                if (path == ml::path::hardware) {
                    return VariantType::float16;
                }
            }

            return VariantType::float16_generic;
        case ml::dtype::bfloat16:
            return VariantType::bfloat16;
        case ml::dtype::float64:
            return path == ml::path::converted ? VariantType::float64_narrowed : VariantType::float64;
        default:
            break;
        }

        if constexpr (requires { VariantType::int8; }) {
            switch (dtype) {
            case ml::dtype::int8:
                return VariantType::int8;
            case ml::dtype::uint8:
                return VariantType::uint8;
            case ml::dtype::int16:
                return VariantType::int16;
            case ml::dtype::uint16:
                return VariantType::uint16;
            case ml::dtype::int32:
                return VariantType::int32;
            case ml::dtype::uint32:
                return VariantType::uint32;
            case ml::dtype::int64:
                return VariantType::int64;
            case ml::dtype::uint64:
                return VariantType::uint64;
            default:
                break;
            }
        } else if constexpr (requires { VariantType::int32; }) {
            if (dtype == ml::dtype::int32 || dtype == ml::dtype::uint32) {
                return VariantType::int32;
            }
        }

        return VariantType::float32;
    }

    template <typename OperandType>
    auto operand_of(const backend::tensor& tensor, const backend::binding& bound) -> OperandType {
        const auto strides = backend::strides_of(tensor);

        return {
            .offset = bound.offset,
            .batch = strides[0],
            .channel = strides[1],
            .row = strides[2],
            .column = strides[3],
        };
    }

    template <typename VariantType>
    auto arithmetic_choice(const backend::facts& facts, ml::dtype dtype) -> backend::chosen {
        return backend::arithmetic(facts, dtype).transform([&](ml::path path) -> backend::choice {
            return {
                .path = path,
                .variant = std::to_underlying(backend::variant_of<VariantType>(dtype, path)),
            };
        });
    }

    template <typename VariantType>
    auto word_variant_of(const backend::facts& facts, ml::dtype dtype)
        -> std::expected<VariantType, rei::error> {
        return backend::check_words(facts, dtype).transform([&] -> VariantType {
            switch (ml::bits(dtype)) {
            case 8:
                return VariantType::bits8;
            case 16:
                return VariantType::bits16;
            case 32:
                return VariantType::bits32;
            default:
                return VariantType::bits64;
            }
        });
    }

    auto clear(backend::recorder& recorder, const backend::tensor& result) -> backend::recorded;
    auto copy(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result)
        -> backend::recorded;
    auto copied(backend::recorder& recorder, const backend::tensor& source, backend::extents extents)
        -> std::expected<backend::tensor, rei::error>;
    [[nodiscard]] auto pieces_of(backend::recorder& recorder, ml::dtype total, std::uint64_t count,
                                 const backend::tensor& result) -> std::expected<backend::tensor, rei::error>;
    auto add_up(backend::recorder& recorder, const backend::tensor& pieces, backend::tensor result)
        -> backend::recorded;
    auto convert(backend::recorder& recorder, const backend::tensor& source, const backend::tensor& result)
        -> backend::recorded;
} // namespace rei::ml::backend
