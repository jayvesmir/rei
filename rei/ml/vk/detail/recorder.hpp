#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/vk/detail/dispatch.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk::detail {
    struct layout {
        detail::extents extents{};
        std::vector<detail::extents> strides{};
    };

    struct binding {
        detail::bound_memory range;
        std::uint32_t offset;
    };

    struct grid {
        std::uint32_t row;
        std::array<std::uint32_t, 3> groups;
    };

    [[nodiscard]] constexpr auto parts(std::uint64_t whole, std::uint64_t part) noexcept -> std::uint64_t {
        return (whole + part - 1) / part;
    }

    class recorder {
      private:
        using lender =
            std::function<auto(std::uint64_t bytes)->std::expected<detail::lent_memory, rei::error>>;
        using runner = std::function<auto(const detail::dispatch& dispatch)->detail::recorded>;
        using waiter = std::function<auto()->void>;

        struct state;

        std::unique_ptr<recorder::state> m_state;

        recorder(const detail::facts& facts, recorder::lender lend, recorder::runner run,
                 recorder::waiter wait);

        auto _run(const detail::dispatch& dispatch, std::span<const detail::tensor> reads,
                  std::span<const detail::tensor> writes) -> detail::recorded;

      public:
        template <detail::runs_kernels TargetType>
        recorder(const detail::facts& facts, TargetType& target)
            : recorder(
                  facts,
                  [&target](std::uint64_t bytes) -> std::expected<detail::lent_memory, rei::error> {
                      return target.lend(bytes);
                  },
                  [&target](const detail::dispatch& dispatch) -> detail::recorded {
                      return target.run(dispatch);
                  },
                  [&target] -> void { target.wait_for_writes(); }) {}
        recorder(recorder&& other) noexcept;
        auto operator=(recorder&& other) noexcept -> recorder&;
        ~recorder();

        [[nodiscard]] auto facts() const noexcept -> const detail::facts&;
        [[nodiscard]] auto bind(const detail::tensor& tensor) const -> detail::binding;

        auto scratch(ml::dtype dtype, detail::extents extents) -> std::expected<detail::tensor, rei::error>;
        auto ready(std::span<const detail::tensor> operands) -> void;
        auto touch(std::span<const detail::tensor> reads, std::span<const detail::tensor> writes) -> void;
        auto wait_for_writes() -> void;

        template <typename ArraysType, typename ConstantsType>
            requires(std::is_trivially_copyable_v<ConstantsType>)
        auto run(const detail::program& program, const ArraysType& arrays, const ConstantsType& pushed,
                 std::array<std::uint32_t, 3> groups, std::span<const detail::tensor> reads,
                 std::span<const detail::tensor> writes) -> detail::recorded {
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
        auto run(const detail::program& program, const ArraysType& arrays, const ConstantsType& pushed,
                 std::array<std::uint32_t, 3> groups, std::span<const detail::tensor> reads,
                 const detail::tensor& result) -> detail::recorded {
            return run(program, arrays, pushed, groups, reads, std::span{&result, 1});
        }
    };

    [[nodiscard]] auto bytes_of(ml::dtype dtype, std::span<const std::uint64_t> extents, std::uint64_t most)
        -> std::expected<std::uint64_t, rei::error>;
    [[nodiscard]] auto elements(std::span<const std::uint64_t> extents) noexcept -> std::uint64_t;
    [[nodiscard]] auto dense_strides(std::span<const std::uint64_t> extents) -> detail::extents;
    [[nodiscard]] auto words(std::span<const std::uint64_t> values)
        -> std::array<std::uint32_t, ml::detail::max_rank>;
    [[nodiscard]] auto strides_of(const detail::tensor& tensor)
        -> std::array<std::uint32_t, ml::detail::max_rank>;
    [[nodiscard]] auto rounded_to(ml::dtype dtype, double number) -> std::expected<double, rei::error>;
    [[nodiscard]] auto merged(std::span<const detail::tensor> operands) -> detail::layout;
    [[nodiscard]] auto contiguous(const detail::tensor& tensor) -> bool;
    [[nodiscard]] auto is_in_place(const detail::tensor& source, const detail::tensor& result) -> bool;
    [[nodiscard]] auto grid_of(std::uint64_t count, std::uint32_t local_size) -> detail::grid;
    [[nodiscard]] auto grid_over(const detail::facts& facts, std::uint64_t down, std::uint64_t across)
        -> detail::grid;
    [[nodiscard]] auto offers(const detail::facts& facts,
                              std::optional<std::span<const gpu::vk::feature>> needed) -> bool;
    [[nodiscard]] auto supports(const detail::facts& facts, ml::dtype dtype, vk::level level) -> bool;
    [[nodiscard]] auto check_words(const detail::facts& facts, ml::dtype dtype)
        -> std::expected<void, rei::error>;
    [[nodiscard]] auto arithmetic(const detail::facts& facts, ml::dtype dtype)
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
    auto operand_of(const detail::tensor& tensor, const detail::binding& bound) -> OperandType {
        const auto strides = detail::strides_of(tensor);

        return {
            .offset = bound.offset,
            .batch = strides[0],
            .channel = strides[1],
            .row = strides[2],
            .column = strides[3],
        };
    }

    template <typename VariantType>
    auto arithmetic_choice(const detail::facts& facts, ml::dtype dtype) -> detail::chosen {
        return detail::arithmetic(facts, dtype).transform([&](ml::path path) -> detail::choice {
            return {
                .path = path,
                .variant = std::to_underlying(detail::variant_of<VariantType>(dtype, path)),
            };
        });
    }

    template <typename VariantType>
    auto word_variant_of(const detail::facts& facts, ml::dtype dtype)
        -> std::expected<VariantType, rei::error> {
        return detail::check_words(facts, dtype).transform([&] -> VariantType {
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

    auto clear(detail::recorder& recorder, const detail::tensor& result) -> detail::recorded;
    auto copy(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result)
        -> detail::recorded;
    auto copied(detail::recorder& recorder, const detail::tensor& source, detail::extents extents)
        -> std::expected<detail::tensor, rei::error>;
    [[nodiscard]] auto pieces_of(detail::recorder& recorder, ml::dtype total, std::uint64_t count,
                                 const detail::tensor& result) -> std::expected<detail::tensor, rei::error>;
    auto add_up(detail::recorder& recorder, const detail::tensor& pieces, detail::tensor result)
        -> detail::recorded;
    auto convert(detail::recorder& recorder, const detail::tensor& source, const detail::tensor& result)
        -> detail::recorded;
} // namespace rei::ml::vk::detail
