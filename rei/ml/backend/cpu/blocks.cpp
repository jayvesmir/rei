#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/targets.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rei/ml/backend/cpu/blocks.cpp"
#include "hwy/foreach_target.h"

#include "hwy/contrib/math/math-inl.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace rei::ml::backend::cpu::HWY_NAMESPACE {
    namespace {
        namespace portable = hwy::HWY_NAMESPACE;

        using floats = portable::ScalableTag<float>;
        using doubles = portable::ScalableTag<double>;
        using words = portable::RebindToUnsigned<floats>;
        using float16s = portable::Rebind<hwy::float16_t, floats>;
        using narrow_words = portable::Rebind<std::uint16_t, floats>;
        using vector = portable::VFromD<floats>;
        using mask = portable::MFromD<floats>;

        auto unit() -> std::string_view {
            return hwy::TargetName(HWY_TARGET);
        }

        template <typename BodyType> HWY_INLINE auto in_vectors(std::size_t count, BodyType body) -> void {
            const auto lanes = portable::Lanes(floats{});
            auto done = 0uz;
            for (; done + (4 * lanes) <= count; done += 4 * lanes) {
                body(done, lanes);
                body(done + lanes, lanes);
                body(done + (2 * lanes), lanes);
                body(done + (3 * lanes), lanes);
            }
            for (; done + lanes <= count; done += lanes) {
                body(done, lanes);
            }
            if (done < count) {
                body(done, count - done);
            }
        }

        HWY_INLINE auto from_float16(portable::VFromD<narrow_words> bits) -> vector {
            const auto value = portable::PromoteTo(floats{}, portable::BitCast(float16s{}, bits));
#if HWY_ARCH_X86 && HWY_TARGET > HWY_AVX2
            // Highway 1.4.0 widens the infinities and NaN of a float16 to finite numbers without F16C.
            const auto exponent = portable::Set(words{}, 0x7C00U);
            const auto is_top =
                portable::Eq(portable::And(portable::PromoteTo(words{}, bits), exponent), exponent);
            const auto found = portable::BitCast(words{}, value);
            const auto top = portable::Or(found, portable::Set(words{}, 0x7F800000U));
            return portable::BitCast(floats{}, portable::IfThenElse(is_top, top, found));
#else
            return value;
#endif
        }

        HWY_INLINE auto from_bfloat16(portable::VFromD<narrow_words> bits) -> vector {
            return portable::BitCast(floats{}, portable::ShiftLeft<16>(portable::PromoteTo(words{}, bits)));
        }

        HWY_INLINE auto to_float16(vector value) -> portable::VFromD<narrow_words> {
            return portable::BitCast(narrow_words{}, portable::DemoteTo(float16s{}, value));
        }

        HWY_INLINE auto to_bfloat16(vector value) -> portable::VFromD<narrow_words> {
            const auto bits = portable::BitCast(words{}, value);
            const auto odd = portable::And(portable::ShiftRight<16>(bits), portable::Set(words{}, 1U));
            const auto raised = portable::Add(bits, portable::Add(portable::Set(words{}, 0x7FFFU), odd));
            return portable::TruncateTo(narrow_words{}, portable::ShiftRight<16>(raised));
        }

        auto widen(ml::dtype dtype, std::span<const std::uint16_t> from, std::span<float> into) -> void {
            const auto is_float16 = dtype == ml::dtype::float16;
            in_vectors(from.size(), [&](std::size_t place, std::size_t count) HWY_ATTR -> void {
                const auto bits = portable::LoadN(narrow_words{}, from.data() + place, count);
                portable::StoreN(is_float16 ? from_float16(bits) : from_bfloat16(bits), floats{},
                                 into.data() + place, count);
            });
        }

        auto narrow(ml::dtype dtype, std::span<const float> from, std::span<std::uint16_t> into) -> void {
            const auto is_float16 = dtype == ml::dtype::float16;
            const auto no_number =
                portable::Set(narrow_words{}, static_cast<std::uint16_t>(is_float16 ? 0x7E00 : 0x7FC0));
            in_vectors(from.size(), [&](std::size_t place, std::size_t count) HWY_ATTR -> void {
                const auto value = portable::LoadN(floats{}, from.data() + place, count);
                const auto bits = is_float16 ? to_float16(value) : to_bfloat16(value);
                const auto is_nan = portable::DemoteMaskTo(narrow_words{}, floats{}, portable::IsNaN(value));
                portable::StoreN(portable::IfThenElse(is_nan, no_number, bits), narrow_words{},
                                 into.data() + place, count);
            });
        }

        template <typename OperationType, typename... FromType>
        HWY_INLINE auto each(std::span<float> into, OperationType operation, FromType... from) -> void {
            in_vectors(into.size(), [&](std::size_t place, std::size_t count) HWY_ATTR -> void {
                portable::StoreN(operation(portable::LoadN(floats{}, from.data() + place, count)...),
                                 floats{}, into.data() + place, count);
            });
        }

        HWY_INLINE auto exponential(vector value) -> vector {
            constexpr auto infinite_from = 104.0F;
            const auto power =
                portable::Exp(floats{}, portable::Min(value, portable::Set(floats{}, infinite_from)));
            return portable::IfThenElse(portable::IsNaN(value), value, power);
        }

        HWY_INLINE auto logarithm(vector value) -> vector {
            const auto zero = portable::Zero(floats{});
            const auto infinity = portable::Inf(floats{});
            const auto found = portable::Log(floats{}, value);
            const auto above_zero = portable::IfThenElse(portable::Eq(value, infinity), infinity, found);
            const auto from_zero =
                portable::IfThenElse(portable::Eq(value, zero), portable::Neg(infinity), above_zero);
            return portable::IfThenElse(portable::Ge(value, zero), from_zero, portable::NaN(floats{}));
        }

        HWY_INLINE auto hyperbolic_tangent(vector value) -> vector {
            return portable::IfThenElse(portable::IsNaN(value), value, portable::Tanh(floats{}, value));
        }

        HWY_INLINE auto sigmoid(vector value) -> vector {
            const auto one = portable::Set(floats{}, 1.0F);
            const auto decay = portable::Exp(floats{}, portable::Neg(portable::Abs(value)));
            const auto top = portable::IfThenElse(portable::Lt(value, portable::Zero(floats{})), decay, one);
            const auto share = portable::Div(top, portable::Add(one, decay));
            return portable::IfThenElse(portable::IsNaN(value), value, share);
        }

        HWY_INLINE auto larger(vector left, vector right) -> vector {
            const auto chosen = portable::IfThenElse(portable::Lt(left, right), right, left);
            return portable::IfThenElse(portable::IsNaN(left), right, chosen);
        }

        HWY_INLINE auto smaller(vector left, vector right) -> vector {
            const auto chosen = portable::IfThenElse(portable::Lt(right, left), right, left);
            return portable::IfThenElse(portable::IsNaN(left), right, chosen);
        }

        template <typename VectorType, typename ScalarType>
        HWY_INLINE auto wave(vector value, VectorType near_zero, ScalarType elsewhere) -> vector {
            constexpr auto farthest = 39000.0F;
            const auto is_near = portable::Lt(portable::Abs(value), portable::Set(floats{}, farthest));
            const auto found = near_zero(portable::IfThenElseZero(is_near, value));
            if (portable::AllTrue(floats{}, is_near)) {
                return found;
            }

            HWY_ALIGN auto values = std::array<float, portable::MaxLanes(floats{})>{};
            portable::Store(value, floats{}, values.data());
            for (auto& each : values) {
                each = elsewhere(each);
            }
            return portable::IfThenElse(is_near, found, portable::Load(floats{}, values.data()));
        }

        auto apply_function(nodes::function function, float slope, std::span<const float> from,
                            std::span<float> into) -> void {
            const auto zero = portable::Zero(floats{});
            const auto one = portable::Set(floats{}, 1.0F);
            const auto factor = portable::Set(floats{}, slope);
            switch (function) {
            case nodes::function::exp:
                each(into, [](vector value) HWY_ATTR -> vector { return exponential(value); }, from);
                break;
            case nodes::function::log:
                each(into, [](vector value) HWY_ATTR -> vector { return logarithm(value); }, from);
                break;
            case nodes::function::sqrt:
                each(into, [](vector value) HWY_ATTR -> vector { return portable::Sqrt(value); }, from);
                break;
            case nodes::function::reciprocal:
                each(into, [=](vector value) HWY_ATTR -> vector { return portable::Div(one, value); }, from);
                break;
            case nodes::function::tanh:
                each(into, [](vector value) HWY_ATTR -> vector { return hyperbolic_tangent(value); }, from);
                break;
            case nodes::function::sigmoid:
                each(into, [](vector value) HWY_ATTR -> vector { return sigmoid(value); }, from);
                break;
            case nodes::function::relu:
                each(
                    into,
                    [=](vector value) HWY_ATTR -> vector {
                        return portable::IfThenElse(portable::Lt(value, zero), zero, value);
                    },
                    from);
                break;
            case nodes::function::leaky_relu:
                each(
                    into,
                    [=](vector value) HWY_ATTR -> vector {
                        return portable::IfThenElse(portable::Gt(value, zero), value,
                                                    portable::Mul(value, factor));
                    },
                    from);
                break;
            case nodes::function::absolute:
                each(into, [](vector value) HWY_ATTR -> vector { return portable::Abs(value); }, from);
                break;
            case nodes::function::sin:
                each(
                    into,
                    [=](vector value) HWY_ATTR -> vector {
                        return wave(
                            value,
                            [=](vector near) HWY_ATTR -> vector {
                                return portable::IfThenElse(portable::Eq(near, zero), near,
                                                            portable::Sin(floats{}, near));
                            },
                            [](float far) -> float { return std::sin(far); });
                    },
                    from);
                break;
            case nodes::function::cos:
                each(
                    into,
                    [](vector value) HWY_ATTR -> vector {
                        return wave(
                            value,
                            [](vector near) HWY_ATTR -> vector { return portable::Cos(floats{}, near); },
                            [](float far) -> float { return std::cos(far); });
                    },
                    from);
                break;
            case nodes::function::floor:
                each(into, [](vector value) HWY_ATTR -> vector { return portable::Floor(value); }, from);
                break;
            case nodes::function::round:
                each(into, [](vector value) HWY_ATTR -> vector { return portable::Round(value); }, from);
                break;
            case nodes::function::erf:
                for (auto i = 0uz; i < into.size(); i++) {
                    into[i] = std::erf(from[i]);
                }
                break;
            }
        }

        auto combine(nodes::binary operation, std::span<const float> left, std::span<const float> right,
                     std::span<float> into) -> void {
            const auto with = [&](auto combined) HWY_ATTR -> void { each(into, combined, left, right); };
            switch (operation) {
            case nodes::binary::add:
                with([](vector one, vector other) HWY_ATTR -> vector { return portable::Add(one, other); });
                break;
            case nodes::binary::subtract:
                with([](vector one, vector other) HWY_ATTR -> vector { return portable::Sub(one, other); });
                break;
            case nodes::binary::multiply:
                with([](vector one, vector other) HWY_ATTR -> vector { return portable::Mul(one, other); });
                break;
            case nodes::binary::divide:
                with([](vector one, vector other) HWY_ATTR -> vector { return portable::Div(one, other); });
                break;
            case nodes::binary::maximum:
                with([](vector one, vector other) HWY_ATTR -> vector { return larger(one, other); });
                break;
            case nodes::binary::minimum:
                with([](vector one, vector other) HWY_ATTR -> vector { return smaller(one, other); });
                break;
            case nodes::binary::power:
                for (auto i = 0uz; i < into.size(); i++) {
                    into[i] = std::pow(left[i], right[i]);
                }
                break;
            }
        }

        auto compare(nodes::comparison comparison, std::span<const float> left, std::span<const float> right,
                     std::span<float> into) -> void {
            const auto where = [&](auto holds) HWY_ATTR -> void {
                const auto one = portable::Set(floats{}, 1.0F);
                each(
                    into,
                    [=](vector first, vector second)
                        HWY_ATTR -> vector { return portable::IfThenElseZero(holds(first, second), one); },
                    left, right);
            };
            switch (comparison) {
            case nodes::comparison::equal:
                where([](vector one, vector other) HWY_ATTR -> mask { return portable::Eq(one, other); });
                break;
            case nodes::comparison::not_equal:
                where([](vector one, vector other)
                          HWY_ATTR -> mask { return portable::Not(portable::Eq(one, other)); });
                break;
            case nodes::comparison::less:
                where([](vector one, vector other) HWY_ATTR -> mask { return portable::Lt(one, other); });
                break;
            case nodes::comparison::less_equal:
                where([](vector one, vector other) HWY_ATTR -> mask { return portable::Le(one, other); });
                break;
            }
        }

        auto choose(std::span<const float> condition, std::span<const float> if_true,
                    std::span<const float> if_false, std::span<float> into) -> void {
            const auto zero = portable::Zero(floats{});
            each(
                into,
                [=](vector asked, vector one, vector other) HWY_ATTR -> vector {
                    return portable::IfThenElse(portable::Eq(asked, zero), other, one);
                },
                condition, if_true, if_false);
        }

        auto total_of(std::span<const float> values) -> double {
            const auto lanes = portable::Lanes(floats{});
            const auto zero = portable::Zero(doubles{});
            auto low = std::array{zero, zero, zero, zero};
            auto high = low;
            auto done = 0uz;
            for (; done + (low.size() * lanes) <= values.size(); done += low.size() * lanes) {
                for (auto i = 0uz; i < low.size(); i++) {
                    const auto taken = portable::LoadU(floats{}, values.data() + done + (i * lanes));
                    low[i] = portable::Add(low[i], portable::PromoteLowerTo(doubles{}, taken));
                    high[i] = portable::Add(high[i], portable::PromoteUpperTo(doubles{}, taken));
                }
            }

            auto total = zero;
            for (auto i = 0uz; i < low.size(); i++) {
                total = portable::Add(total, portable::Add(low[i], high[i]));
            }
            auto sum = portable::ReduceSum(doubles{}, total);
            for (; done < values.size(); done++) {
                sum += static_cast<double>(values[done]);
            }

            return sum;
        }

        auto add_rows(std::span<const std::span<const float>> rows, std::span<double> totals) -> void {
            const auto lanes = portable::Lanes(floats{});
            const auto whole = totals.size() / lanes * lanes;
            for (auto place = 0uz; place < whole; place += lanes) {
                auto low = portable::LoadU(doubles{}, totals.data() + place);
                auto high = portable::LoadU(doubles{}, totals.data() + place + (lanes / 2));
                for (const auto& row : rows) {
                    const auto taken = portable::LoadU(floats{}, row.data() + place);
                    low = portable::Add(low, portable::PromoteLowerTo(doubles{}, taken));
                    high = portable::Add(high, portable::PromoteUpperTo(doubles{}, taken));
                }
                portable::StoreU(low, doubles{}, totals.data() + place);
                portable::StoreU(high, doubles{}, totals.data() + place + (lanes / 2));
            }
            for (auto place = whole; place < totals.size(); place++) {
                for (const auto& row : rows) {
                    totals[place] += static_cast<double>(row[place]);
                }
            }
        }
    } // namespace
} // namespace rei::ml::backend::cpu::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rei::ml::backend::cpu {
    namespace {
        HWY_EXPORT(unit);
        HWY_EXPORT(widen);
        HWY_EXPORT(narrow);
        HWY_EXPORT(apply_function);
        HWY_EXPORT(combine);
        HWY_EXPORT(compare);
        HWY_EXPORT(choose);
        HWY_EXPORT(total_of);
        HWY_EXPORT(add_rows);
    } // namespace

    auto vector_unit() -> std::string_view {
        return HWY_DYNAMIC_DISPATCH(unit)();
    }

    auto widen(ml::dtype dtype, std::span<const std::uint16_t> from, std::span<float> into) -> void {
        HWY_DYNAMIC_DISPATCH(widen)(dtype, from, into);
    }

    auto narrow(ml::dtype dtype, std::span<const float> from, std::span<std::uint16_t> into) -> void {
        HWY_DYNAMIC_DISPATCH(narrow)(dtype, from, into);
    }

    auto apply(nodes::function function, float slope, std::span<const float> from, std::span<float> into)
        -> void {
        HWY_DYNAMIC_DISPATCH(apply_function)(function, slope, from, into);
    }

    auto apply(nodes::binary operation, std::span<const float> left, std::span<const float> right,
               std::span<float> into) -> void {
        HWY_DYNAMIC_DISPATCH(combine)(operation, left, right, into);
    }

    auto apply(nodes::comparison comparison, std::span<const float> left, std::span<const float> right,
               std::span<float> into) -> void {
        HWY_DYNAMIC_DISPATCH(compare)(comparison, left, right, into);
    }

    auto choose(std::span<const float> condition, std::span<const float> if_true,
                std::span<const float> if_false, std::span<float> into) -> void {
        HWY_DYNAMIC_DISPATCH(choose)(condition, if_true, if_false, into);
    }

    auto total_of(std::span<const float> values) -> double {
        return HWY_DYNAMIC_DISPATCH(total_of)(values);
    }

    auto add_rows(std::span<const std::span<const float>> rows, std::span<double> totals) -> void {
        HWY_DYNAMIC_DISPATCH(add_rows)(rows, totals);
    }
} // namespace rei::ml::backend::cpu
#endif
