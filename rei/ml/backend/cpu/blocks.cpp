#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/targets.hpp"
#include "rei/ml/dtype.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rei/ml/backend/cpu/blocks.cpp"
#include "hwy/foreach_target.h"

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace rei::ml::backend::cpu::HWY_NAMESPACE {
    namespace {
        namespace portable = hwy::HWY_NAMESPACE;

        using floats = portable::ScalableTag<float>;
        using words = portable::RebindToUnsigned<floats>;
        using float16s = portable::Rebind<hwy::float16_t, floats>;
        using narrow_words = portable::Rebind<std::uint16_t, floats>;

        auto unit() -> std::string_view {
            return hwy::TargetName(HWY_TARGET);
        }

        template <typename BodyType> HWY_INLINE auto in_vectors(std::size_t count, BodyType body) -> void {
            const auto lanes = portable::Lanes(floats{});
            auto done = 0uz;
            for (; done + lanes <= count; done += lanes) {
                body(done, lanes);
            }
            if (done < count) {
                body(done, count - done);
            }
        }

        HWY_INLINE auto from_float16(portable::VFromD<narrow_words> bits) -> portable::VFromD<floats> {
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

        HWY_INLINE auto from_bfloat16(portable::VFromD<narrow_words> bits) -> portable::VFromD<floats> {
            return portable::BitCast(floats{}, portable::ShiftLeft<16>(portable::PromoteTo(words{}, bits)));
        }

        HWY_INLINE auto to_float16(portable::VFromD<floats> value) -> portable::VFromD<narrow_words> {
            return portable::BitCast(narrow_words{}, portable::DemoteTo(float16s{}, value));
        }

        HWY_INLINE auto to_bfloat16(portable::VFromD<floats> value) -> portable::VFromD<narrow_words> {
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
    } // namespace
} // namespace rei::ml::backend::cpu::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rei::ml::backend::cpu {
    namespace {
        HWY_EXPORT(unit);
        HWY_EXPORT(widen);
        HWY_EXPORT(narrow);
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
} // namespace rei::ml::backend::cpu
#endif
