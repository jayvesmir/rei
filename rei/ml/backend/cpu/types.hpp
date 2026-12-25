#pragma once

#include <cstdint>

#include "rei/ml/dtype.hpp"

namespace rei::ml::backend::cpu {
    template <typename ValueType> inline constexpr auto dtype_of = ml::dtype::float32;
    template <> inline constexpr auto dtype_of<double> = ml::dtype::float64;
    template <> inline constexpr auto dtype_of<std::int8_t> = ml::dtype::int8;
    template <> inline constexpr auto dtype_of<std::uint8_t> = ml::dtype::uint8;
    template <> inline constexpr auto dtype_of<std::int16_t> = ml::dtype::int16;
    template <> inline constexpr auto dtype_of<std::uint16_t> = ml::dtype::uint16;
    template <> inline constexpr auto dtype_of<std::int32_t> = ml::dtype::int32;
    template <> inline constexpr auto dtype_of<std::uint32_t> = ml::dtype::uint32;
    template <> inline constexpr auto dtype_of<std::int64_t> = ml::dtype::int64;
    template <> inline constexpr auto dtype_of<std::uint64_t> = ml::dtype::uint64;

    template <typename CallType> auto in_words_of(ml::dtype dtype, const CallType& call) -> decltype(auto) {
        switch (ml::bits(dtype)) {
        case 8:
            return call.template operator()<std::uint8_t>();
        case 16:
            return call.template operator()<std::uint16_t>();
        case 32:
            return call.template operator()<std::uint32_t>();
        default:
            return call.template operator()<std::uint64_t>();
        }
    }

    template <typename CallType> auto in_type_of(ml::dtype dtype, const CallType& call) -> decltype(auto) {
        switch (dtype) {
        case ml::dtype::float64:
            return call.template operator()<double>();
        case ml::dtype::int8:
            return call.template operator()<std::int8_t>();
        case ml::dtype::uint8:
            return call.template operator()<std::uint8_t>();
        case ml::dtype::int16:
            return call.template operator()<std::int16_t>();
        case ml::dtype::uint16:
            return call.template operator()<std::uint16_t>();
        case ml::dtype::int32:
            return call.template operator()<std::int32_t>();
        case ml::dtype::uint32:
            return call.template operator()<std::uint32_t>();
        case ml::dtype::int64:
            return call.template operator()<std::int64_t>();
        case ml::dtype::uint64:
            return call.template operator()<std::uint64_t>();
        default:
            return call.template operator()<float>();
        }
    }
} // namespace rei::ml::backend::cpu
