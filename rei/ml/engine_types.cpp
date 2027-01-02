#include <string>
#include <string_view>
#include <utility>

#include "rei/core/detail/enum_text.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/kernel.hpp"

namespace rei::ml {
    auto to_string(ml::path path) noexcept -> std::string_view {
        switch (path) {
        case ml::path::hardware:
            return "hardware";
        case ml::path::generic:
            return "generic";
        case ml::path::converted:
            return "converted";
        }

        std::unreachable();
    }

    auto to_string(ml::engine_kind kind) noexcept -> std::string_view {
        switch (kind) {
        case ml::engine_kind::vk:
            return "vk";
        case ml::engine_kind::metal:
            return "metal";
        case ml::engine_kind::cpu:
            return "cpu";
        }

        std::unreachable();
    }
} // namespace rei::ml

template auto rei::core::detail::enum_text(rei::ml::preference value) -> std::string;
template auto rei::core::detail::enum_text(rei::ml::matrix_units value) -> std::string;
template auto rei::core::detail::enum_text(rei::ml::precision value) -> std::string;
template auto rei::core::detail::enum_text(rei::ml::reduced_axes value) -> std::string;
template auto rei::core::detail::enum_text(rei::ml::shader_language value) -> std::string;
