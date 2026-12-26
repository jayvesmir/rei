#include <string_view>
#include <utility>

#include "rei/ml/engine_types.hpp"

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
