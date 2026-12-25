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
} // namespace rei::ml
