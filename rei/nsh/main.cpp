#include <cstdint>

#include "rei/nsh/main.hpp"

auto main() -> std::int32_t {
    return rei::nsh::detail::main_status(rei::nsh::make_app());
}
