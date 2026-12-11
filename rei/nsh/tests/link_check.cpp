#include "rei/nsh/main.hpp"
#include "rei/nsh/nsh.hpp"

namespace rei::nsh {
    auto make_app() -> nsh::app {
        return nsh::app{.root = [] -> nsh::text { return nsh::text("rei::nsh link check"); }};
    }
} // namespace rei::nsh
