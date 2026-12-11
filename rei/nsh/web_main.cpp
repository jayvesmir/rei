#include "rei/nsh/main.hpp"

extern "C" auto rei_nsh_web_main() -> void {
    rei::nsh::detail::serve(rei::nsh::make_app());
}
