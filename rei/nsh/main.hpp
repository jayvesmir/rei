#pragma once

#include <cstdint>
#include <cstdlib>
#include <print>
#include <string>
#include <utility>

#include "rei/nsh/app.hpp"

namespace rei::nsh {
    auto make_app() -> nsh::app;

    namespace detail {
        inline auto main_status(nsh::app made) -> std::int32_t {
            auto ran = nsh::run_app(std::move(made.root), made.options);
            if (!ran) {
                std::println(stderr, "rei::nsh: {}", detail::failure_text(ran.error()));
                return EXIT_FAILURE;
            }

            return EXIT_SUCCESS;
        }

        inline auto serve(nsh::app made) -> void {
            auto served = detail::launch(rei_nsh_serve, made.root, made.options);
            if (!served) {
                auto text = "rei::nsh: " + detail::failure_text(served.error());
                rei_nsh_log_failure(rei_nsh_str{.data = text.data(), .size = text.size()});
            }
        }
    } // namespace detail
} // namespace rei::nsh
