#pragma once

#include <cstdint>
#include <cstdlib>
#include <print>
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
    } // namespace detail
} // namespace rei::nsh
