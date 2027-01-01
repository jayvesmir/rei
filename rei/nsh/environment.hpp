#pragma once

#include <expected>
#include <string_view>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/detail/formatters.hpp"

namespace rei::nsh {
    using color_scheme = rei_nsh_color_scheme;

    [[nodiscard]] inline auto dark() -> std::expected<bool, rei::error> {
        auto dark = false;
        return detail::call(rei_nsh_dark, &dark).transform([&] -> bool { return dark; });
    }

    [[nodiscard]] inline auto reduce_motion() -> std::expected<bool, rei::error> {
        auto reduced = false;
        return detail::call(rei_nsh_reduce_motion, &reduced).transform([&] -> bool { return reduced; });
    }

    [[nodiscard]] inline auto screen_reader() -> std::expected<bool, rei::error> {
        auto running = false;
        return detail::call(rei_nsh_screen_reader, &running).transform([&] -> bool { return running; });
    }

    [[nodiscard]] inline auto font_scale() -> std::expected<float, rei::error> {
        auto scale = 1.0F;
        return detail::call(rei_nsh_font_scale, &scale).transform([&] -> float { return scale; });
    }

    [[nodiscard]] inline auto set_color_scheme(nsh::color_scheme scheme) -> std::expected<void, rei::error> {
        return detail::call(rei_nsh_set_color_scheme, scheme);
    }

    [[nodiscard]] inline auto set_tokens(std::string_view theme) -> std::expected<void, rei::error> {
        return detail::call(rei_nsh_set_tokens, rei_nsh_str{.data = theme.data(), .size = theme.size()});
    }
} // namespace rei::nsh
