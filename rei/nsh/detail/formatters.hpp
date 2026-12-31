#pragma once

#include <format>

#include "rei/core/detail/formatters.hpp"
#include "rei/nsh/detail/abi.hpp"

template <> struct std::formatter<rei_nsh_close_cause> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_color_scheme> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_message_level> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_mouse_button> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_pointer_type> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_progress_state> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_touch_phase> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_wheel_mode> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_window_kind> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_window_level> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei_nsh_window_mode> : rei::core::detail::enum_formatter {};

template <> struct std::formatter<rei_nsh_extent> : rei::core::detail::extent_formatter {};
template <> struct std::formatter<rei_nsh_pixel_size> : rei::core::detail::extent_formatter {};
template <> struct std::formatter<rei_nsh_size> : rei::core::detail::extent_formatter {};
