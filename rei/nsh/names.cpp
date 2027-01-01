#include <string>

#include "rei/core/detail/enum_text.hpp"
#include "rei/nsh/audio.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/styled.hpp"

template auto rei::core::detail::enum_text(rei_nsh_close_cause value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_color_scheme value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_message_level value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_mouse_button value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_pointer_type value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_progress_state value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_touch_phase value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_wheel_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_window_kind value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_window_level value) -> std::string;
template auto rei::core::detail::enum_text(rei_nsh_window_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::nsh::player_state value) -> std::string;
template auto rei::core::detail::enum_text(rei::nsh::blend_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::nsh::glass_effect value) -> std::string;
