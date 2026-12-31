#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/error_code.hpp"

extern "C" {
struct rei_nsh_str {
    const char* data;
    std::size_t size;
};

struct rei_nsh_sink {
    void* data;
    auto (*append)(void* data, rei_nsh_str text) -> void;
};

struct rei_nsh_fn {
    void* data;
    auto (*call)(void* data, void* arg) -> std::int32_t;
    auto (*drop)(void* data) -> void;
};

struct rei_nsh_borrowed {
    void* data;
    auto (*call)(void* data, void* arg) -> void;
};

struct rei_nsh_value_vt {
    auto (*eq)(const void* left, const void* right) -> std::int32_t;
    auto (*drop)(void* value) -> void;
};

struct rei_nsh_node {
    std::uint32_t index;
    std::uint32_t generation;
};

enum class rei_nsh_style_kind : std::int32_t {
    number,
    text,
};

struct rei_nsh_style_value {
    rei_nsh_style_kind kind;
    float number;
    rei_nsh_str text;
};

struct rei_nsh_bounds {
    float x;
    float y;
    float width;
    float height;
};

struct rei_nsh_point {
    float x;
    float y;
};

struct rei_nsh_size {
    float width;
    float height;
};

struct rei_nsh_modifiers {
    bool ctrl;
    bool alt;
    bool shift;
    bool cmd;
    bool alt_graph;
};

struct rei_nsh_press_event {
    rei_nsh_point position;
    rei_nsh_point page_position;
    rei_nsh_modifiers modifiers;
    std::uint32_t clicks;
};

enum class rei_nsh_mouse_button : std::int32_t {
    left,
    right,
    middle,
    back,
    forward,
};

enum class rei_nsh_pointer_type : std::int32_t {
    mouse,
    pen,
    touch,
};

enum class rei_nsh_option_kind : std::int32_t {
    absent,
    given,
};

struct rei_nsh_button_option {
    rei_nsh_option_kind kind;
    rei_nsh_mouse_button button;
};

struct rei_nsh_mouse_event {
    rei_nsh_point position;
    rei_nsh_point page_position;
    rei_nsh_modifiers modifiers;
    rei_nsh_button_option pressed_button;
    rei_nsh_button_option button;
    rei_nsh_pointer_type pointer_type;
    float pressure;
    float tilt_x;
    float tilt_y;
};

struct rei_nsh_key_event {
    rei_nsh_str key;
    rei_nsh_str code;
    rei_nsh_modifiers modifiers;
    bool repeat;
};

struct rei_nsh_scroll_event {
    rei_nsh_point offset;
    rei_nsh_size content_size;
    rei_nsh_size size;
};

enum class rei_nsh_prop_kind : std::int32_t {
    fixed,
    bound,
};

struct rei_nsh_prop {
    rei_nsh_prop_kind kind;
    rei_nsh_fn read;
};

enum class rei_nsh_slider_kind : std::int32_t {
    single,
    range,
};

struct rei_nsh_slider_ends {
    rei_nsh_slider_kind kind;
    double start;
    double end;
};

enum class rei_nsh_scale : std::int32_t {
    linear,
    logarithmic,
};

enum class rei_nsh_axis : std::int32_t {
    horizontal,
    vertical,
};

enum class rei_nsh_submit_behavior : std::int32_t {
    submit,
    blur_and_submit,
    newline,
};

enum class rei_nsh_key_kind : std::int32_t {
    number,
    text,
};

struct rei_nsh_key {
    rei_nsh_key_kind kind;
    std::int64_t number;
    rei_nsh_str text;
};

enum class rei_nsh_log_kind : std::int32_t {
    temporary,
    file,
};

struct rei_nsh_text_option {
    rei_nsh_option_kind kind;
    rei_nsh_str text;
};

struct rei_nsh_size_option {
    rei_nsh_option_kind kind;
    rei_nsh_size size;
};

struct rei_nsh_handler_option {
    rei_nsh_option_kind kind;
    rei_nsh_fn handler;
};

enum class rei_nsh_message_level : std::int32_t {
    error = 1,
    warning = 2,
};

struct rei_nsh_message {
    rei_nsh_message_level level;
    rei_nsh_str text;
};

struct rei_nsh_app_options {
    rei_nsh_log_kind log_kind;
    rei_nsh_str log_file;
    rei_nsh_handler_option on_message;
    rei_nsh_text_option title;
    rei_nsh_text_option app_id;
    rei_nsh_size_option size;
    rei_nsh_handler_option on_error;
    bool windows;
};

enum class rei_nsh_clock : std::int32_t {
    system,
    manual,
};

struct rei_nsh_task_step {
    void* waiting;
    bool done;
    bool abandoned;
};

enum class rei_nsh_easing_kind : std::int32_t {
    linear,
    ease_in,
    ease_out,
    ease_in_out,
    bezier,
};

struct rei_nsh_easing {
    rei_nsh_easing_kind kind;
    float x1;
    float y1;
    float x2;
    float y2;
};

struct rei_nsh_timing {
    std::int64_t duration_ms;
    rei_nsh_easing easing;
    std::int64_t delay_ms;
};

struct rei_nsh_spring {
    float stiffness;
    float damping;
    float mass;
    rei_nsh_option_kind velocity_kind;
    float velocity;
};

enum class rei_nsh_extrapolate : std::int32_t {
    extend,
    clamp,
    identity,
};

struct rei_nsh_interpolation {
    rei_nsh_extrapolate extrapolate_left;
    rei_nsh_extrapolate extrapolate_right;
    rei_nsh_easing easing;
};

struct rei_nsh_floats {
    const float* data;
    std::size_t size;
};

struct rei_nsh_ended {
    rei_nsh_option_kind kind;
    rei_nsh_fn listener;
};

enum class rei_nsh_transform_kind : std::int32_t {
    translate_x,
    translate_y,
    scale,
    scale_x,
    scale_y,
    rotate,
    rotate_x,
    rotate_y,
    skew_x,
    skew_y,
    perspective,
};

struct rei_nsh_transform_step {
    rei_nsh_transform_kind kind;
    float value;
};

enum class rei_nsh_filter_kind : std::int32_t {
    blur,
    brightness,
    contrast,
    grayscale,
    hue_rotate,
    invert,
    opacity,
    saturate,
    sepia,
    drop_shadow,
};

struct rei_nsh_filter {
    rei_nsh_filter_kind kind;
    float amount;
    float offset_x = 0.0F;
    float offset_y = 0.0F;
    std::uint32_t color = 0U;
};

enum class rei_nsh_macos_material : std::int32_t {
    titlebar,
    selection,
    menu,
    popover,
    sidebar,
    header_view,
    sheet,
    window_background,
    hud_window,
    full_screen_ui,
    tool_tip,
    content_background,
    under_window_background,
    under_page_background,
};

enum class rei_nsh_macos_blending : std::int32_t {
    within_window,
    behind_window,
};

enum class rei_nsh_macos_backdrop_state : std::int32_t {
    follows_window,
    active,
    inactive,
};

struct rei_nsh_macos_backdrop {
    rei_nsh_macos_material material = rei_nsh_macos_material::popover;
    rei_nsh_macos_blending blending = rei_nsh_macos_blending::within_window;
    rei_nsh_macos_backdrop_state state = rei_nsh_macos_backdrop_state::active;
};

struct rei_nsh_macos_backdrop_option {
    rei_nsh_option_kind kind;
    rei_nsh_macos_backdrop backdrop;
};

enum class rei_nsh_windows_material : std::int32_t {
    blur,
};

struct rei_nsh_windows_backdrop_option {
    rei_nsh_option_kind kind;
    rei_nsh_windows_material backdrop;
};

struct rei_nsh_drawn_look {
    float opacity;
    std::uint32_t background;
    float border_width;
    std::uint32_t border_color;
    float radius;
    std::uint32_t text_color;
    float text_size;
    float effective_opacity;
    float hit_slop_top;
    float hit_slop_right;
    float hit_slop_bottom;
    float hit_slop_left;
    rei_nsh_option_kind selection_kind;
    std::uint32_t selection_start;
    std::uint32_t selection_end;
    rei_nsh_macos_backdrop_option macos_backdrop;
    rei_nsh_windows_backdrop_option windows_backdrop;
};

struct rei_nsh_text_list {
    void* into;
    void (*add)(void* into, rei_nsh_str text) noexcept;
};

enum class rei_nsh_alert_field : std::int32_t {
    action,
    value,
};

struct rei_nsh_alert_sink {
    void* into;
    void (*write)(void* into, rei_nsh_alert_field field, rei_nsh_str text) noexcept;
};

enum class rei_nsh_dialog_field : std::int32_t {
    title,
    message,
    button,
};

struct rei_nsh_dialog_sink {
    void* into;
    void (*write)(void* into, rei_nsh_dialog_field field, rei_nsh_str text) noexcept;
};

enum class rei_nsh_window_kind : std::int32_t {
    normal,
    dialog,
    panel,
};

enum class rei_nsh_close_cause : std::int32_t {
    close_press,
    escape,
    blur,
    parent_close,
    close,
};

struct rei_nsh_open_change {
    bool open;
    rei_nsh_close_cause reason;
};

enum class rei_nsh_window_mode : std::int32_t {
    normal,
    maximized,
    full_screen,
};

struct rei_nsh_window_state {
    rei_nsh_window_mode mode;
    bool minimized;
    bool visible;
    bool focused;
    rei_nsh_bounds bounds;
    rei_nsh_bounds content_bounds;
    float scale_factor;
};

struct rei_nsh_window_state_option {
    rei_nsh_option_kind kind;
    rei_nsh_window_state state;
};

enum class rei_nsh_toggle : std::int32_t {
    unset,
    off,
    on,
};

enum class rei_nsh_attribute_kind : std::int32_t {
    unset,
    cleared,
    given,
};

enum class rei_nsh_title_bar_style : std::int32_t {
    system,
    hidden,
};

enum class rei_nsh_window_frame : std::int32_t {
    system,
    none,
};

enum class rei_nsh_size_to_content : std::int32_t {
    off,
    both,
    width,
    height,
};

enum class rei_nsh_window_level : std::int32_t {
    normal,
    floating,
    above_dock,
    desktop_icon,
};

enum class rei_nsh_workspaces : std::int32_t {
    current,
    all,
};

enum class rei_nsh_window_backdrop : std::int32_t {
    none,
    window,
    sidebar,
    popover,
    hud,
};

enum class rei_nsh_progress_state : std::int32_t {
    normal,
    indeterminate,
    paused,
    error,
};

struct rei_nsh_window_attributes {
    rei_nsh_option_kind title_kind;
    rei_nsh_str title;
    rei_nsh_option_kind title_bar_kind;
    rei_nsh_title_bar_style title_bar_style;
    rei_nsh_option_kind title_bar_height_kind;
    float title_bar_height;
    rei_nsh_option_kind controls_offset_kind;
    rei_nsh_point controls_offset;
    rei_nsh_option_kind frame_kind;
    rei_nsh_window_frame frame;
    rei_nsh_attribute_kind min_size_kind;
    rei_nsh_size min_size;
    rei_nsh_attribute_kind max_size_kind;
    rei_nsh_size max_size;
    rei_nsh_attribute_kind aspect_ratio_kind;
    float aspect_ratio;
    rei_nsh_option_kind size_to_content_kind;
    rei_nsh_size_to_content size_to_content;
    rei_nsh_toggle resizable;
    rei_nsh_toggle movable;
    rei_nsh_toggle minimizable;
    rei_nsh_toggle maximizable;
    rei_nsh_toggle closable;
    rei_nsh_toggle focusable;
    rei_nsh_toggle activate;
    rei_nsh_toggle close_on_press;
    rei_nsh_toggle close_on_escape;
    rei_nsh_toggle close_on_blur;
    rei_nsh_option_kind level_kind;
    rei_nsh_window_level level;
    rei_nsh_toggle taskbar;
    rei_nsh_option_kind workspaces_kind;
    rei_nsh_workspaces workspaces;
    rei_nsh_toggle transparent;
    rei_nsh_option_kind backdrop_kind;
    rei_nsh_window_backdrop backdrop;
    rei_nsh_toggle shadow;
    rei_nsh_attribute_kind progress_kind;
    rei_nsh_option_kind progress_value_kind;
    float progress_value;
    rei_nsh_progress_state progress_state;
};

enum class rei_nsh_window_control : std::int32_t {
    minimize,
    maximize,
    close,
};

enum class rei_nsh_resize_edge : std::int32_t {
    top,
    bottom,
    left,
    right,
    top_left,
    top_right,
    bottom_left,
    bottom_right,
};

struct rei_nsh_pixels;

struct rei_nsh_pixel_bytes {
    const std::byte* data;
    std::size_t size;
    void* owner;
    auto (*drop)(void* owner) -> void;
};

struct rei_nsh_pixels_sink {
    void* data;
    auto (*take)(void* data, const rei_nsh_pixels* pixels) -> void;
};

struct rei_nsh_pixel_size {
    std::int32_t width;
    std::int32_t height;
};

enum class rei_nsh_menu_role : std::int32_t {
    about,
    hide,
    hide_others,
    show_all,
    quit,
    undo,
    redo,
    cut,
    copy,
    paste,
    select_all,
    minimize,
    zoom,
    toggle_full_screen,
    close,
};

enum class rei_nsh_alert_role : std::int32_t {
    regular,
    cancel,
    destructive,
};

struct rei_nsh_alert_action {
    rei_nsh_str id;
    rei_nsh_str label;
    rei_nsh_alert_role role;
};

struct rei_nsh_alert_input {
    rei_nsh_str default_value;
    rei_nsh_text_option placeholder;
    bool select_text_on_focus;
    bool required;
};

struct rei_nsh_alert {
    rei_nsh_text_option title;
    rei_nsh_text_option description;
    const rei_nsh_alert_action* actions;
    std::size_t count;
    rei_nsh_option_kind input_kind;
    rei_nsh_alert_input input;
    bool sheet;
};

struct rei_nsh_element;
struct rei_nsh_style_slot;
struct rei_nsh_headless;
struct rei_nsh_items;
struct rei_nsh_queue;
struct rei_nsh_call;
struct rei_nsh_window;
struct rei_nsh_menu_item;
struct rei_nsh_navigation;

struct rei_nsh_row {
    rei_nsh_node item;
    rei_nsh_node index;
    rei_nsh_element** out;
};

struct rei_nsh_fallback {
    rei_nsh_str message;
    rei_nsh_element** out;
    rei_nsh_node reset;
};

enum class rei_nsh_list_alignment : std::int32_t {
    top,
    bottom,
};

enum class rei_nsh_scroll_alignment : std::int32_t {
    start,
    center,
    end,
    nearest,
};

struct rei_nsh_reveal_options {
    rei_nsh_scroll_alignment vertical = rei_nsh_scroll_alignment::start;
    rei_nsh_scroll_alignment horizontal = rei_nsh_scroll_alignment::nearest;
    bool animated = true;
};

struct rei_nsh_measurement {
    rei_nsh_bounds frame;
    rei_nsh_point page;
};

struct rei_nsh_measured {
    rei_nsh_option_kind kind;
    rei_nsh_measurement measurement;
};

struct rei_nsh_list_scroll_position {
    std::uint32_t index;
    float offset;
};

struct rei_nsh_scroll_position_measured {
    rei_nsh_option_kind kind;
    rei_nsh_list_scroll_position position;
};

struct rei_nsh_row_range {
    rei_nsh_option_kind kind;
    std::size_t first;
    std::size_t last;
};

struct rei_nsh_viewable_items {
    rei_nsh_row_range viewable;
    rei_nsh_row_range previous;
};

struct rei_nsh_keys;

struct rei_nsh_list_row {
    rei_nsh_node at;
    rei_nsh_element** out;
};

enum class rei_nsh_wheel_mode : std::int32_t {
    points,
    lines,
};

struct rei_nsh_wheel_event {
    rei_nsh_point position;
    rei_nsh_point page_position;
    rei_nsh_point delta;
    rei_nsh_wheel_mode mode;
    rei_nsh_modifiers modifiers;
};

struct rei_nsh_context_menu_event {
    rei_nsh_point position;
    rei_nsh_point page_position;
    rei_nsh_modifiers modifiers;
    rei_nsh_option_kind pointer_kind;
    rei_nsh_pointer_type pointer_type;
};

struct rei_nsh_file_drop_event {
    const rei_nsh_str* uris;
    std::size_t uri_count;
    const rei_nsh_str* mime_types;
    std::size_t mime_type_count;
    rei_nsh_option_kind page_kind;
    rei_nsh_point page_position;
};

enum class rei_nsh_touch_phase : std::int32_t {
    start,
    move,
    end,
    cancel,
};

struct rei_nsh_touch_point {
    std::uint32_t id;
    rei_nsh_point page;
    rei_nsh_point location;
    bool changed;
    rei_nsh_pointer_type pointer_type;
    float pressure;
    float tilt_x;
    float tilt_y;
};

struct rei_nsh_touch_event {
    rei_nsh_touch_phase phase;
    double timestamp;
    const rei_nsh_touch_point* points;
    std::size_t count;
    rei_nsh_modifiers modifiers;
};

struct rei_nsh_pan_event {
    bool cancelled;
    rei_nsh_point origin;
    rei_nsh_point translation;
    float velocity_x;
    float velocity_y;
};

struct rei_nsh_pan_gesture {
    rei_nsh_point position;
    rei_nsh_point origin;
    rei_nsh_point delta;
    float vx;
    float vy;
    std::uint32_t active_touches;
};

struct rei_nsh_responder_event {
    rei_nsh_point location;
    rei_nsh_point page;
    double timestamp;
    rei_nsh_pan_gesture gesture;
    rei_nsh_modifiers modifiers;
};

enum class rei_nsh_responder_phase : std::int32_t {
    grant,
    reject,
    start,
    move,
    end,
    release,
    terminate,
};

enum class rei_nsh_claim_phase : std::int32_t {
    on_start,
    on_move,
};

struct rei_nsh_touch_claim {
    rei_nsh_claim_phase phase = rei_nsh_claim_phase::on_start;
    bool capture = false;
    bool block_native = true;
};

struct rei_nsh_edge_insets {
    float top;
    float right;
    float bottom;
    float left;
};

struct rei_nsh_text_range {
    std::uint32_t start;
    std::uint32_t end;
};

enum class rei_nsh_control_part : std::int32_t {
    selected,
    checked,
    indeterminate,
    track,
    thumb,
    indicator,
    range,
};

struct rei_nsh_styles;

struct rei_nsh_slider_thumb {
    bool start;
};

struct rei_nsh_rendered_thumb {
    rei_nsh_slider_thumb thumb;
    rei_nsh_element** out;
};

enum class rei_nsh_tristate : std::int32_t {
    off,
    on,
    mixed,
};

enum class rei_nsh_accessibility_current : std::int32_t {
    item,
    page,
    step,
    location,
    date,
    time,
};

struct rei_nsh_accessibility_state {
    bool disabled;
    bool selected;
    bool busy;
    bool has_popup;
    bool invalid;
    rei_nsh_option_kind checked_kind;
    rei_nsh_tristate checked;
    rei_nsh_option_kind expanded_kind;
    bool expanded;
    rei_nsh_option_kind pressed_kind;
    rei_nsh_tristate pressed;
    rei_nsh_option_kind current_kind;
    rei_nsh_accessibility_current current;
};

enum class rei_nsh_accessibility_role : std::int32_t {
    none,
    button,
    link,
    search,
    textbox,
    image,
    image_button,
    keyboard_key,
    text,
    adjustable,
    header,
    summary,
    alert,
    checkbox,
    combobox,
    menu,
    menubar,
    menuitem,
    progressbar,
    radio,
    radiogroup,
    scrollbar,
    spinbutton,
    switch_,
    tab,
    tablist,
    timer,
    toolbar,
    list,
    grid,
    table,
    row,
    cell,
    column_header,
    row_group,
    listbox,
    option,
    group,
    region,
    navigation,
    tree,
    tree_item,
    menu_item_checkbox,
    menu_item_radio,
    dialog,
    alert_dialog,
    tab_panel,
};

struct rei_nsh_accessibility_value {
    rei_nsh_option_kind kind;
    rei_nsh_option_kind min_kind;
    float min;
    rei_nsh_option_kind max_kind;
    float max;
    rei_nsh_option_kind now_kind;
    float now;
    rei_nsh_option_kind text_kind;
    rei_nsh_str text;
};

struct rei_nsh_accessibility_node {
    rei_nsh_option_kind role_kind;
    rei_nsh_accessibility_role role;
};

enum class rei_nsh_accessibility_text : std::int32_t {
    label,
    name,
    value,
    description,
};

struct rei_nsh_accessibility_sink {
    void* into;
    void (*write)(void* into, rei_nsh_accessibility_text field, rei_nsh_str text) noexcept;
};

struct rei_nsh_environment {
    bool dark = false;
    bool reduce_motion = false;
    bool screen_reader = false;
    float font_scale = 1.0F;
};

enum class rei_nsh_color_scheme : std::int32_t {
    system,
    light,
    dark,
};

enum class rei_nsh_touch_action_kind : std::int32_t {
    down,
    move,
    up,
    cancel,
    pause,
};

struct rei_nsh_touch_action {
    rei_nsh_touch_action_kind kind;
    rei_nsh_str target;
    rei_nsh_option_kind position_kind;
    rei_nsh_point position;
    rei_nsh_option_kind duration_kind;
    std::uint64_t duration_ms;
};

struct rei_nsh_touch_pointer {
    std::uint32_t id;
    const rei_nsh_touch_action* actions;
    std::size_t count;
};

struct rei_nsh_bytes {
    const std::byte* data;
    std::size_t size;
};

struct rei_nsh_number_option {
    rei_nsh_option_kind kind;
    float number;
};

struct rei_nsh_time_option {
    rei_nsh_option_kind kind;
    std::int64_t nanoseconds;
};

struct rei_nsh_sound_answer {
    std::int32_t status;
    rei_nsh_str text;
    std::int64_t nanoseconds;
};

struct rei_nsh_player_settings {
    float volume;
    float rate;
    bool looped;
};

enum class rei_nsh_player_event_kind : std::int32_t {
    load,
    playing,
    paused,
    progress,
    buffer,
    ended,
    failed,
};

struct rei_nsh_player_event {
    rei_nsh_player_event_kind kind;
    std::int64_t position;
    rei_nsh_time_option duration;
    bool buffering;
    std::int32_t status;
    rei_nsh_str text;
};

enum class rei_nsh_audio_command : std::uint8_t {
    load,
    play,
    stop,
    unload,
    open,
    preload,
    resume,
    pause,
    seek,
    set,
    close,
};

struct rei_nsh_audio_call {
    rei_nsh_audio_command command;
    rei_nsh_str source;
    rei_nsh_number_option volume;
    rei_nsh_number_option rate;
    rei_nsh_time_option position;
};

auto rei_nsh_fail(rei_nsh_str text) -> void;
auto rei_nsh_log_failure(rei_nsh_str text) -> void;
auto rei_nsh_uncaught(rei_nsh_str what, rei_nsh_str text) -> void;

auto rei_nsh_signal(rei_nsh_sink failure, rei_nsh_node* out, void* value, const rei_nsh_value_vt* vtable)
    -> std::int32_t;
auto rei_nsh_computed(rei_nsh_sink failure, rei_nsh_node* out, rei_nsh_fn compute,
                      const rei_nsh_value_vt* vtable) -> std::int32_t;
auto rei_nsh_read(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_borrowed reader) -> std::int32_t;
auto rei_nsh_read_untracked(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_borrowed reader) -> std::int32_t;
auto rei_nsh_write(rei_nsh_sink failure, rei_nsh_node kept, void* value, const rei_nsh_value_vt* vtable)
    -> std::int32_t;
auto rei_nsh_effect(rei_nsh_sink failure, rei_nsh_fn run) -> std::int32_t;
auto rei_nsh_cleanup(rei_nsh_sink failure, rei_nsh_fn run) -> std::int32_t;
auto rei_nsh_batch(rei_nsh_sink failure, rei_nsh_borrowed run) -> std::int32_t;
auto rei_nsh_untracked(rei_nsh_sink failure, rei_nsh_borrowed run) -> std::int32_t;
auto rei_nsh_provide_context(rei_nsh_sink failure, const void* key, void* value,
                             const rei_nsh_value_vt* vtable) -> std::int32_t;
auto rei_nsh_use_context(rei_nsh_sink failure, const void* key, rei_nsh_borrowed reader) -> std::int32_t;
auto rei_nsh_global(rei_nsh_sink failure, rei_nsh_node* out, bool* present, const void* key) -> std::int32_t;
auto rei_nsh_global_make(rei_nsh_sink failure, rei_nsh_node* out, const void* key, void* value,
                         const rei_nsh_value_vt* vtable) -> std::int32_t;
auto rei_nsh_element_ref(rei_nsh_sink failure, rei_nsh_node* out) -> std::int32_t;

auto rei_nsh_animated_value(rei_nsh_sink failure, rei_nsh_node* out, float value) -> std::int32_t;
auto rei_nsh_animated_set(rei_nsh_sink failure, rei_nsh_node kept, float value) -> std::int32_t;
auto rei_nsh_animated_stop(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_animated_timing(rei_nsh_sink failure, rei_nsh_node kept, float target, rei_nsh_timing timing,
                             rei_nsh_ended ended) -> std::int32_t;
auto rei_nsh_animated_spring(rei_nsh_sink failure, rei_nsh_node kept, float target, rei_nsh_spring spring,
                             rei_nsh_ended ended) -> std::int32_t;
auto rei_nsh_animated_read(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_fn reader) -> std::int32_t;
auto rei_nsh_interpolate(rei_nsh_sink failure, rei_nsh_node* out, rei_nsh_node kept, rei_nsh_floats input,
                         rei_nsh_floats output, rei_nsh_interpolation how) -> std::int32_t;
auto rei_nsh_bind_opacity(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_bind_transform(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_transform_kind kind,
                            rei_nsh_node kept) -> std::int32_t;

auto rei_nsh_view(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_text(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_str content) -> std::int32_t;
auto rei_nsh_text_bound(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn content) -> std::int32_t;
auto rei_nsh_child(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* child) -> std::int32_t;
auto rei_nsh_on_press(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_long_press(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_press_down(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_press_up(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_mouse_enter(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_mouse_leave(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_layout(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_focus(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_blur(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_key_down(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_key_up(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_mouse_move(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_mouse_up(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_wheel(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_context_menu(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_file_drop(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_touch(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_pan_start(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_on_pan_end(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_on_responder(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_responder_phase phase,
                          rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_claim_touches(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_touch_claim claim)
    -> std::int32_t;
auto rei_nsh_keep_touches(rei_nsh_sink failure, rei_nsh_element* element, bool keep) -> std::int32_t;
auto rei_nsh_hit_slop(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop insets) -> std::int32_t;
auto rei_nsh_test_id(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_str name) -> std::int32_t;
auto rei_nsh_focusable(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop focusable)
    -> std::int32_t;
auto rei_nsh_tooltip(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* tip) -> std::int32_t;
auto rei_nsh_accessibility_description(rei_nsh_sink failure, rei_nsh_element* element,
                                       rei_nsh_prop description) -> std::int32_t;
auto rei_nsh_accessibility_value_put(void* out, const rei_nsh_accessibility_value* given) -> void;
auto rei_nsh_accessibility_value_of(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop value)
    -> std::int32_t;
auto rei_nsh_accessible(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop accessible)
    -> std::int32_t;
auto rei_nsh_accessibility_hint(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop hint)
    -> std::int32_t;
auto rei_nsh_accessibility_role_of(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop role)
    -> std::int32_t;
auto rei_nsh_accessibility_state_of(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop state)
    -> std::int32_t;
auto rei_nsh_accessibility_hidden(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop hidden)
    -> std::int32_t;
auto rei_nsh_backdrop_macos(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop backdrop)
    -> std::int32_t;
auto rei_nsh_backdrop_windows(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop backdrop)
    -> std::int32_t;
auto rei_nsh_tw(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_str classes) -> std::int32_t;
auto rei_nsh_tw_bound(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn classes) -> std::int32_t;
auto rei_nsh_style(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_str key, rei_nsh_style_value value)
    -> std::int32_t;
auto rei_nsh_style_bound(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_str key, rei_nsh_fn value)
    -> std::int32_t;
auto rei_nsh_style_put(rei_nsh_sink failure, rei_nsh_style_slot* slot, rei_nsh_style_value value)
    -> std::int32_t;
auto rei_nsh_styles_new(rei_nsh_sink failure, rei_nsh_styles** out) -> std::int32_t;
auto rei_nsh_styles_put(rei_nsh_sink failure, rei_nsh_styles* style, rei_nsh_str key,
                        rei_nsh_style_value value) -> std::int32_t;
auto rei_nsh_styles_bound(rei_nsh_sink failure, rei_nsh_styles* style, rei_nsh_str key, rei_nsh_fn value)
    -> std::int32_t;
auto rei_nsh_styles_free(rei_nsh_styles* style) -> void;
auto rei_nsh_attach_ref(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_focus(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_blur(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_scroll_to(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_point offset, bool animated)
    -> std::int32_t;
auto rei_nsh_scroll_to_end(rei_nsh_sink failure, rei_nsh_node kept, bool animated) -> std::int32_t;
auto rei_nsh_scroll_to_index(rei_nsh_sink failure, rei_nsh_node kept, std::uint32_t index,
                             float view_position, float view_offset, bool animated) -> std::int32_t;
auto rei_nsh_reveal(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_reveal_options options) -> std::int32_t;
auto rei_nsh_measure(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_fn done) -> std::int32_t;
auto rei_nsh_measure_scroll_position(rei_nsh_sink failure, rei_nsh_node kept, rei_nsh_fn done)
    -> std::int32_t;
auto rei_nsh_element_free(rei_nsh_element* element) -> void;

auto rei_nsh_image(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_prop source) -> std::int32_t;
auto rei_nsh_image_on_error(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_pixels_make(rei_nsh_sink failure, rei_nsh_pixels** out, std::uint32_t width,
                         std::uint32_t height, rei_nsh_pixel_bytes bytes) -> std::int32_t;
auto rei_nsh_pixels_free(rei_nsh_pixels* pixels) -> void;
auto rei_nsh_image_pixels(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_prop source) -> std::int32_t;
auto rei_nsh_image_on_load(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_scroll(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_scroll_horizontal(rei_nsh_sink failure, rei_nsh_element* element) -> std::int32_t;
auto rei_nsh_scroll_on_scroll(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_input(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_input_value(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop text) -> std::int32_t;
auto rei_nsh_input_placeholder(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop text)
    -> std::int32_t;
auto rei_nsh_input_max_length(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop length)
    -> std::int32_t;
auto rei_nsh_input_submit_behavior(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop behavior)
    -> std::int32_t;
auto rei_nsh_input_on_change(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_input_on_submit(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_input_on_key_press(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_input_default_value(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop text)
    -> std::int32_t;
auto rei_nsh_input_masked(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop masked)
    -> std::int32_t;
auto rei_nsh_input_multiline(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop multiline)
    -> std::int32_t;
auto rei_nsh_input_readonly(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop readonly)
    -> std::int32_t;
auto rei_nsh_input_auto_focus(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop focus)
    -> std::int32_t;
auto rei_nsh_input_select_text_on_focus(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop select)
    -> std::int32_t;
auto rei_nsh_input_selected_range(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop range)
    -> std::int32_t;
auto rei_nsh_input_on_selection_change(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_input_on_content_size_change(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_virtual_list(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_prop count, rei_nsh_fn row)
    -> std::int32_t;
auto rei_nsh_position_index(rei_nsh_sink failure, rei_nsh_node kept, std::size_t* out) -> std::int32_t;
auto rei_nsh_position_count(rei_nsh_sink failure, rei_nsh_node kept, std::size_t* out) -> std::int32_t;
auto rei_nsh_virtual_list_keys(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn keys)
    -> std::int32_t;
auto rei_nsh_keys_put(rei_nsh_sink failure, rei_nsh_keys* keys, const rei_nsh_key* given, std::size_t count)
    -> std::int32_t;
auto rei_nsh_virtual_list_alignment(rei_nsh_sink failure, rei_nsh_element* element,
                                    rei_nsh_list_alignment alignment) -> std::int32_t;
auto rei_nsh_virtual_list_follow_end(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop threshold)
    -> std::int32_t;
auto rei_nsh_virtual_list_estimated_item_size(rei_nsh_sink failure, rei_nsh_element* element,
                                              rei_nsh_prop size) -> std::int32_t;
auto rei_nsh_virtual_list_header(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* header)
    -> std::int32_t;
auto rei_nsh_virtual_list_footer(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* footer)
    -> std::int32_t;
auto rei_nsh_virtual_list_empty(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* empty)
    -> std::int32_t;
auto rei_nsh_virtual_list_on_load_more(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_virtual_list_on_viewable_items_change(rei_nsh_sink failure, rei_nsh_element* element,
                                                   rei_nsh_fn listener) -> std::int32_t;

enum class rei_nsh_target_kind : std::int32_t {
    wayland,
    x11,
    win32,
    metal,
};

struct rei_nsh_target {
    rei_nsh_target_kind kind;
    void* display;
    void* surface;
    std::uint32_t window;
};

struct rei_nsh_extent {
    std::uint32_t width;
    std::uint32_t height;
};

enum class rei_nsh_surface_layer : std::int32_t {
    over_content,
    under_content,
};

struct rei_nsh_surface;

auto rei_nsh_surface_view(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn listener,
                          rei_nsh_surface_layer layer) -> std::int32_t;
auto rei_nsh_surface_clone(const rei_nsh_surface* surface) -> rei_nsh_surface*;
auto rei_nsh_surface_free(rei_nsh_surface* surface) -> void;
auto rei_nsh_surface_extent(const rei_nsh_surface* surface) -> rei_nsh_extent;
auto rei_nsh_surface_open(const rei_nsh_surface* surface) -> bool;
auto rei_nsh_surface_target(const rei_nsh_surface* surface) -> rei_nsh_target;

auto rei_nsh_button(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_switch(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_checkbox(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_slider(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_progress(rei_nsh_sink failure, rei_nsh_element** out) -> std::int32_t;
auto rei_nsh_disabled(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop disabled) -> std::int32_t;
auto rei_nsh_accessibility_label(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop label)
    -> std::int32_t;
auto rei_nsh_checked(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop checked) -> std::int32_t;
auto rei_nsh_indeterminate(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop indeterminate)
    -> std::int32_t;
auto rei_nsh_track_class(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop classes)
    -> std::int32_t;
auto rei_nsh_thumb_class(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop classes)
    -> std::int32_t;
auto rei_nsh_indicator_class(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop classes)
    -> std::int32_t;
auto rei_nsh_checked_on_change(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_button_selected(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop selected)
    -> std::int32_t;
auto rei_nsh_button_on_press(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_button_on_press_down(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_button_on_press_up(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_checkbox_indicator(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_element* mark)
    -> std::int32_t;
auto rei_nsh_slider_value(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop value) -> std::int32_t;
auto rei_nsh_slider_default_value(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop value)
    -> std::int32_t;
auto rei_nsh_slider_min(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop min) -> std::int32_t;
auto rei_nsh_slider_max(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop max) -> std::int32_t;
auto rei_nsh_slider_step(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop step) -> std::int32_t;
auto rei_nsh_slider_scale(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop scale) -> std::int32_t;
auto rei_nsh_slider_axis(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop axis) -> std::int32_t;
auto rei_nsh_slider_start_accessibility_label(rei_nsh_sink failure, rei_nsh_element* element,
                                              rei_nsh_prop label) -> std::int32_t;
auto rei_nsh_slider_range_class(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop classes)
    -> std::int32_t;
auto rei_nsh_slider_on_change(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_slider_on_change_end(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_progress_value(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop value)
    -> std::int32_t;
auto rei_nsh_button_busy(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop busy) -> std::int32_t;
auto rei_nsh_button_has_popup(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop has_popup)
    -> std::int32_t;
auto rei_nsh_checkbox_invalid(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop invalid)
    -> std::int32_t;
auto rei_nsh_part_style(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_control_part part,
                        rei_nsh_styles* style) -> std::int32_t;
auto rei_nsh_slider_render_thumb(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_fn render)
    -> std::int32_t;

auto rei_nsh_when(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn condition, rei_nsh_fn then)
    -> std::int32_t;
auto rei_nsh_when_otherwise(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn condition,
                            rei_nsh_fn then, rei_nsh_fn otherwise) -> std::int32_t;
auto rei_nsh_dynamic(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn builder) -> std::int32_t;
auto rei_nsh_catch_error(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn view, rei_nsh_fn fallback)
    -> std::int32_t;
auto rei_nsh_each(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_fn items, rei_nsh_fn row)
    -> std::int32_t;
auto rei_nsh_item(rei_nsh_sink failure, rei_nsh_items* items, void* value, const rei_nsh_value_vt* vtable,
                  rei_nsh_key key) -> std::int32_t;
auto rei_nsh_reset(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;

auto rei_nsh_run_app(rei_nsh_sink failure, rei_nsh_fn root, rei_nsh_app_options options) -> std::int32_t;
auto rei_nsh_serve(rei_nsh_sink failure, rei_nsh_fn root, rei_nsh_app_options options) -> std::int32_t;
auto rei_nsh_web_main() -> void;
auto rei_nsh_run_in_memory(rei_nsh_sink failure, rei_nsh_fn root, rei_nsh_app_options options,
                           std::uint16_t columns, std::uint16_t rows, rei_nsh_sink shown) -> std::int32_t;
auto rei_nsh_restore_terminal() -> void;
auto rei_nsh_quit(rei_nsh_sink failure) -> std::int32_t;
auto rei_nsh_dispatcher(rei_nsh_sink failure, rei_nsh_queue** out) -> std::int32_t;
auto rei_nsh_post(rei_nsh_sink failure, rei_nsh_queue* queue, rei_nsh_fn run) -> std::int32_t;
auto rei_nsh_queue_free(rei_nsh_queue* queue) -> void;

auto rei_nsh_set_timeout(rei_nsh_sink failure, rei_nsh_node* out, std::uint64_t milliseconds, rei_nsh_fn run)
    -> std::int32_t;
auto rei_nsh_set_interval(rei_nsh_sink failure, rei_nsh_node* out, std::uint64_t milliseconds, rei_nsh_fn run)
    -> std::int32_t;
auto rei_nsh_spawn(rei_nsh_sink failure, rei_nsh_node* out, rei_nsh_fn resume) -> std::int32_t;
auto rei_nsh_spawned_cancel(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_spawned_detach(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_await_delay(rei_nsh_sink failure, rei_nsh_task_step* step, std::uint64_t milliseconds)
    -> std::int32_t;
auto rei_nsh_await_frame(rei_nsh_sink failure, rei_nsh_task_step* step) -> std::int32_t;
auto rei_nsh_await_call(rei_nsh_sink failure, rei_nsh_call** out, rei_nsh_task_step* step) -> std::int32_t;
auto rei_nsh_call_answer(rei_nsh_sink failure, const rei_nsh_call* call) -> std::int32_t;
auto rei_nsh_call_free(rei_nsh_call* call) -> void;
auto rei_nsh_await_alert(rei_nsh_sink failure, rei_nsh_task_step* step, const rei_nsh_alert* alert,
                         rei_nsh_alert_sink answer) -> std::int32_t;

auto rei_nsh_window_new(rei_nsh_sink failure, rei_nsh_window** out) -> std::int32_t;
auto rei_nsh_window_id(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_str name) -> std::int32_t;
auto rei_nsh_window_set_kind(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_window_kind kind)
    -> std::int32_t;
auto rei_nsh_window_title(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_prop title) -> std::int32_t;
auto rei_nsh_window_open(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_prop open) -> std::int32_t;
auto rei_nsh_window_parent(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_str name) -> std::int32_t;
auto rei_nsh_window_modal(rei_nsh_sink failure, rei_nsh_window* window, bool modal) -> std::int32_t;
auto rei_nsh_window_set_attributes(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_prop attributes)
    -> std::int32_t;
auto rei_nsh_window_attributes_put(void* out, const rei_nsh_window_attributes* given) -> void;
auto rei_nsh_window_default_size(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_size size)
    -> std::int32_t;
auto rei_nsh_window_on_open_change(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_window_on_close_press(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_window_content(rei_nsh_sink failure, rei_nsh_window* window, rei_nsh_fn builder) -> std::int32_t;
auto rei_nsh_window_element(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_window* window)
    -> std::int32_t;
auto rei_nsh_window_free(rei_nsh_window* window) -> void;
auto rei_nsh_windows(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_element* const* windows,
                     std::size_t count) -> std::int32_t;

auto rei_nsh_current_window(rei_nsh_sink failure, rei_nsh_node* out) -> std::int32_t;
auto rei_nsh_window_ref_state(rei_nsh_sink failure, rei_nsh_node window, rei_nsh_window_state_option* out)
    -> std::int32_t;
auto rei_nsh_window_ref_resize(rei_nsh_sink failure, rei_nsh_node window, rei_nsh_size size) -> std::int32_t;
auto rei_nsh_window_ref_minimize(rei_nsh_sink failure, rei_nsh_node window) -> std::int32_t;
auto rei_nsh_window_ref_restore(rei_nsh_sink failure, rei_nsh_node window) -> std::int32_t;
auto rei_nsh_window_ref_set_mode(rei_nsh_sink failure, rei_nsh_node window, rei_nsh_window_mode mode)
    -> std::int32_t;
auto rei_nsh_window_ref_show(rei_nsh_sink failure, rei_nsh_node window) -> std::int32_t;
auto rei_nsh_window_ref_hide(rei_nsh_sink failure, rei_nsh_node window) -> std::int32_t;
auto rei_nsh_window_ref_focus(rei_nsh_sink failure, rei_nsh_node window) -> std::int32_t;
auto rei_nsh_window_ref_close(rei_nsh_sink failure, rei_nsh_node window) -> std::int32_t;
auto rei_nsh_window_ref_set(rei_nsh_sink failure, rei_nsh_node window, const rei_nsh_window_attributes* given)
    -> std::int32_t;
auto rei_nsh_window_ref_title_bar(rei_nsh_sink failure, rei_nsh_node window, rei_nsh_edge_insets* out)
    -> std::int32_t;
auto rei_nsh_window_drag(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_prop drags) -> std::int32_t;
auto rei_nsh_window_control_of(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_window_control control)
    -> std::int32_t;
auto rei_nsh_window_resize(rei_nsh_sink failure, rei_nsh_element* element, rei_nsh_resize_edge edge)
    -> std::int32_t;
auto rei_nsh_pixel_ratio(rei_nsh_sink failure, float* out) -> std::int32_t;
auto rei_nsh_dark(rei_nsh_sink failure, bool* out) -> std::int32_t;
auto rei_nsh_reduce_motion(rei_nsh_sink failure, bool* out) -> std::int32_t;
auto rei_nsh_screen_reader(rei_nsh_sink failure, bool* out) -> std::int32_t;
auto rei_nsh_font_scale(rei_nsh_sink failure, float* out) -> std::int32_t;
auto rei_nsh_set_color_scheme(rei_nsh_sink failure, rei_nsh_color_scheme scheme) -> std::int32_t;
auto rei_nsh_set_tokens(rei_nsh_sink failure, rei_nsh_str theme) -> std::int32_t;

auto rei_nsh_on_engine_thread(rei_nsh_sink failure) -> std::int32_t;
auto rei_nsh_sound_load(rei_nsh_sink failure, rei_nsh_node* out, rei_nsh_str source, rei_nsh_fn loaded)
    -> std::int32_t;
auto rei_nsh_sound_decode(rei_nsh_sink failure, rei_nsh_node* out, rei_nsh_bytes encoded, rei_nsh_fn loaded)
    -> std::int32_t;
auto rei_nsh_sound_play(rei_nsh_sink failure, rei_nsh_node kept, float volume, float rate) -> std::int32_t;
auto rei_nsh_sound_stop(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_sound_close(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_player_open(rei_nsh_sink failure, rei_nsh_node* out, rei_nsh_str source,
                         rei_nsh_player_settings settings, rei_nsh_fn listener) -> std::int32_t;
auto rei_nsh_player_play(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_player_preload(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_player_pause(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_player_seek(rei_nsh_sink failure, rei_nsh_node kept, std::uint64_t nanoseconds) -> std::int32_t;
auto rei_nsh_player_volume(rei_nsh_sink failure, rei_nsh_node kept, float volume) -> std::int32_t;
auto rei_nsh_player_rate(rei_nsh_sink failure, rei_nsh_node kept, float rate) -> std::int32_t;
auto rei_nsh_player_looped(rei_nsh_sink failure, rei_nsh_node kept, bool looped) -> std::int32_t;
auto rei_nsh_player_close(rei_nsh_sink failure, rei_nsh_node kept) -> std::int32_t;
auto rei_nsh_player_progress_interval() -> std::uint64_t;

auto rei_nsh_menu_item_new(rei_nsh_sink failure, rei_nsh_menu_item** out, rei_nsh_str label) -> std::int32_t;
auto rei_nsh_menu_separator(rei_nsh_sink failure, rei_nsh_menu_item** out) -> std::int32_t;
auto rei_nsh_menu_role_item(rei_nsh_sink failure, rei_nsh_menu_item** out, rei_nsh_menu_role role)
    -> std::int32_t;
auto rei_nsh_menu_submenu(rei_nsh_sink failure, rei_nsh_menu_item** out, rei_nsh_str label,
                          rei_nsh_menu_item* const* items, std::size_t count) -> std::int32_t;
auto rei_nsh_menu_item_shortcut(rei_nsh_sink failure, rei_nsh_menu_item* item, rei_nsh_str keystroke)
    -> std::int32_t;
auto rei_nsh_menu_item_disabled(rei_nsh_sink failure, rei_nsh_menu_item* item, bool disabled) -> std::int32_t;
auto rei_nsh_menu_item_checked(rei_nsh_sink failure, rei_nsh_menu_item* item, bool checked) -> std::int32_t;
auto rei_nsh_menu_item_on_select(rei_nsh_sink failure, rei_nsh_menu_item* item, rei_nsh_fn listener)
    -> std::int32_t;
auto rei_nsh_menu_item_free(rei_nsh_menu_item* item) -> void;
auto rei_nsh_set_application_menu(rei_nsh_sink failure, rei_nsh_menu_item* const* items, std::size_t count)
    -> std::int32_t;

auto rei_nsh_navigation_new(rei_nsh_sink failure, rei_nsh_navigation** out, bool page) -> std::int32_t;
auto rei_nsh_navigation_child(rei_nsh_sink failure, rei_nsh_navigation* made, rei_nsh_element* kid)
    -> std::int32_t;
auto rei_nsh_navigation_element(rei_nsh_sink failure, rei_nsh_element** out, rei_nsh_navigation* made)
    -> std::int32_t;
auto rei_nsh_navigation_free(rei_nsh_navigation* made) -> void;
auto rei_nsh_nav_page_title(rei_nsh_sink failure, rei_nsh_navigation* page, rei_nsh_prop title)
    -> std::int32_t;
auto rei_nsh_nav_page_header_back_visible(rei_nsh_sink failure, rei_nsh_navigation* page,
                                          rei_nsh_prop visible) -> std::int32_t;
auto rei_nsh_nav_page_pop_on_back(rei_nsh_sink failure, rei_nsh_navigation* page, rei_nsh_prop pops)
    -> std::int32_t;
auto rei_nsh_nav_page_on_dismiss(rei_nsh_sink failure, rei_nsh_navigation* page, rei_nsh_fn listener)
    -> std::int32_t;

auto rei_nsh_headless_start(rei_nsh_sink failure, rei_nsh_headless** out, rei_nsh_fn root,
                            rei_nsh_clock clock, bool windows) -> std::int32_t;
auto rei_nsh_headless_first_render(rei_nsh_sink failure, rei_nsh_headless* app) -> std::int32_t;
auto rei_nsh_headless_run_for(rei_nsh_sink failure, rei_nsh_headless* app, std::uint64_t milliseconds)
    -> std::int32_t;
auto rei_nsh_headless_window_ids(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_text_list ids)
    -> std::int32_t;
auto rei_nsh_headless_window_attributes(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str name,
                                        rei_nsh_borrowed seen) -> std::int32_t;
auto rei_nsh_headless_press_window_close(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str name)
    -> std::int32_t;
auto rei_nsh_headless_pending_dialog(rei_nsh_sink failure, rei_nsh_headless* app, bool* shown,
                                     rei_nsh_dialog_sink dialog) -> std::int32_t;
auto rei_nsh_headless_answer_dialog(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str button,
                                    rei_nsh_text_option text) -> std::int32_t;
auto rei_nsh_headless_dismiss_dialog(rei_nsh_sink failure, rei_nsh_headless* app) -> std::int32_t;
auto rei_nsh_headless_back(rei_nsh_sink failure, rei_nsh_headless* app) -> std::int32_t;
auto rei_nsh_headless_wait_for(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_press(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_long_press(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_hover(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_shows(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str text) -> std::int32_t;
auto rei_nsh_headless_layout(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                             rei_nsh_bounds* out) -> std::int32_t;
auto rei_nsh_headless_drawn(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                            rei_nsh_drawn_look* look, rei_nsh_borrowed transform, rei_nsh_borrowed filters,
                            rei_nsh_borrowed backdrop_filters, rei_nsh_text_list parent,
                            rei_nsh_text_list children) -> std::int32_t;
auto rei_nsh_headless_type_text(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                                rei_nsh_str text) -> std::int32_t;
auto rei_nsh_headless_submit(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_press_key(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str keys)
    -> std::int32_t;
auto rei_nsh_headless_hold_keys(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str keys, bool down)
    -> std::int32_t;
auto rei_nsh_headless_scroll(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                             float distance) -> std::int32_t;
auto rei_nsh_headless_drag(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                           rei_nsh_point offset) -> std::int32_t;
auto rei_nsh_headless_fail_images(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str url)
    -> std::int32_t;
auto rei_nsh_headless_load_image(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                                 rei_nsh_pixel_size size) -> std::int32_t;
auto rei_nsh_headless_set_pixel_ratio(rei_nsh_sink failure, rei_nsh_headless* app, float ratio)
    -> std::int32_t;
auto rei_nsh_headless_wheel(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                            rei_nsh_point delta) -> std::int32_t;
auto rei_nsh_headless_right_click(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector)
    -> std::int32_t;
auto rei_nsh_headless_drop_files(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                                 const rei_nsh_str* uris, std::size_t count) -> std::int32_t;
auto rei_nsh_headless_touch(rei_nsh_sink failure, rei_nsh_headless* app,
                            const rei_nsh_touch_pointer* pointers, std::size_t count) -> std::int32_t;
auto rei_nsh_headless_accessibility(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                                    rei_nsh_accessibility_node* out, rei_nsh_accessibility_sink texts)
    -> std::int32_t;
auto rei_nsh_headless_set_environment(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_environment given)
    -> std::int32_t;
auto rei_nsh_headless_accessibility_state(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_str selector,
                                          rei_nsh_accessibility_state* out) -> std::int32_t;
auto rei_nsh_headless_audio_calls(rei_nsh_sink failure, rei_nsh_headless* app, rei_nsh_borrowed each)
    -> std::int32_t;
auto rei_nsh_headless_end_audio(rei_nsh_sink failure, rei_nsh_headless* app) -> std::int32_t;
auto rei_nsh_headless_free(rei_nsh_headless* app) -> void;
}

namespace rei::nsh::detail {
    template <auto destroy> struct deleter {
        auto operator()(auto* pointer) const noexcept -> void { destroy(pointer); }
    };

    using element_box = std::unique_ptr<rei_nsh_element, detail::deleter<rei_nsh_element_free>>;
    using headless_box = std::unique_ptr<rei_nsh_headless, detail::deleter<rei_nsh_headless_free>>;
    using queue_box = std::unique_ptr<rei_nsh_queue, detail::deleter<rei_nsh_queue_free>>;
    using call_box = std::unique_ptr<rei_nsh_call, detail::deleter<rei_nsh_call_free>>;

    template <typename T> struct unwrapped {
        using type = T;
    };

    template <typename T> struct unwrapped<std::expected<T, rei::error>> {
        using type = T;
    };

    template <typename Result>
    using expected_for =
        std::expected<typename detail::unwrapped<std::remove_cvref_t<Result>>::type, rei::error>;

    template <typename T> inline constexpr bool is_comparable = std::equality_comparable<T>;

    template <template <typename...> typename ContainerType, typename... Args>
        requires requires { typename ContainerType<Args...>::allocator_type; }
    inline constexpr bool is_comparable<ContainerType<Args...>> =
        std::equality_comparable<ContainerType<Args...>> &&
        detail::is_comparable<typename ContainerType<Args...>::value_type>;

    template <typename T, std::size_t Size>
    inline constexpr bool is_comparable<std::array<T, Size>> = detail::is_comparable<T>;

    template <typename T> inline constexpr bool is_comparable<std::optional<T>> = detail::is_comparable<T>;

    template <typename First, typename Second>
    inline constexpr bool is_comparable<std::pair<First, Second>> =
        detail::is_comparable<First> && detail::is_comparable<Second>;

    inline constexpr auto kept_limit = 32uz;

    inline auto failure_text(const rei::error& failed) -> std::string {
        auto text = std::format("{} ({})", failed.code().message(), failed.code().category().name());
        if (!failed.detail().empty()) {
            text += ": " + failed.detail();
        }

        return text;
    }

    class kept_errors {
      private:
        std::mutex m_lock;
        std::vector<rei::error> m_errors;

      public:
        auto keep(rei::error error) -> void {
            auto lock = std::scoped_lock{m_lock};
            if (m_errors.size() == detail::kept_limit) {
                m_errors.erase(m_errors.begin());
            }
            m_errors.push_back(std::move(error));
        }

        [[nodiscard]] auto drain() -> std::optional<rei::error> {
            auto lock = std::scoped_lock{m_lock};
            if (m_errors.empty()) {
                return std::nullopt;
            }

            auto first = std::move(m_errors.front());
            m_errors.clear();
            return first;
        }

        [[nodiscard]] auto take(std::string_view text) -> std::optional<rei::error> {
            auto lock = std::scoped_lock{m_lock};
            for (auto at = m_errors.rbegin(); at != m_errors.rend(); at++) {
                if (detail::failure_text(*at) == text) {
                    auto taken = std::move(*at);
                    m_errors.erase(std::next(at).base());
                    return taken;
                }
            }

            return std::nullopt;
        }
    };

    inline thread_local detail::kept_errors* kept = nullptr;

    template <typename... Args> using operation = auto (*)(rei_nsh_sink, Args...) -> std::int32_t;

    inline auto sink_into(std::string& into) -> rei_nsh_sink {
        return rei_nsh_sink{
            .data = &into,
            .append = [](void* data, rei_nsh_str text) noexcept -> void {
                static_cast<std::string*>(data)->append(text.data, text.size);
            },
        };
    }

    template <typename... Args>
    [[nodiscard]] auto call(detail::operation<Args...> run, std::type_identity_t<Args>... args)
        -> std::expected<void, rei::error> {
        auto message = std::string{};
        auto status = run(detail::sink_into(message), args...);
        if (status == 0) {
            return {};
        }

        static_assert(std::to_underlying(nsh::error_code::no_backend) == 1 &&
                      std::to_underlying(nsh::error_code::not_main_thread) == 2 &&
                      std::to_underlying(nsh::error_code::platform) == 3 &&
                      std::to_underlying(nsh::error_code::disposed) == 4 &&
                      std::to_underlying(nsh::error_code::off_engine_thread) == 5 &&
                      std::to_underlying(nsh::error_code::on_engine_thread) == 6 &&
                      std::to_underlying(nsh::error_code::closed) == 7 &&
                      std::to_underlying(nsh::error_code::empty_element) == 8 &&
                      std::to_underlying(nsh::error_code::invalid_style) == 9 &&
                      std::to_underlying(nsh::error_code::failed) == 11 &&
                      std::to_underlying(nsh::error_code::step) == 12 &&
                      std::to_underlying(nsh::error_code::not_allowed) == 13 &&
                      std::to_underlying(nsh::error_code::network) == 14 &&
                      std::to_underlying(nsh::error_code::decode) == 15 &&
                      std::to_underlying(nsh::error_code::not_supported) == 16 &&
                      std::to_underlying(nsh::error_code::limit_exceeded) == 17 &&
                      std::to_underlying(nsh::error_code::unavailable) == 18);
        return std::unexpected(rei::error{static_cast<nsh::error_code>(status), std::move(message)});
    }

    template <typename Owner, typename... Args>
    [[nodiscard]] auto make(detail::operation<typename Owner::pointer*, Args...> run,
                            std::type_identity_t<Args>... args) -> std::expected<Owner, rei::error> {
        auto made = typename Owner::pointer{};
        return detail::call(run, &made, args...).transform([&] -> Owner { return Owner{made}; });
    }

    template <typename Run, typename... Args>
    [[nodiscard]] auto attempt(Run& run, Args&&... args)
        -> detail::expected_for<std::invoke_result_t<Run&, Args...>> {
#if defined(__cpp_exceptions)
        try {
#endif
            if constexpr (std::is_void_v<std::invoke_result_t<Run&, Args...>>) {
                std::invoke(run, std::forward<Args>(args)...);
                return {};
            } else {
                return std::invoke(run, std::forward<Args>(args)...);
            }
#if defined(__cpp_exceptions)
        } catch (const std::bad_expected_access<rei::error>& thrown) {
            return std::unexpected(thrown.error());
        } catch (const std::system_error& thrown) {
            return std::unexpected(rei::error{thrown.code(), thrown.what()});
        } catch (const std::exception& thrown) {
            return std::unexpected(rei::error{nsh::error_code::exception, thrown.what()});
        } catch (...) {
            return std::unexpected(rei::error{nsh::error_code::exception});
        }
#endif
    }

    template <typename Run> auto closure(Run run) -> rei_nsh_fn {
        return rei_nsh_fn{
            .data = new Run(std::move(run)),
            .call = [](void* data, void* arg) noexcept -> std::int32_t {
                auto ran = detail::attempt(*static_cast<Run*>(data), arg);
                if (ran) {
                    return 0;
                }

                auto text = detail::failure_text(ran.error());
                if (detail::kept != nullptr) {
                    detail::kept->keep(std::move(ran.error()));
                }

                rei_nsh_fail(rei_nsh_str{.data = text.data(), .size = text.size()});
                return 1;
            },
            .drop = [](void* data) noexcept -> void { delete static_cast<Run*>(data); },
        };
    }

    template <typename Run> auto borrow(Run& run) -> rei_nsh_borrowed {
        return rei_nsh_borrowed{
            .data = std::addressof(run),
            .call = [](void* data, void* arg) noexcept -> void { (*static_cast<Run*>(data))(arg); },
        };
    }

    template <typename Event> auto arrived(void* event) -> Event {
        return *static_cast<Event*>(event);
    }

    template <typename Event, typename Listener> auto hearing(Listener listener) -> rei_nsh_fn {
        return detail::closure(
            [listener = std::move(listener)](void* event) mutable -> std::expected<void, rei::error> {
                if constexpr (std::is_void_v<Event>) {
                    return detail::attempt(listener);
                } else if constexpr (std::invocable<Listener&, const Event&>) {
                    const auto given = detail::arrived<Event>(event);
                    return detail::attempt(listener, given);
                } else {
                    return detail::attempt(listener);
                }
            });
    }

    using node = std::expected<rei_nsh_node, nsh::error_code>;

    template <typename T> auto same_value(const void* left, const void* right) noexcept -> std::int32_t {
        auto compare = [&] -> bool { return *static_cast<const T*>(left) == *static_cast<const T*>(right); };
        auto same = detail::attempt(compare);
        if (!same) {
            constexpr auto what = std::string_view{"a comparison"};
            auto text = detail::failure_text(same.error());
            rei_nsh_uncaught(rei_nsh_str{.data = what.data(), .size = what.size()},
                             rei_nsh_str{.data = text.data(), .size = text.size()});
        }
        if (!same && detail::kept != nullptr) {
            detail::kept->keep(std::move(same.error()));
        }

        return static_cast<std::int32_t>(same.value_or(false));
    }

    template <typename T> auto same_outcome(const void* left, const void* right) noexcept -> std::int32_t {
        const auto& first = *static_cast<const std::expected<T, rei::error>*>(left);
        const auto& second = *static_cast<const std::expected<T, rei::error>*>(right);
        if (first.has_value() != second.has_value()) {
            return 0;
        }
        if (!first) {
            return static_cast<std::int32_t>(first.error().code() == second.error().code() &&
                                             first.error().detail() == second.error().detail());
        }

        return detail::same_value<T>(std::addressof(*first), std::addressof(*second));
    }

    template <typename T>
    inline constexpr auto value_vt = rei_nsh_value_vt{
        .eq = [] -> decltype(rei_nsh_value_vt::eq) {
            if constexpr (detail::is_comparable<T>) {
                return detail::same_value<T>;
            } else {
                return nullptr;
            }
        }(),
        .drop = [](void* value) noexcept -> void { delete static_cast<T*>(value); },
    };

    template <typename T>
    inline constexpr auto memo_vt = rei_nsh_value_vt{
        .eq = [] -> decltype(rei_nsh_value_vt::eq) {
            if constexpr (detail::is_comparable<T>) {
                return detail::same_outcome<T>;
            } else {
                return nullptr;
            }
        }(),
        .drop = [](void* value) noexcept -> void {
            delete static_cast<std::expected<T, rei::error>*>(value);
        },
    };
} // namespace rei::nsh::detail
