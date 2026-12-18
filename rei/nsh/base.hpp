#pragma once

#include <expected>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    struct slider_range {
        double start;
        double end;

        auto operator==(const slider_range& other) const -> bool = default;
    };

    using slider_value = std::variant<double, nsh::slider_range>;
    using slider_scale = rei_nsh_scale;
    using axis = rei_nsh_axis;
    using slider_thumb = rei_nsh_slider_thumb;

    namespace detail {
        template <typename Render, typename Value>
        concept renders = std::invocable<Render&, const Value&> &&
                          detail::builds<std::invoke_result_t<Render&, const Value&>>;

        template <> inline auto put<nsh::slider_value>(void* out, const nsh::slider_value& value) -> void {
            auto& into = *static_cast<rei_nsh_slider_ends*>(out);
            if (const auto* range = std::get_if<nsh::slider_range>(&value)) {
                into = rei_nsh_slider_ends{
                    .kind = rei_nsh_slider_kind::range,
                    .start = range->start,
                    .end = range->end,
                };
                return;
            }

            const auto single = *std::get_if<double>(&value);
            into = rei_nsh_slider_ends{
                .kind = rei_nsh_slider_kind::single,
                .start = single,
                .end = single,
            };
        }

        template <> inline auto arrived<nsh::slider_value>(void* event) -> nsh::slider_value {
            const auto& given = *static_cast<rei_nsh_slider_ends*>(event);
            if (given.kind == rei_nsh_slider_kind::range) {
                return nsh::slider_range{.start = given.start, .end = given.end};
            }

            return given.start;
        }

        class control : public nsh::element {
          private:
          protected:
            using nsh::element::element;

            auto _part(rei_nsh_control_part part, nsh::styles given) -> void {
                _apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                    return detail::take_styles(std::move(given))
                        .and_then([&](detail::style_box taken) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_part_style, into, part, taken.release());
                        });
                });
            }

          public:
            template <typename Self, typename Listener>
            auto on_press(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_long_press(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_press_down(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_press_up(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_focus(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_blur(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_key_down(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_key_up(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_wheel(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_touch(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_pan_start(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_pan_end(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_grant(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_reject(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_start(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_move(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_end(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_release(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self, typename Listener>
            auto on_responder_terminate(this Self&& self, Listener listener) -> Self = delete;
            template <typename Self>
            auto claim_touches(this Self&& self, nsh::touch_claim claim) -> Self = delete;
            template <typename Self> auto keep_touches(this Self&& self, bool keep) -> Self = delete;
            template <typename Self, typename Insets>
            auto hit_slop(this Self&& self, Insets insets) -> Self = delete;
            template <typename Self, typename Backdrop>
            auto macos_backdrop(this Self&& self, Backdrop backdrop) -> Self = delete;
            template <typename Self, typename Backdrop>
            auto windows_backdrop(this Self&& self, Backdrop backdrop) -> Self = delete;
            template <typename Self, typename Drags>
            auto window_drag(this Self&& self, Drags drags) -> Self = delete;
            template <typename Self>
            auto window_control(this Self&& self, nsh::window_control control) -> Self = delete;
            template <typename Self>
            auto window_resize(this Self&& self, nsh::resize_edge edge) -> Self = delete;

            template <typename Self, nsh::reactive<std::string_view> Label>
            auto accessibility_label(this Self&& self, Label label) -> Self {
                self.template _bind<std::string_view>(rei_nsh_accessibility_label, std::move(label));
                return std::forward<Self>(self);
            }
        };
    } // namespace detail

    class button : public detail::control {
      private:
      public:
        button() : detail::control(detail::make<detail::element_box>(rei_nsh_button)) {}

        template <typename Self, nsh::reactive<bool> Disabled>
        auto disabled(this Self&& self, Disabled disabled) -> Self {
            self.template _bind<bool>(rei_nsh_disabled, std::move(disabled));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Selected>
        auto selected(this Self&& self, Selected selected) -> Self {
            self.template _bind<bool>(rei_nsh_button_selected, std::move(selected));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_press(this Self&& self, Listener listener) -> Self {
            self.template _listen<void>(rei_nsh_button_on_press, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_press_down(this Self&& self, Listener listener) -> Self {
            self.template _listen<void>(rei_nsh_button_on_press_down, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_press_up(this Self&& self, Listener listener) -> Self {
            self.template _listen<void>(rei_nsh_button_on_press_up, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Busy> auto busy(this Self&& self, Busy busy) -> Self {
            self.template _bind<bool>(rei_nsh_button_busy, std::move(busy));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> HasPopup>
        auto has_popup(this Self&& self, HasPopup has_popup) -> Self {
            self.template _bind<bool>(rei_nsh_button_has_popup, std::move(has_popup));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::edge_insets> Insets>
        auto hit_slop(this Self&& self, Insets insets) -> Self {
            self.template _bind<nsh::edge_insets>(rei_nsh_hit_slop, std::move(insets));
            return std::forward<Self>(self);
        }

        template <typename Self> auto selected_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::selected, std::move(given));
            return std::forward<Self>(self);
        }
    };

    class switch_ : public detail::control {
      private:
      public:
        switch_() : detail::control(detail::make<detail::element_box>(rei_nsh_switch)) {}

        template <typename Self, nsh::reactive<bool> Checked>
        auto checked(this Self&& self, Checked checked) -> Self {
            self.template _bind<bool>(rei_nsh_checked, std::move(checked));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Disabled>
        auto disabled(this Self&& self, Disabled disabled) -> Self {
            self.template _bind<bool>(rei_nsh_disabled, std::move(disabled));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto track_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_track_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto thumb_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_thumb_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<bool> Listener>
        auto on_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<bool>(rei_nsh_checked_on_change, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::edge_insets> Insets>
        auto hit_slop(this Self&& self, Insets insets) -> Self {
            self.template _bind<nsh::edge_insets>(rei_nsh_hit_slop, std::move(insets));
            return std::forward<Self>(self);
        }

        template <typename Self> auto checked_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::checked, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto track_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::track, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto thumb_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::thumb, std::move(given));
            return std::forward<Self>(self);
        }
    };

    class checkbox : public detail::control {
      private:
      public:
        checkbox() : detail::control(detail::make<detail::element_box>(rei_nsh_checkbox)) {}

        template <typename Self, nsh::reactive<bool> Checked>
        auto checked(this Self&& self, Checked checked) -> Self {
            self.template _bind<bool>(rei_nsh_checked, std::move(checked));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Indeterminate>
        auto indeterminate(this Self&& self, Indeterminate indeterminate) -> Self {
            self.template _bind<bool>(rei_nsh_indeterminate, std::move(indeterminate));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Disabled>
        auto disabled(this Self&& self, Disabled disabled) -> Self {
            self.template _bind<bool>(rei_nsh_disabled, std::move(disabled));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto indicator_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_indicator_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self> auto indicator(this Self&& self, nsh::element mark) -> Self {
            self._adopt(rei_nsh_checkbox_indicator, std::move(mark));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<bool> Listener>
        auto on_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<bool>(rei_nsh_checked_on_change, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Invalid>
        auto invalid(this Self&& self, Invalid invalid) -> Self {
            self.template _bind<bool>(rei_nsh_checkbox_invalid, std::move(invalid));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::edge_insets> Insets>
        auto hit_slop(this Self&& self, Insets insets) -> Self {
            self.template _bind<nsh::edge_insets>(rei_nsh_hit_slop, std::move(insets));
            return std::forward<Self>(self);
        }

        template <typename Self> auto checked_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::checked, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto indeterminate_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::indeterminate, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto indicator_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::indicator, std::move(given));
            return std::forward<Self>(self);
        }
    };

    class slider : public detail::control {
      private:
      public:
        slider() : detail::control(detail::make<detail::element_box>(rei_nsh_slider)) {}

        template <typename Self, typename Number>
            requires std::is_arithmetic_v<Number>
        auto value(this Self&& self, Number number) -> Self {
            self.template _bind<nsh::slider_value>(rei_nsh_slider_value,
                                                   nsh::slider_value{static_cast<double>(number)});
            return std::forward<Self>(self);
        }

        template <typename Self> auto value(this Self&& self, nsh::slider_value value) -> Self {
            self.template _bind<nsh::slider_value>(rei_nsh_slider_value, std::move(value));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<nsh::slider_value> Value>
        auto value(this Self&& self, Value value) -> Self {
            self.template _bind<nsh::slider_value>(rei_nsh_slider_value, std::move(value));
            return std::forward<Self>(self);
        }

        template <typename Self, typename Number>
            requires std::is_arithmetic_v<Number>
        auto default_value(this Self&& self, Number number) -> Self {
            self.template _bind<nsh::slider_value>(rei_nsh_slider_default_value,
                                                   nsh::slider_value{static_cast<double>(number)});
            return std::forward<Self>(self);
        }

        template <typename Self> auto default_value(this Self&& self, nsh::slider_value value) -> Self {
            self.template _bind<nsh::slider_value>(rei_nsh_slider_default_value, std::move(value));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<nsh::slider_value> Value>
        auto default_value(this Self&& self, Value value) -> Self {
            self.template _bind<nsh::slider_value>(rei_nsh_slider_default_value, std::move(value));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<double> Min> auto min(this Self&& self, Min min) -> Self {
            self.template _bind<double>(rei_nsh_slider_min, std::move(min));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<double> Max> auto max(this Self&& self, Max max) -> Self {
            self.template _bind<double>(rei_nsh_slider_max, std::move(max));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<double> Step> auto step(this Self&& self, Step step) -> Self {
            self.template _bind<double>(rei_nsh_slider_step, std::move(step));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::slider_scale> Scale>
        auto scale(this Self&& self, Scale scale) -> Self {
            self.template _bind<nsh::slider_scale>(rei_nsh_slider_scale, std::move(scale));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::axis> Axis>
        auto axis(this Self&& self, Axis axis) -> Self {
            self.template _bind<nsh::axis>(rei_nsh_slider_axis, std::move(axis));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Disabled>
        auto disabled(this Self&& self, Disabled disabled) -> Self {
            self.template _bind<bool>(rei_nsh_disabled, std::move(disabled));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Label>
        auto start_accessibility_label(this Self&& self, Label label) -> Self {
            self.template _bind<std::string_view>(rei_nsh_slider_start_accessibility_label, std::move(label));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto track_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_track_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto indicator_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_indicator_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto range_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_slider_range_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto thumb_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_thumb_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::slider_value> Listener>
        auto on_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::slider_value>(rei_nsh_slider_on_change, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::slider_value> Listener>
        auto on_change_end(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::slider_value>(rei_nsh_slider_on_change_end, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self> auto track_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::track, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto indicator_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::indicator, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto range_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::range, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto thumb_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::thumb, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self, detail::renders<nsh::slider_thumb> Render>
        auto render_thumb(this Self&& self, Render render) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                auto rendering = detail::closure(
                    [render = std::move(render)](void* arg) mutable -> std::expected<void, rei::error> {
                        auto& given = *static_cast<rei_nsh_rendered_thumb*>(arg);
                        return detail::give(render(std::as_const(given.thumb)), given.out);
                    });

                return detail::call(rei_nsh_slider_render_thumb, into, rendering);
            });

            return std::forward<Self>(self);
        }
    };

    class progress : public detail::control {
      private:
      public:
        progress() : detail::control(detail::make<detail::element_box>(rei_nsh_progress)) {}

        template <typename Self, nsh::reactive<float> Value>
        auto value(this Self&& self, Value value) -> Self {
            self.template _bind<float>(rei_nsh_progress_value, std::move(value));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Indeterminate>
        auto indeterminate(this Self&& self, Indeterminate indeterminate) -> Self {
            self.template _bind<bool>(rei_nsh_indeterminate, std::move(indeterminate));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto track_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_track_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Classes>
        auto indicator_class(this Self&& self, Classes classes) -> Self {
            self.template _bind<std::string_view>(rei_nsh_indicator_class, std::move(classes));
            return std::forward<Self>(self);
        }

        template <typename Self> auto track_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::track, std::move(given));
            return std::forward<Self>(self);
        }

        template <typename Self> auto indicator_style(this Self&& self, nsh::styles given) -> Self {
            self._part(rei_nsh_control_part::indicator, std::move(given));
            return std::forward<Self>(self);
        }
    };
} // namespace rei::nsh
