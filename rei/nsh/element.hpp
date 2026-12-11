#pragma once

#include <concepts>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    class element;
    class region;

    using point = rei_nsh_point;
    using size = rei_nsh_size;
    using modifiers = rei_nsh_modifiers;
    using press_event = rei_nsh_press_event;
    using mouse_event = rei_nsh_mouse_event;
    using scroll_event = rei_nsh_scroll_event;
    using bounds = rei_nsh_bounds;
    using submit_behavior = rei_nsh_submit_behavior;

    struct key_event {
        std::string key;
        std::string code;
        nsh::modifiers modifiers;
        bool repeat;
    };

    template <typename Listener, typename Event>
    concept listener_of = yields<Listener, void> ||
                          (std::invocable<Listener&, const Event&> &&
                           (std::convertible_to<std::invoke_result_t<Listener&, const Event&>, void> ||
                            std::convertible_to<std::invoke_result_t<Listener&, const Event&>,
                                                std::expected<void, rei::error>>));

    namespace detail {
        inline auto hand_over(nsh::element made) -> std::expected<detail::element_box, rei::error>;

        template <typename Value> auto style_value(const Value& value) -> rei_nsh_style_value {
            if constexpr (std::convertible_to<const Value&, float>) {
                return rei_nsh_style_value{
                    .kind = rei_nsh_style_kind::number,
                    .number = static_cast<float>(value),
                    .text = {},
                };
            } else {
                auto viewed = std::string_view{value};
                return rei_nsh_style_value{
                    .kind = rei_nsh_style_kind::text,
                    .number = 0.0F,
                    .text = {.data = viewed.data(), .size = viewed.size()},
                };
            }
        }

        template <nsh::yields<std::string_view> Produce> auto bound_text(Produce produce) -> rei_nsh_fn {
            return detail::closure(
                [produce = std::move(produce)](void* out) mutable -> std::expected<void, rei::error> {
                    auto produced = detail::attempt(produce);
                    return produced.transform([out](const auto& value) -> void {
                        auto viewed = std::string_view{value};
                        auto& into = *static_cast<rei_nsh_sink*>(out);
                        into.append(into.data, rei_nsh_str{.data = viewed.data(), .size = viewed.size()});
                    });
                });
        }

        template <typename T> auto put(void* out, const T& value) -> void {
            *static_cast<T*>(out) = value;
        }

        template <typename T, nsh::yields<T> Produce> auto reading(Produce produce) -> rei_nsh_fn {
            if constexpr (std::same_as<T, std::string_view>) {
                return detail::bound_text(std::move(produce));
            } else {
                return detail::closure(
                    [produce = std::move(produce)](void* out) mutable -> std::expected<void, rei::error> {
                        auto produced = detail::attempt(produce);
                        return produced.transform([out](const auto& current) -> void {
                            detail::put<T>(out, static_cast<T>(current));
                        });
                    });
            }
        }

        template <typename T, nsh::reactive<T> Value> auto prop(Value value) -> rei_nsh_prop {
            if constexpr (std::invocable<Value&>) {
                return rei_nsh_prop{
                    .kind = rei_nsh_prop_kind::bound,
                    .read = detail::reading<T>(std::move(value)),
                };
            } else {
                return rei_nsh_prop{
                    .kind = rei_nsh_prop_kind::fixed,
                    .read = detail::reading<T>([fixed = std::move(value)] -> const Value& { return fixed; }),
                };
            }
        }

        template <typename Event> auto arrived(void* event) -> Event {
            return *static_cast<Event*>(event);
        }

        template <> inline auto arrived<std::string_view>(void* event) -> std::string_view {
            const auto& given = *static_cast<rei_nsh_str*>(event);
            return {given.data, given.size};
        }

        template <> inline auto arrived<nsh::key_event>(void* event) -> nsh::key_event {
            const auto& given = *static_cast<rei_nsh_key_event*>(event);
            return nsh::key_event{
                .key = std::string{given.key.data, given.key.size},
                .code = std::string{given.code.data, given.code.size},
                .modifiers = given.modifiers,
                .repeat = given.repeat,
            };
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
    } // namespace detail

    class element_ref {
      private:
        detail::node m_node;

        friend class nsh::element;

      public:
        element_ref() : m_node(detail::make_node(rei_nsh_element_ref)) {}

        [[nodiscard]] auto scroll_to_end(bool animated) const -> std::expected<void, rei::error> {
            if (!m_node) {
                return std::unexpected(rei::error{m_node.error(), "when it was made"});
            }

            return detail::call(rei_nsh_scroll_to_end, *m_node, animated);
        }
    };

    class element {
      private:
        detail::element_box m_box;
        std::unique_ptr<rei::error> m_error;

        friend auto detail::hand_over(nsh::element made) -> std::expected<detail::element_box, rei::error>;
        friend class nsh::region;

      protected:
        explicit element(std::expected<detail::element_box, rei::error> made) {
            if (made) {
                m_box = std::move(*made);
            } else {
                m_error = std::make_unique<rei::error>(std::move(made.error()));
            }
        }

        template <std::invocable<rei_nsh_element*> Change> auto _apply(Change change) -> void {
            if (m_error) {
                return;
            }

            auto applied =
                m_box ? change(m_box.get())
                      : std::expected<void, rei::error>{std::unexpect, nsh::error_code::empty_element};
            if (!applied) {
                m_box.reset();
                m_error = std::make_unique<rei::error>(std::move(applied.error()));
            }
        }

        template <typename Event, typename Listener>
        auto _listen(detail::operation<rei_nsh_element*, rei_nsh_fn> listen, Listener listener) -> void {
            _apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                auto heard = detail::closure(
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

                return detail::call(listen, into, heard);
            });
        }

        template <typename T, typename Value>
        auto _bind(detail::operation<rei_nsh_element*, rei_nsh_prop> bind, Value value) -> void {
            _apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(bind, into, detail::prop<T>(std::move(value)));
            });
        }

        auto _adopt(detail::operation<rei_nsh_element*, rei_nsh_element*> adopt, nsh::element kid) -> void;

      public:
        [[nodiscard]] auto error() const -> std::optional<rei::error> {
            if (m_error) {
                return *m_error;
            }
            if (!m_box) {
                return rei::error{nsh::error_code::empty_element};
            }

            return std::nullopt;
        }

        template <typename Self> auto child(this Self&& self, nsh::element kid) -> Self {
            self._adopt(rei_nsh_child, std::move(kid));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::press_event> Listener>
        auto on_press(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::press_event>(rei_nsh_on_press, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::press_event> Listener>
        auto on_long_press(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::press_event>(rei_nsh_on_long_press, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::press_event> Listener>
        auto on_press_down(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::press_event>(rei_nsh_on_press_down, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::press_event> Listener>
        auto on_press_up(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::press_event>(rei_nsh_on_press_up, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::mouse_event> Listener>
        auto on_mouse_enter(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::mouse_event>(rei_nsh_on_mouse_enter, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::mouse_event> Listener>
        auto on_mouse_leave(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::mouse_event>(rei_nsh_on_mouse_leave, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::bounds> Listener>
        auto on_layout(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::bounds>(rei_nsh_on_layout, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_focus(this Self&& self, Listener listener) -> Self {
            self.template _listen<void>(rei_nsh_on_focus, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_blur(this Self&& self, Listener listener) -> Self {
            self.template _listen<void>(rei_nsh_on_blur, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::key_event> Listener>
        auto on_key_down(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::key_event>(rei_nsh_on_key_down, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::key_event> Listener>
        auto on_key_up(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::key_event>(rei_nsh_on_key_up, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self> auto element_ref(this Self&& self, nsh::element_ref handle) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                if (!handle.m_node) {
                    return std::unexpected(rei::error{handle.m_node.error(), "when it was made"});
                }

                return detail::call(rei_nsh_attach_ref, into, *handle.m_node);
            });

            return std::forward<Self>(self);
        }

        template <typename Self> auto tw(this Self&& self, std::string_view classes) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_tw, into,
                                    rei_nsh_str{.data = classes.data(), .size = classes.size()});
            });

            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<std::string_view> Classes>
        auto tw(this Self&& self, Classes classes) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_tw_bound, into, detail::bound_text(std::move(classes)));
            });

            return std::forward<Self>(self);
        }

        template <typename Self>
        auto style(this Self&& self, std::string_view key, std::string_view value) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_style, into, rei_nsh_str{.data = key.data(), .size = key.size()},
                                    detail::style_value(value));
            });

            return std::forward<Self>(self);
        }

        template <typename Self, typename Number>
            requires std::is_arithmetic_v<Number>
        auto style(this Self&& self, std::string_view key, Number value) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_style, into, rei_nsh_str{.data = key.data(), .size = key.size()},
                                    detail::style_value(static_cast<float>(value)));
            });

            return std::forward<Self>(self);
        }

        template <typename Self, typename Value>
            requires nsh::yields<Value, float> || nsh::yields<Value, std::string_view>
        auto style(this Self&& self, std::string_view key, Value value) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                auto bound = detail::closure([value = std::move(value)](
                                                 void* slot) mutable -> std::expected<void, rei::error> {
                    auto produced = detail::attempt(value);
                    return produced.and_then([slot](const auto& current) -> std::expected<void, rei::error> {
                        return detail::call(rei_nsh_style_put, static_cast<rei_nsh_style_slot*>(slot),
                                            detail::style_value(current));
                    });
                });

                return detail::call(rei_nsh_style_bound, into,
                                    rei_nsh_str{.data = key.data(), .size = key.size()}, bound);
            });

            return std::forward<Self>(self);
        }
    };

    class view : public nsh::element {
      private:
      public:
        view() : nsh::element(detail::make<detail::element_box>(rei_nsh_view)) {}
    };

    class text : public nsh::element {
      private:
      public:
        explicit text(std::string_view content)
            : nsh::element(detail::make<detail::element_box>(
                  rei_nsh_text, rei_nsh_str{.data = content.data(), .size = content.size()})) {}

        template <nsh::yields<std::string_view> Content>
        explicit text(Content content)
            : nsh::element(detail::make<detail::element_box>(rei_nsh_text_bound,
                                                             detail::bound_text(std::move(content)))) {}
    };

    class image : public nsh::element {
      private:
      public:
        template <nsh::reactive<std::string_view> Source>
        explicit image(Source source)
            : nsh::element(detail::make<detail::element_box>(
                  rei_nsh_image, detail::prop<std::string_view>(std::move(source)))) {}

        template <typename Self, typename Kid> auto child(this Self&& self, Kid&& kid) -> Self = delete;

        template <typename Self, nsh::listener_of<std::string_view> Listener>
        auto on_error(this Self&& self, Listener listener) -> Self {
            self.template _listen<std::string_view>(rei_nsh_image_on_error, std::move(listener));
            return std::forward<Self>(self);
        }
    };

    class scroll : public nsh::element {
      private:
      public:
        scroll() : nsh::element(detail::make<detail::element_box>(rei_nsh_scroll)) {}

        template <typename Self> auto horizontal(this Self&& self) -> Self {
            self._apply([](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_scroll_horizontal, into);
            });

            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::scroll_event> Listener>
        auto on_scroll(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::scroll_event>(rei_nsh_scroll_on_scroll, std::move(listener));
            return std::forward<Self>(self);
        }
    };

    class input : public nsh::element {
      private:
      public:
        input() : nsh::element(detail::make<detail::element_box>(rei_nsh_input)) {}

        template <typename Self, typename Kid> auto child(this Self&& self, Kid&& kid) -> Self = delete;

        template <typename Self, nsh::reactive<std::string_view> Text>
        auto value(this Self&& self, Text text) -> Self {
            self.template _bind<std::string_view>(rei_nsh_input_value, std::move(text));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Text>
        auto placeholder(this Self&& self, Text text) -> Self {
            self.template _bind<std::string_view>(rei_nsh_input_placeholder, std::move(text));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::uint32_t> Length>
        auto max_length(this Self&& self, Length length) -> Self {
            self.template _bind<std::uint32_t>(rei_nsh_input_max_length, std::move(length));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::submit_behavior> Behavior>
        auto submit_behavior(this Self&& self, Behavior behavior) -> Self {
            self.template _bind<nsh::submit_behavior>(rei_nsh_input_submit_behavior, std::move(behavior));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<std::string_view> Listener>
        auto on_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<std::string_view>(rei_nsh_input_on_change, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<std::string_view> Listener>
        auto on_submit(this Self&& self, Listener listener) -> Self {
            self.template _listen<std::string_view>(rei_nsh_input_on_submit, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<std::string_view> Listener>
        auto on_key_press(this Self&& self, Listener listener) -> Self {
            self.template _listen<std::string_view>(rei_nsh_input_on_key_press, std::move(listener));
            return std::forward<Self>(self);
        }
    };

    inline auto detail::hand_over(nsh::element made) -> std::expected<detail::element_box, rei::error> {
        if (made.m_error) {
            return std::unexpected(std::move(*made.m_error));
        }
        if (!made.m_box) {
            return std::unexpected(rei::error{nsh::error_code::empty_element});
        }

        return std::move(made.m_box);
    }

    inline auto element::_adopt(detail::operation<rei_nsh_element*, rei_nsh_element*> adopt, nsh::element kid)
        -> void {
        _apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
            return detail::hand_over(std::move(kid))
                .and_then([&](detail::element_box given) -> std::expected<void, rei::error> {
                    return detail::call(adopt, into, given.release());
                });
        });
    }

    namespace detail {
        template <typename Built>
        auto give(Built&& built, rei_nsh_element** out) -> std::expected<void, rei::error> {
            return std::expected<nsh::element, rei::error>{std::forward<Built>(built)}
                .and_then(detail::hand_over)
                .transform([out](detail::element_box made) -> void { *out = made.release(); });
        }

        template <yields<nsh::element> Root>
        auto root(Root root, std::shared_ptr<detail::kept_errors> errors) -> rei_nsh_fn {
            return detail::closure([root = std::move(root), errors = std::move(errors)](
                                       void* out) mutable -> std::expected<void, rei::error> {
                detail::kept = errors.get();
                return detail::give(root(), static_cast<rei_nsh_element**>(out));
            });
        }
    } // namespace detail
} // namespace rei::nsh
