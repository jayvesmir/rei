#pragma once

#include <concepts>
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
    using modifiers = rei_nsh_modifiers;
    using press_event = rei_nsh_press_event;
    using mouse_event = rei_nsh_mouse_event;
    using bounds = rei_nsh_bounds;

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
    } // namespace detail

    class element {
      private:
        detail::element_box m_box;
        std::unique_ptr<rei::error> m_error;

        template <typename Change> auto _apply(Change change) -> void {
            if (m_error) {
                return;
            }

            auto applied =
                m_box ? change()
                      : std::expected<void, rei::error>{std::unexpect, nsh::error_code::empty_element};
            if (!applied) {
                m_box.reset();
                m_error = std::make_unique<rei::error>(std::move(applied.error()));
            }
        }

        template <typename Event, typename Listener>
        auto _listen(detail::operation<rei_nsh_element*, rei_nsh_fn> listen, Listener listener) -> void {
            _apply([&] -> std::expected<void, rei::error> {
                auto heard = detail::closure(
                    [listener = std::move(listener)](void* event) mutable -> std::expected<void, rei::error> {
                        if constexpr (std::invocable<Listener&, const Event&>) {
                            return detail::attempt(listener, std::as_const(*static_cast<Event*>(event)));
                        } else {
                            return detail::attempt(listener);
                        }
                    });

                return detail::call(listen, m_box.get(), heard);
            });
        }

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
            self._apply([&] -> std::expected<void, rei::error> {
                return detail::hand_over(std::move(kid))
                    .and_then([&](detail::element_box given) -> std::expected<void, rei::error> {
                        return detail::call(rei_nsh_child, self.m_box.get(), given.release());
                    });
            });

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

        template <typename Self> auto tw(this Self&& self, std::string_view classes) -> Self {
            self._apply([&] -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_tw, self.m_box.get(),
                                    rei_nsh_str{.data = classes.data(), .size = classes.size()});
            });

            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<std::string_view> Classes>
        auto tw(this Self&& self, Classes classes) -> Self {
            self._apply([&] -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_tw_bound, self.m_box.get(),
                                    detail::bound_text(std::move(classes)));
            });

            return std::forward<Self>(self);
        }

        template <typename Self>
        auto style(this Self&& self, std::string_view key, std::string_view value) -> Self {
            self._apply([&] -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_style, self.m_box.get(),
                                    rei_nsh_str{.data = key.data(), .size = key.size()},
                                    detail::style_value(value));
            });

            return std::forward<Self>(self);
        }

        template <typename Self, typename Number>
            requires std::is_arithmetic_v<Number>
        auto style(this Self&& self, std::string_view key, Number value) -> Self {
            self._apply([&] -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_style, self.m_box.get(),
                                    rei_nsh_str{.data = key.data(), .size = key.size()},
                                    detail::style_value(static_cast<float>(value)));
            });

            return std::forward<Self>(self);
        }

        template <typename Self, typename Value>
            requires nsh::yields<Value, float> || nsh::yields<Value, std::string_view>
        auto style(this Self&& self, std::string_view key, Value value) -> Self {
            self._apply([&] -> std::expected<void, rei::error> {
                auto bound = detail::closure([value = std::move(value)](
                                                 void* slot) mutable -> std::expected<void, rei::error> {
                    auto produced = detail::attempt(value);
                    return produced.and_then([slot](const auto& current) -> std::expected<void, rei::error> {
                        return detail::call(rei_nsh_style_put, static_cast<rei_nsh_style_slot*>(slot),
                                            detail::style_value(current));
                    });
                });

                return detail::call(rei_nsh_style_bound, self.m_box.get(),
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

    inline auto detail::hand_over(nsh::element made) -> std::expected<detail::element_box, rei::error> {
        if (made.m_error) {
            return std::unexpected(std::move(*made.m_error));
        }
        if (!made.m_box) {
            return std::unexpected(rei::error{nsh::error_code::empty_element});
        }

        return std::move(made.m_box);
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
