#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"
#include "rei/nsh/task.hpp"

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
    using list_alignment = rei_nsh_list_alignment;
    using scroll_alignment = rei_nsh_scroll_alignment;
    using reveal_options = rei_nsh_reveal_options;
    using measurement = rei_nsh_measurement;
    using list_scroll_position = rei_nsh_list_scroll_position;

    struct key_event {
        std::string key;
        std::string code;
        nsh::modifiers modifiers;
        bool repeat;
    };

    struct row_range {
        std::size_t first;
        std::size_t last;

        auto operator==(const row_range& other) const -> bool = default;
    };

    struct viewable_items {
        std::optional<nsh::row_range> viewable;
        std::optional<nsh::row_range> previous;
    };

    template <typename Listener, typename Event>
    concept listener_of = yields<Listener, void> ||
                          (std::invocable<Listener&, const Event&> &&
                           (std::convertible_to<std::invoke_result_t<Listener&, const Event&>, void> ||
                            std::convertible_to<std::invoke_result_t<Listener&, const Event&>,
                                                std::expected<void, rei::error>>));

    class position {
      private:
        detail::node m_node;

        [[nodiscard]] auto _read(detail::operation<rei_nsh_node, std::size_t*> part) const
            -> std::expected<std::size_t, rei::error> {
            if (!m_node) {
                return std::unexpected(rei::error{m_node.error(), "when it was made"});
            }

            auto read = std::size_t{};
            return detail::call(part, *m_node, &read).transform([&] -> std::size_t { return read; });
        }

      public:
        explicit position(rei_nsh_node node) : m_node(node) {}

        [[nodiscard]] auto index() const -> std::expected<std::size_t, rei::error> {
            return _read(rei_nsh_position_index);
        }

        [[nodiscard]] auto count() const -> std::expected<std::size_t, rei::error> {
            return _read(rei_nsh_position_count);
        }
    };

    namespace detail {
        inline auto hand_over(nsh::element made) -> std::expected<detail::element_box, rei::error>;

        template <typename Result>
        concept builds = std::convertible_to<Result, nsh::element> ||
                         std::convertible_to<Result, std::expected<nsh::element, rei::error>>;

        template <typename Items>
        using items_of = detail::unwrapped<std::remove_cvref_t<std::invoke_result_t<Items&>>>::type;

        template <typename Row>
        concept row_at =
            std::invocable<Row&, nsh::position> && detail::builds<std::invoke_result_t<Row&, nsh::position>>;

        template <typename Key>
        concept key_like = std::integral<Key> || std::convertible_to<const Key&, std::string_view>;

        template <typename Keys>
        concept key_list = std::invocable<Keys&> && std::ranges::input_range<detail::items_of<Keys>> &&
                           detail::key_like<std::ranges::range_value_t<detail::items_of<Keys>>>;

        template <typename Key> auto item_key(const Key& key) -> rei_nsh_key {
            if constexpr (std::integral<Key>) {
                return rei_nsh_key{
                    .kind = rei_nsh_key_kind::number,
                    .number = static_cast<std::int64_t>(key),
                    .text = {},
                };
            } else {
                auto viewed = std::string_view{key};
                return rei_nsh_key{
                    .kind = rei_nsh_key_kind::text,
                    .number = 0,
                    .text = {.data = viewed.data(), .size = viewed.size()},
                };
            }
        }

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

        template <>
        inline auto arrived<std::optional<nsh::measurement>>(void* event) -> std::optional<nsh::measurement> {
            const auto& given = *static_cast<rei_nsh_measured*>(event);
            if (given.kind == rei_nsh_option_kind::absent) {
                return std::nullopt;
            }

            return given.measurement;
        }

        template <>
        inline auto arrived<std::optional<nsh::list_scroll_position>>(void* event)
            -> std::optional<nsh::list_scroll_position> {
            const auto& given = *static_cast<rei_nsh_scroll_position_measured*>(event);
            if (given.kind == rei_nsh_option_kind::absent) {
                return std::nullopt;
            }

            return given.position;
        }

        inline auto range_of(const rei_nsh_row_range& given) -> std::optional<nsh::row_range> {
            if (given.kind == rei_nsh_option_kind::absent) {
                return std::nullopt;
            }

            return nsh::row_range{.first = given.first, .last = given.last};
        }

        template <> inline auto arrived<nsh::viewable_items>(void* event) -> nsh::viewable_items {
            const auto& given = *static_cast<rei_nsh_viewable_items*>(event);
            return nsh::viewable_items{
                .viewable = detail::range_of(given.viewable),
                .previous = detail::range_of(given.previous),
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

        [[nodiscard]] auto _made() const -> std::expected<rei_nsh_node, rei::error> {
            if (!m_node) {
                return std::unexpected(rei::error{m_node.error(), "when it was made"});
            }

            return *m_node;
        }

        template <typename... Args>
        auto _send(detail::operation<rei_nsh_node, Args...> command, std::type_identity_t<Args>... args) const
            -> std::expected<void, rei::error> {
            return _made().and_then([&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                return detail::call(command, kept, args...);
            });
        }

      public:
        element_ref() : m_node(detail::make_node(rei_nsh_element_ref)) {}

        [[nodiscard]] auto focus() const -> std::expected<void, rei::error> { return _send(rei_nsh_focus); }

        [[nodiscard]] auto blur() const -> std::expected<void, rei::error> { return _send(rei_nsh_blur); }

        [[nodiscard]] auto scroll_to(nsh::point offset, bool animated) const
            -> std::expected<void, rei::error> {
            return _send(rei_nsh_scroll_to, offset, animated);
        }

        [[nodiscard]] auto scroll_to_end(bool animated) const -> std::expected<void, rei::error> {
            return _send(rei_nsh_scroll_to_end, animated);
        }

        [[nodiscard]] auto scroll_to_index(std::size_t index, float view_position, float view_offset,
                                           bool animated) const -> std::expected<void, rei::error> {
            if (std::cmp_greater(index, std::numeric_limits<std::uint32_t>::max())) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  "a row index nsh takes fits in 32 bits"});
            }

            return _send(rei_nsh_scroll_to_index, static_cast<std::uint32_t>(index), view_position,
                         view_offset, animated);
        }

        [[nodiscard]] auto reveal(const nsh::reveal_options& options = {}) const
            -> std::expected<void, rei::error> {
            return _send(rei_nsh_reveal, options);
        }

        template <nsh::listener_of<std::optional<nsh::measurement>> Done>
        [[nodiscard]] auto measure(Done done) const -> std::expected<void, rei::error> {
            return _made().and_then([&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_measure, kept,
                                    detail::hearing<std::optional<nsh::measurement>>(std::move(done)));
            });
        }

        template <nsh::listener_of<std::optional<nsh::list_scroll_position>> Done>
        [[nodiscard]] auto measure_scroll_position(Done done) const -> std::expected<void, rei::error> {
            return _made().and_then([&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                return detail::call(
                    rei_nsh_measure_scroll_position, kept,
                    detail::hearing<std::optional<nsh::list_scroll_position>>(std::move(done)));
            });
        }

        [[nodiscard]] auto measure() const -> auto {
            return nsh::answer<std::optional<nsh::measurement>>(
                [kept = *this](nsh::answering<std::optional<nsh::measurement>> done)
                    -> std::expected<void, rei::error> { return kept.measure(std::move(done)); });
        }

        [[nodiscard]] auto measure_scroll_position() const -> auto {
            return nsh::answer<std::optional<nsh::list_scroll_position>>(
                [kept = *this](nsh::answering<std::optional<nsh::list_scroll_position>> done)
                    -> std::expected<void, rei::error> {
                    return kept.measure_scroll_position(std::move(done));
                });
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
                return detail::call(listen, into, detail::hearing<Event>(std::move(listener)));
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

    class virtual_list : public nsh::element {
      private:
      public:
        template <nsh::reactive<std::size_t> Count, detail::row_at Row>
        virtual_list(Count count, Row row)
            : nsh::element(detail::make<detail::element_box>(
                  rei_nsh_virtual_list, detail::prop<std::size_t>(std::move(count)),
                  detail::closure(
                      [row = std::move(row)](void* arg) mutable -> std::expected<void, rei::error> {
                          auto& given = *static_cast<rei_nsh_list_row*>(arg);
                          return detail::give(row(nsh::position{given.at}), given.out);
                      }))) {}

        template <typename Self, typename Kid> auto child(this Self&& self, Kid&& kid) -> Self = delete;

        template <typename Self, detail::key_list Keys> auto keys(this Self&& self, Keys keys) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                auto listed = detail::closure(
                    [keys = std::move(keys)](void* list) mutable -> std::expected<void, rei::error> {
                        return detail::attempt(keys).and_then(
                            [list](auto&& produced) -> std::expected<void, rei::error> {
                                for (auto&& key : produced) {
                                    auto pushed =
                                        detail::call(rei_nsh_virtual_list_key,
                                                     static_cast<rei_nsh_keys*>(list), detail::item_key(key));
                                    if (!pushed) {
                                        return pushed;
                                    }
                                }

                                return {};
                            });
                    });

                return detail::call(rei_nsh_virtual_list_keys, into, listed);
            });

            return std::forward<Self>(self);
        }

        template <typename Self> auto horizontal(this Self&& self) -> Self {
            self._apply([](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_scroll_horizontal, into);
            });

            return std::forward<Self>(self);
        }

        template <typename Self> auto alignment(this Self&& self, nsh::list_alignment alignment) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_virtual_list_alignment, into, alignment);
            });

            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<float> Threshold>
        auto follow_end(this Self&& self, Threshold threshold) -> Self {
            self.template _bind<float>(rei_nsh_virtual_list_follow_end, std::move(threshold));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<float> Size>
        auto estimated_item_size(this Self&& self, Size size) -> Self {
            self.template _bind<float>(rei_nsh_virtual_list_estimated_item_size, std::move(size));
            return std::forward<Self>(self);
        }

        template <typename Self> auto header(this Self&& self, nsh::element header) -> Self {
            self._adopt(rei_nsh_virtual_list_header, std::move(header));
            return std::forward<Self>(self);
        }

        template <typename Self> auto footer(this Self&& self, nsh::element footer) -> Self {
            self._adopt(rei_nsh_virtual_list_footer, std::move(footer));
            return std::forward<Self>(self);
        }

        template <typename Self> auto empty(this Self&& self, nsh::element empty) -> Self {
            self._adopt(rei_nsh_virtual_list_empty, std::move(empty));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_load_more(this Self&& self, Listener listener) -> Self {
            self.template _listen<void>(rei_nsh_virtual_list_on_load_more, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::viewable_items> Listener>
        auto on_viewable_items_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::viewable_items>(rei_nsh_virtual_list_on_viewable_items_change,
                                                       std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::scroll_event> Listener>
        auto on_scroll(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::scroll_event>(rei_nsh_scroll_on_scroll, std::move(listener));
            return std::forward<Self>(self);
        }
    };
} // namespace rei::nsh
