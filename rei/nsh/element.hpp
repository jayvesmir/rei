#pragma once

#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/core/url.hpp"
#include "rei/nsh/animated.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/pixels.hpp"
#include "rei/nsh/signal.hpp"
#include "rei/nsh/task.hpp"

namespace rei::nsh {
    class element;
    class region;

    using point = rei_nsh_point;
    using size = rei_nsh_size;
    using modifiers = rei_nsh_modifiers;
    using press_event = rei_nsh_press_event;
    using scroll_event = rei_nsh_scroll_event;
    using bounds = rei_nsh_bounds;
    using submit_behavior = rei_nsh_submit_behavior;
    using list_alignment = rei_nsh_list_alignment;
    using scroll_alignment = rei_nsh_scroll_alignment;
    using reveal_options = rei_nsh_reveal_options;
    using measurement = rei_nsh_measurement;
    using list_scroll_position = rei_nsh_list_scroll_position;
    using mouse_button = rei_nsh_mouse_button;
    using pointer_type = rei_nsh_pointer_type;
    using wheel_mode = rei_nsh_wheel_mode;
    using wheel_event = rei_nsh_wheel_event;
    using touch_phase = rei_nsh_touch_phase;
    using touch_point = rei_nsh_touch_point;
    using pan_event = rei_nsh_pan_event;
    using pan_gesture = rei_nsh_pan_gesture;
    using claim_phase = rei_nsh_claim_phase;
    using touch_claim = rei_nsh_touch_claim;
    using edge_insets = rei_nsh_edge_insets;
    using macos_material = rei_nsh_macos_material;
    using macos_blending = rei_nsh_macos_blending;
    using macos_backdrop_state = rei_nsh_macos_backdrop_state;
    using macos_backdrop = rei_nsh_macos_backdrop;
    using windows_material = rei_nsh_windows_material;
    using window_control = rei_nsh_window_control;
    using resize_edge = rei_nsh_resize_edge;
    using tristate = rei_nsh_tristate;
    using accessibility_current = rei_nsh_accessibility_current;
    using accessibility_role = rei_nsh_accessibility_role;

    struct accessibility_state {
        bool selected = false;
        std::optional<nsh::tristate> checked = std::nullopt;
        bool busy = false;
        std::optional<bool> expanded = std::nullopt;
        std::optional<nsh::tristate> pressed = std::nullopt;
        std::optional<nsh::accessibility_current> current = std::nullopt;
        bool has_popup = false;
        bool invalid = false;
    };

    struct accessibility_value {
        std::optional<float> min = std::nullopt;
        std::optional<float> max = std::nullopt;
        std::optional<float> now = std::nullopt;
        std::optional<std::string> text = std::nullopt;
    };

    struct key_event {
        std::string key;
        std::string code;
        nsh::modifiers modifiers;
        bool repeat;
    };

    struct mouse_event {
        nsh::point position;
        nsh::point page_position;
        nsh::modifiers modifiers;
        std::optional<nsh::mouse_button> pressed_button;
        std::optional<nsh::mouse_button> button;
        nsh::pointer_type pointer_type;
        float pressure;
        float tilt_x;
        float tilt_y;
    };

    struct context_menu_event {
        nsh::point position;
        nsh::point page_position;
        nsh::modifiers modifiers;
        std::optional<nsh::pointer_type> pointer_type;
    };

    struct file_drop_event {
        std::vector<std::string> uris;
        std::vector<std::string> mime_types;
        std::optional<nsh::point> page_position;
        std::vector<std::filesystem::path> paths = {};
    };

    struct touch_event {
        nsh::touch_phase phase;
        std::chrono::duration<double, std::milli> timestamp;
        std::span<const nsh::touch_point> points;
        nsh::modifiers modifiers;
    };

    struct responder_event {
        nsh::point location;
        nsh::point page;
        std::chrono::duration<double, std::milli> timestamp;
        nsh::pan_gesture gesture;
        nsh::modifiers modifiers;
    };

    struct selection {
        std::size_t start;
        std::size_t end;

        auto operator==(const selection& other) const -> bool = default;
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
        [[nodiscard]] inline auto hand_over(nsh::element made)
            -> std::expected<detail::element_box, rei::error>;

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

        template <std::ranges::input_range Keys>
        [[nodiscard]] auto put_keys(rei_nsh_keys* list, Keys& keys) -> std::expected<void, rei::error> {
            using key = std::ranges::range_value_t<Keys>;

            if constexpr (!std::integral<key> &&
                          !std::is_lvalue_reference_v<std::ranges::range_reference_t<Keys>>) {
                auto kept = std::ranges::to<std::vector<key>>(keys);
                return detail::put_keys(list, kept);
            } else {
                auto viewed = std::vector<rei_nsh_key>{};
                if constexpr (std::ranges::sized_range<Keys>) {
                    viewed.reserve(std::ranges::size(keys));
                }
                for (const auto& one : keys) {
                    viewed.push_back(detail::item_key(one));
                }

                return detail::call(rei_nsh_keys_put, list, viewed.data(), viewed.size());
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

        template <typename T> auto option_kind_of(const std::optional<T>& given) -> rei_nsh_option_kind {
            return given ? rei_nsh_option_kind::given : rei_nsh_option_kind::absent;
        }

        template <typename Produce> auto accessibility_value_read(Produce produce) -> rei_nsh_fn {
            return detail::closure(
                [produce = std::move(produce)](void* out) mutable -> std::expected<void, rei::error> {
                    return detail::attempt(produce).transform(
                        [out](const std::optional<nsh::accessibility_value>& current) -> void {
                            const auto given = current.value_or(nsh::accessibility_value{});
                            const auto text = given.text ? std::string_view{*given.text} : std::string_view{};
                            const auto crossed = rei_nsh_accessibility_value{
                                .kind = detail::option_kind_of(current),
                                .min_kind = detail::option_kind_of(given.min),
                                .min = given.min.value_or(0.0F),
                                .max_kind = detail::option_kind_of(given.max),
                                .max = given.max.value_or(0.0F),
                                .now_kind = detail::option_kind_of(given.now),
                                .now = given.now.value_or(0.0F),
                                .text_kind = detail::option_kind_of(given.text),
                                .text = rei_nsh_str{.data = text.data(), .size = text.size()},
                            };
                            rei_nsh_accessibility_value_put(out, &crossed);
                        });
                });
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

        inline auto button_of(const rei_nsh_button_option& given) -> std::optional<nsh::mouse_button> {
            if (given.kind == rei_nsh_option_kind::absent) {
                return std::nullopt;
            }

            return given.button;
        }

        template <> inline auto arrived<nsh::mouse_event>(void* event) -> nsh::mouse_event {
            const auto& given = *static_cast<rei_nsh_mouse_event*>(event);
            return nsh::mouse_event{
                .position = given.position,
                .page_position = given.page_position,
                .modifiers = given.modifiers,
                .pressed_button = detail::button_of(given.pressed_button),
                .button = detail::button_of(given.button),
                .pointer_type = given.pointer_type,
                .pressure = given.pressure,
                .tilt_x = given.tilt_x,
                .tilt_y = given.tilt_y,
            };
        }

        template <> inline auto arrived<nsh::context_menu_event>(void* event) -> nsh::context_menu_event {
            const auto& given = *static_cast<rei_nsh_context_menu_event*>(event);
            auto pointer = std::optional<nsh::pointer_type>{};
            if (given.pointer_kind == rei_nsh_option_kind::given) {
                pointer = given.pointer_type;
            }

            return nsh::context_menu_event{
                .position = given.position,
                .page_position = given.page_position,
                .modifiers = given.modifiers,
                .pointer_type = pointer,
            };
        }

        inline auto texts_of(const rei_nsh_str* texts, std::size_t count) -> std::vector<std::string> {
            auto made = std::vector<std::string>{};
            made.reserve(count);
            for (const auto& text : std::span{texts, count}) {
                made.emplace_back(text.data, text.size);
            }

            return made;
        }

        template <> inline auto arrived<nsh::file_drop_event>(void* event) -> nsh::file_drop_event {
            const auto& given = *static_cast<rei_nsh_file_drop_event*>(event);
            auto page = std::optional<nsh::point>{};
            if (given.page_kind == rei_nsh_option_kind::given) {
                page = given.page_position;
            }

            auto uris = detail::texts_of(given.uris, given.uri_count);
            auto paths = std::vector<std::filesystem::path>{};
            for (const auto& uri : uris) {
                if (auto path = core::url::make(uri).and_then(&core::url::to_path)) {
                    paths.push_back(std::move(*path));
                }
            }

            return nsh::file_drop_event{
                .uris = std::move(uris),
                .mime_types = detail::texts_of(given.mime_types, given.mime_type_count),
                .page_position = page,
                .paths = std::move(paths),
            };
        }

        template <> inline auto arrived<nsh::touch_event>(void* event) -> nsh::touch_event {
            const auto& given = *static_cast<rei_nsh_touch_event*>(event);
            return nsh::touch_event{
                .phase = given.phase,
                .timestamp = std::chrono::duration<double, std::milli>{given.timestamp},
                .points = std::span{given.points, given.count},
                .modifiers = given.modifiers,
            };
        }

        template <> inline auto arrived<nsh::responder_event>(void* event) -> nsh::responder_event {
            const auto& given = *static_cast<rei_nsh_responder_event*>(event);
            return nsh::responder_event{
                .location = given.location,
                .page = given.page,
                .timestamp = std::chrono::duration<double, std::milli>{given.timestamp},
                .gesture = given.gesture,
                .modifiers = given.modifiers,
            };
        }

        template <> inline auto arrived<nsh::selection>(void* event) -> nsh::selection {
            const auto& given = *static_cast<rei_nsh_text_range*>(event);
            return nsh::selection{.start = given.start, .end = given.end};
        }

        [[nodiscard]] inline auto text_range(const nsh::selection& range)
            -> std::expected<rei_nsh_text_range, rei::error> {
            constexpr auto widest = std::numeric_limits<std::uint32_t>::max();
            if (std::cmp_greater(range.start, widest) || std::cmp_greater(range.end, widest)) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  "a text position nsh takes fits in 32 bits"});
            }

            return rei_nsh_text_range{
                .start = static_cast<std::uint32_t>(range.start),
                .end = static_cast<std::uint32_t>(range.end),
            };
        }
    } // namespace detail

    class element_ref {
      private:
        detail::node m_node;

        friend class nsh::element;

        template <typename... Args>
        [[nodiscard]] auto _send(detail::operation<rei_nsh_node, Args...> command,
                                 std::type_identity_t<Args>... args) const
            -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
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
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                    return detail::call(rei_nsh_measure, kept,
                                        detail::hearing<std::optional<nsh::measurement>>(std::move(done)));
                });
        }

        template <nsh::listener_of<std::optional<nsh::list_scroll_position>> Done>
        [[nodiscard]] auto measure_scroll_position(Done done) const -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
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

    class element : public detail::animated_bindings {
      private:
        detail::element_box m_box;
        std::unique_ptr<rei::error> m_error;

        friend auto detail::hand_over(nsh::element made) -> std::expected<detail::element_box, rei::error>;
        friend class nsh::region;
        friend class detail::animated_bindings;
        friend class detail::typed_styles;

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

        template <typename T, typename Value, typename Cross>
        auto _bind_through(detail::operation<rei_nsh_element*, rei_nsh_prop> bind, Value value, Cross cross)
            -> void {
            using crossed = std::invoke_result_t<Cross&, const T&>;

            _apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                if constexpr (std::invocable<Value&>) {
                    return detail::call(
                        bind, into,
                        detail::prop<crossed>(
                            [value = std::move(value), cross] mutable -> std::expected<crossed, rei::error> {
                                return detail::attempt(value).transform(cross);
                            }));
                } else {
                    return detail::call(bind, into,
                                        detail::prop<crossed>(cross(static_cast<T>(std::move(value)))));
                }
            });
        }

        auto _adopt(detail::operation<rei_nsh_element*, rei_nsh_element*> adopt, nsh::element kid) -> void;

        template <typename Listener> auto _respond(rei_nsh_responder_phase phase, Listener listener) -> void {
            _apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_on_responder, into, phase,
                                    detail::hearing<nsh::responder_event>(std::move(listener)));
            });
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

        template <typename Self, nsh::listener_of<nsh::mouse_event> Listener>
        auto on_mouse_move(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::mouse_event>(rei_nsh_on_mouse_move, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::mouse_event> Listener>
        auto on_mouse_up(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::mouse_event>(rei_nsh_on_mouse_up, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::wheel_event> Listener>
        auto on_wheel(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::wheel_event>(rei_nsh_on_wheel, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::context_menu_event> Listener>
        auto on_context_menu(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::context_menu_event>(rei_nsh_on_context_menu, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::file_drop_event> Listener>
        auto on_file_drop(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::file_drop_event>(rei_nsh_on_file_drop, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::touch_event> Listener>
        auto on_touch(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::touch_event>(rei_nsh_on_touch, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::pan_event> Listener>
        auto on_pan_start(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::pan_event>(rei_nsh_on_pan_start, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::pan_event> Listener>
        auto on_pan_end(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::pan_event>(rei_nsh_on_pan_end, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_grant(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::grant, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_reject(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::reject, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_start(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::start, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_move(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::move, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_end(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::end, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_release(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::release, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::responder_event> Listener>
        auto on_responder_terminate(this Self&& self, Listener listener) -> Self {
            self._respond(rei_nsh_responder_phase::terminate, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self> auto claim_touches(this Self&& self, nsh::touch_claim claim) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_claim_touches, into, claim);
            });

            return std::forward<Self>(self);
        }

        template <typename Self> auto keep_touches(this Self&& self, bool keep) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_keep_touches, into, keep);
            });

            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::edge_insets> Insets>
        auto hit_slop(this Self&& self, Insets insets) -> Self {
            self.template _bind<nsh::edge_insets>(rei_nsh_hit_slop, std::move(insets));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::optional<nsh::macos_backdrop>> Backdrop>
        auto macos_backdrop(this Self&& self, Backdrop backdrop) -> Self {
            self.template _bind_through<std::optional<nsh::macos_backdrop>>(
                rei_nsh_backdrop_macos, std::move(backdrop),
                [](const std::optional<nsh::macos_backdrop>& given) -> rei_nsh_macos_backdrop_option {
                    return rei_nsh_macos_backdrop_option{
                        .kind = detail::option_kind_of(given),
                        .backdrop = given.value_or(nsh::macos_backdrop{}),
                    };
                });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::optional<nsh::windows_material>> Backdrop>
        auto windows_backdrop(this Self&& self, Backdrop backdrop) -> Self {
            self.template _bind_through<std::optional<nsh::windows_material>>(
                rei_nsh_backdrop_windows, std::move(backdrop),
                [](const std::optional<nsh::windows_material>& given) -> rei_nsh_windows_backdrop_option {
                    return rei_nsh_windows_backdrop_option{
                        .kind = detail::option_kind_of(given),
                        .backdrop = given.value_or(nsh::windows_material::blur),
                    };
                });
            return std::forward<Self>(self);
        }

        template <typename Self> auto test_id(this Self&& self, std::string_view name) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_test_id, into,
                                    rei_nsh_str{.data = name.data(), .size = name.size()});
            });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Disabled>
        auto disabled(this Self&& self, Disabled disabled) -> Self {
            self.template _bind<bool>(rei_nsh_disabled, std::move(disabled));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Focusable>
        auto focusable(this Self&& self, Focusable focusable) -> Self {
            self.template _bind<bool>(rei_nsh_focusable, std::move(focusable));
            return std::forward<Self>(self);
        }

        template <typename Self> auto tooltip(this Self&& self, nsh::element tip) -> Self {
            self._adopt(rei_nsh_tooltip, std::move(tip));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Label>
        auto accessibility_label(this Self&& self, Label label) -> Self {
            self.template _bind<std::string_view>(rei_nsh_accessibility_label, std::move(label));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Description>
        auto accessibility_description(this Self&& self, Description description) -> Self {
            self.template _bind<std::string_view>(rei_nsh_accessibility_description, std::move(description));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::optional<nsh::accessibility_value>> Value>
        auto accessibility_value(this Self&& self, Value value) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                if constexpr (std::invocable<Value&>) {
                    return detail::call(rei_nsh_accessibility_value_of, into,
                                        rei_nsh_prop{
                                            .kind = rei_nsh_prop_kind::bound,
                                            .read = detail::accessibility_value_read(std::move(value)),
                                        });
                } else {
                    return detail::call(
                        rei_nsh_accessibility_value_of, into,
                        rei_nsh_prop{
                            .kind = rei_nsh_prop_kind::fixed,
                            .read = detail::accessibility_value_read(
                                [fixed = std::optional<nsh::accessibility_value>{std::move(value)}]
                                -> const std::optional<nsh::accessibility_value>& { return fixed; }),
                        });
                }
            });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Accessible>
        auto accessible(this Self&& self, Accessible accessible) -> Self {
            self.template _bind<bool>(rei_nsh_accessible, std::move(accessible));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Hint>
        auto accessibility_hint(this Self&& self, Hint hint) -> Self {
            self.template _bind<std::string_view>(rei_nsh_accessibility_hint, std::move(hint));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::accessibility_role> Role>
        auto accessibility_role(this Self&& self, Role role) -> Self {
            self.template _bind<nsh::accessibility_role>(rei_nsh_accessibility_role_of, std::move(role));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::accessibility_state> State>
        auto accessibility_state(this Self&& self, State state) -> Self {
            self.template _bind_through<nsh::accessibility_state>(
                rei_nsh_accessibility_state_of, std::move(state),
                [](const nsh::accessibility_state& given) -> rei_nsh_accessibility_state {
                    return rei_nsh_accessibility_state{
                        .disabled = false,
                        .selected = given.selected,
                        .busy = given.busy,
                        .has_popup = given.has_popup,
                        .invalid = given.invalid,
                        .checked_kind = detail::option_kind_of(given.checked),
                        .checked = given.checked.value_or(nsh::tristate::off),
                        .expanded_kind = detail::option_kind_of(given.expanded),
                        .expanded = given.expanded.value_or(false),
                        .pressed_kind = detail::option_kind_of(given.pressed),
                        .pressed = given.pressed.value_or(nsh::tristate::off),
                        .current_kind = detail::option_kind_of(given.current),
                        .current = given.current.value_or(nsh::accessibility_current::item),
                    };
                });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Hidden>
        auto accessibility_hidden(this Self&& self, Hidden hidden) -> Self {
            self.template _bind<bool>(rei_nsh_accessibility_hidden, std::move(hidden));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Drags>
        auto window_drag(this Self&& self, Drags drags) -> Self {
            self.template _bind<bool>(rei_nsh_window_drag, std::move(drags));
            return std::forward<Self>(self);
        }

        template <typename Self> auto window_control(this Self&& self, nsh::window_control control) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_window_control_of, into, control);
            });
            return std::forward<Self>(self);
        }

        template <typename Self> auto window_resize(this Self&& self, nsh::resize_edge edge) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                return detail::call(rei_nsh_window_resize, into, edge);
            });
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
    };

    class styles;

    namespace detail {
        using style_box = std::unique_ptr<rei_nsh_styles, detail::deleter<rei_nsh_styles_free>>;

        [[nodiscard]] inline auto take_styles(nsh::styles given)
            -> std::expected<detail::style_box, rei::error>;
    } // namespace detail

    class styles : public detail::typed_styles {
      private:
        detail::style_box m_box;
        std::unique_ptr<rei::error> m_error;

        friend auto detail::take_styles(nsh::styles given) -> std::expected<detail::style_box, rei::error>;
        friend class detail::typed_styles;

        template <std::invocable<rei_nsh_styles*> Change> auto _apply(Change change) -> void {
            if (m_error) {
                return;
            }

            auto applied = change(m_box.get());
            if (!applied) {
                m_box.reset();
                m_error = std::make_unique<rei::error>(std::move(applied.error()));
            }
        }

      public:
        styles() {
            auto made = detail::make<detail::style_box>(rei_nsh_styles_new);
            if (made) {
                m_box = std::move(*made);
            } else {
                m_error = std::make_unique<rei::error>(std::move(made.error()));
            }
        }

        [[nodiscard]] auto error() const -> std::optional<rei::error> {
            if (m_error) {
                return *m_error;
            }

            return std::nullopt;
        }
    };

    inline auto detail::take_styles(nsh::styles given) -> std::expected<detail::style_box, rei::error> {
        if (given.m_error) {
            return std::unexpected(std::move(*given.m_error));
        }

        return std::move(given.m_box);
    }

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

        template <nsh::reactive<nsh::pixels> Source>
        explicit image(Source source)
            : nsh::element(detail::make<detail::element_box>(rei_nsh_image_pixels,
                                                             detail::prop<nsh::pixels>(std::move(source)))) {}

        template <typename Self, typename Kid> auto child(this Self&& self, Kid&& kid) -> Self = delete;

        template <typename Self, nsh::listener_of<std::string_view> Listener>
        auto on_error(this Self&& self, Listener listener) -> Self {
            self.template _listen<std::string_view>(rei_nsh_image_on_error, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::pixel_size> Listener>
        auto on_load(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::pixel_size>(rei_nsh_image_on_load, std::move(listener));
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

        template <typename Self, nsh::reactive<std::string_view> Text>
        auto default_value(this Self&& self, Text text) -> Self {
            self.template _bind<std::string_view>(rei_nsh_input_default_value, std::move(text));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Masked>
        auto masked(this Self&& self, Masked masked) -> Self {
            self.template _bind<bool>(rei_nsh_input_masked, std::move(masked));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Multiline>
        auto multiline(this Self&& self, Multiline multiline) -> Self {
            self.template _bind<bool>(rei_nsh_input_multiline, std::move(multiline));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Readonly>
        auto readonly(this Self&& self, Readonly readonly) -> Self {
            self.template _bind<bool>(rei_nsh_input_readonly, std::move(readonly));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Focus>
        auto auto_focus(this Self&& self, Focus focus) -> Self {
            self.template _bind<bool>(rei_nsh_input_auto_focus, std::move(focus));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Select>
        auto select_text_on_focus(this Self&& self, Select select) -> Self {
            self.template _bind<bool>(rei_nsh_input_select_text_on_focus, std::move(select));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<nsh::selection> Range>
        auto selected_range(this Self&& self, Range range) -> Self {
            self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                if constexpr (std::invocable<Range&>) {
                    auto bound = detail::closure(
                        [range = std::move(range)](void* out) mutable -> std::expected<void, rei::error> {
                            return detail::attempt(range)
                                .and_then([](const nsh::selection& now)
                                              -> std::expected<rei_nsh_text_range, rei::error> {
                                    return detail::text_range(now);
                                })
                                .transform([out](rei_nsh_text_range narrowed) -> void {
                                    detail::put(out, narrowed);
                                });
                        });

                    return detail::call(rei_nsh_input_selected_range, into,
                                        rei_nsh_prop{.kind = rei_nsh_prop_kind::bound, .read = bound});
                } else {
                    return detail::text_range(range).and_then(
                        [into](rei_nsh_text_range narrowed) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_input_selected_range, into,
                                                detail::prop<rei_nsh_text_range>(narrowed));
                        });
                }
            });

            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::selection> Listener>
        auto on_selection_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::selection>(rei_nsh_input_on_selection_change, std::move(listener));
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::size> Listener>
        auto on_content_size_change(this Self&& self, Listener listener) -> Self {
            self.template _listen<nsh::size>(rei_nsh_input_on_content_size_change, std::move(listener));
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
        [[nodiscard]] auto give(Built&& built, rei_nsh_element** out) -> std::expected<void, rei::error> {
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
                                return detail::put_keys(static_cast<rei_nsh_keys*>(list), produced);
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
