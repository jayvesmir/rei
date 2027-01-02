#pragma once

#include <cmath>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/detail/built.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/flow.hpp"

namespace rei::nsh {
    using window_kind = rei_nsh_window_kind;
    using close_cause = rei_nsh_close_cause;
    using open_change = rei_nsh_open_change;
    using title_bar_style = rei_nsh_title_bar_style;
    using window_frame = rei_nsh_window_frame;
    using size_to_content = rei_nsh_size_to_content;
    using window_level = rei_nsh_window_level;
    using workspaces = rei_nsh_workspaces;
    using window_backdrop = rei_nsh_window_backdrop;
    using progress_state = rei_nsh_progress_state;

    struct title_bar {
        nsh::title_bar_style style = nsh::title_bar_style::system;
        std::optional<float> height = std::nullopt;
        std::optional<nsh::point> controls_offset = std::nullopt;
    };

    struct window_progress {
        std::optional<float> value = std::nullopt;
        nsh::progress_state state = nsh::progress_state::normal;
    };

    struct window_attributes {
        std::optional<std::string> title = std::nullopt;
        std::optional<nsh::title_bar> title_bar = std::nullopt;
        std::optional<nsh::window_frame> frame = std::nullopt;
        std::optional<std::optional<nsh::size>> min_size = std::nullopt;
        std::optional<std::optional<nsh::size>> max_size = std::nullopt;
        std::optional<std::optional<float>> aspect_ratio = std::nullopt;
        std::optional<nsh::size_to_content> size_to_content = std::nullopt;
        std::optional<bool> resizable = std::nullopt;
        std::optional<bool> movable = std::nullopt;
        std::optional<bool> minimizable = std::nullopt;
        std::optional<bool> maximizable = std::nullopt;
        std::optional<bool> closable = std::nullopt;
        std::optional<bool> focusable = std::nullopt;
        std::optional<bool> activate = std::nullopt;
        std::optional<bool> close_on_press = std::nullopt;
        std::optional<bool> close_on_escape = std::nullopt;
        std::optional<bool> close_on_blur = std::nullopt;
        std::optional<nsh::window_level> level = std::nullopt;
        std::optional<bool> taskbar = std::nullopt;
        std::optional<nsh::workspaces> workspaces = std::nullopt;
        std::optional<bool> transparent = std::nullopt;
        std::optional<nsh::window_backdrop> backdrop = std::nullopt;
        std::optional<bool> shadow = std::nullopt;
        std::optional<std::optional<nsh::window_progress>> progress = std::nullopt;
    };

    namespace detail {
        using window_box = std::unique_ptr<rei_nsh_window, detail::deleter<rei_nsh_window_free>>;

        template <typename T>
        auto attribute_kind_of(const std::optional<std::optional<T>>& given) -> rei_nsh_attribute_kind {
            if (!given) {
                return rei_nsh_attribute_kind::unset;
            }

            return *given ? rei_nsh_attribute_kind::given : rei_nsh_attribute_kind::cleared;
        }

        inline auto toggle_of(std::optional<bool> given) -> rei_nsh_toggle {
            if (!given) {
                return rei_nsh_toggle::unset;
            }

            return *given ? rei_nsh_toggle::on : rei_nsh_toggle::off;
        }

        inline auto crossing(const nsh::window_attributes& given) -> rei_nsh_window_attributes {
            const auto title_bar = given.title_bar.value_or(nsh::title_bar{});
            const auto progress = given.progress.value_or(std::nullopt).value_or(nsh::window_progress{});

            return rei_nsh_window_attributes{
                .title_kind = detail::option_kind_of(given.title),
                .title = given.title ? rei_nsh_str{.data = given.title->data(), .size = given.title->size()}
                                     : rei_nsh_str{.data = nullptr, .size = 0},
                .title_bar_kind = detail::option_kind_of(given.title_bar),
                .title_bar_style = title_bar.style,
                .title_bar_height_kind = detail::option_kind_of(title_bar.height),
                .title_bar_height = title_bar.height.value_or(0.0F),
                .controls_offset_kind = detail::option_kind_of(title_bar.controls_offset),
                .controls_offset = title_bar.controls_offset.value_or(nsh::point{}),
                .frame_kind = detail::option_kind_of(given.frame),
                .frame = given.frame.value_or(nsh::window_frame::system),
                .min_size_kind = detail::attribute_kind_of(given.min_size),
                .min_size = given.min_size.value_or(std::nullopt).value_or(nsh::size{}),
                .max_size_kind = detail::attribute_kind_of(given.max_size),
                .max_size = given.max_size.value_or(std::nullopt).value_or(nsh::size{}),
                .aspect_ratio_kind = detail::attribute_kind_of(given.aspect_ratio),
                .aspect_ratio = given.aspect_ratio.value_or(std::nullopt).value_or(0.0F),
                .size_to_content_kind = detail::option_kind_of(given.size_to_content),
                .size_to_content = given.size_to_content.value_or(nsh::size_to_content::off),
                .resizable = detail::toggle_of(given.resizable),
                .movable = detail::toggle_of(given.movable),
                .minimizable = detail::toggle_of(given.minimizable),
                .maximizable = detail::toggle_of(given.maximizable),
                .closable = detail::toggle_of(given.closable),
                .focusable = detail::toggle_of(given.focusable),
                .activate = detail::toggle_of(given.activate),
                .close_on_press = detail::toggle_of(given.close_on_press),
                .close_on_escape = detail::toggle_of(given.close_on_escape),
                .close_on_blur = detail::toggle_of(given.close_on_blur),
                .level_kind = detail::option_kind_of(given.level),
                .level = given.level.value_or(nsh::window_level::normal),
                .taskbar = detail::toggle_of(given.taskbar),
                .workspaces_kind = detail::option_kind_of(given.workspaces),
                .workspaces = given.workspaces.value_or(nsh::workspaces::current),
                .transparent = detail::toggle_of(given.transparent),
                .backdrop_kind = detail::option_kind_of(given.backdrop),
                .backdrop = given.backdrop.value_or(nsh::window_backdrop::none),
                .shadow = detail::toggle_of(given.shadow),
                .progress_kind = detail::attribute_kind_of(given.progress),
                .progress_value_kind = detail::option_kind_of(progress.value),
                .progress_value = progress.value.value_or(0.0F),
                .progress_state = progress.state,
            };
        }

        template <typename Produce> auto attributes_read(Produce produce) -> rei_nsh_fn {
            return detail::closure(
                [produce = std::move(produce)](void* out) mutable -> std::expected<void, rei::error> {
                    return detail::attempt(produce).transform(
                        [out](const nsh::window_attributes& current) -> void {
                            const auto crossed = detail::crossing(current);
                            rei_nsh_window_attributes_put(out, &crossed);
                        });
                });
        }
    } // namespace detail

    class window {
      private:
        detail::built<detail::window_box> m_window;

      public:
        window() : m_window(detail::make<detail::window_box>(rei_nsh_window_new)) {}

        template <typename Self> auto id(this Self&& self, std::string_view name) -> Self {
            self.m_window.set(rei_nsh_window_id, rei_nsh_str{.data = name.data(), .size = name.size()});
            return std::forward<Self>(self);
        }

        template <typename Self> auto kind(this Self&& self, nsh::window_kind kind) -> Self {
            self.m_window.set(rei_nsh_window_set_kind, kind);
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Title>
        auto title(this Self&& self, Title title) -> Self {
            self.m_window.make(rei_nsh_window_title, [&] -> rei_nsh_prop {
                return detail::prop<std::string_view>(std::move(title));
            });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Open> auto open(this Self&& self, Open open) -> Self {
            self.m_window.make(rei_nsh_window_open,
                               [&] -> rei_nsh_prop { return detail::prop<bool>(std::move(open)); });
            return std::forward<Self>(self);
        }

        template <typename Self> auto parent(this Self&& self, std::string_view name) -> Self {
            self.m_window.set(rei_nsh_window_parent, rei_nsh_str{.data = name.data(), .size = name.size()});
            return std::forward<Self>(self);
        }

        template <typename Self> auto modal(this Self&& self, bool modal) -> Self {
            self.m_window.set(rei_nsh_window_modal, modal);
            return std::forward<Self>(self);
        }

        template <typename Self>
        auto attributes(this Self&& self, nsh::window_attributes attributes) -> Self {
            self.m_window.make(rei_nsh_window_set_attributes, [&] -> rei_nsh_prop {
                return rei_nsh_prop{
                    .kind = rei_nsh_prop_kind::fixed,
                    .read = detail::attributes_read(
                        [fixed = std::move(attributes)] -> const nsh::window_attributes& { return fixed; }),
                };
            });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<nsh::window_attributes> Attributes>
        auto attributes(this Self&& self, Attributes attributes) -> Self {
            self.m_window.make(rei_nsh_window_set_attributes, [&] -> rei_nsh_prop {
                return rei_nsh_prop{
                    .kind = rei_nsh_prop_kind::bound,
                    .read = detail::attributes_read(std::move(attributes)),
                };
            });
            return std::forward<Self>(self);
        }

        template <typename Self> auto close_on_press(this Self&& self, bool close) -> Self {
            return std::forward<Self>(self).attributes(nsh::window_attributes{.close_on_press = close});
        }

        template <typename Self> auto transparent(this Self&& self, bool transparent) -> Self {
            return std::forward<Self>(self).attributes(nsh::window_attributes{.transparent = transparent});
        }

        template <typename Self> auto backdrop(this Self&& self, nsh::window_backdrop backdrop) -> Self {
            return std::forward<Self>(self).attributes(nsh::window_attributes{.backdrop = backdrop});
        }

        template <typename Self> auto default_size(this Self&& self, nsh::size size) -> Self {
            self.m_window.set(rei_nsh_window_default_size, size);
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::open_change> Listener>
        auto on_open_change(this Self&& self, Listener listener) -> Self {
            self.m_window.make(rei_nsh_window_on_open_change, [&] -> rei_nsh_fn {
                return detail::hearing<nsh::open_change>(std::move(listener));
            });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_close_press(this Self&& self, Listener listener) -> Self {
            self.m_window.make(rei_nsh_window_on_close_press,
                               [&] -> rei_nsh_fn { return detail::hearing<void>(std::move(listener)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<nsh::element> Content>
        auto content(this Self&& self, Content content) -> Self {
            self.m_window.make(rei_nsh_window_content,
                               [&] -> rei_nsh_fn { return detail::builder(std::move(content)); });
            return std::forward<Self>(self);
        }

        [[nodiscard]] auto error() const -> std::optional<rei::error> { return m_window.error(); }

        operator nsh::element() && {
            return nsh::region{m_window.take().and_then(
                [](detail::window_box made) -> std::expected<detail::element_box, rei::error> {
                    return detail::make<detail::element_box>(rei_nsh_window_element, made.release());
                })};
        }
    };

    class windows {
      private:
        std::vector<nsh::window> m_windows;

      public:
        template <typename Self> auto window(this Self&& self, nsh::window made) -> Self {
            self.m_windows.push_back(std::move(made));
            return std::forward<Self>(self);
        }

        operator nsh::element() && {
            auto boxes = std::vector<detail::element_box>{};
            for (auto& made : m_windows) {
                auto handed = detail::hand_over(std::move(made));
                if (!handed) {
                    return nsh::region{std::unexpected(std::move(handed.error()))};
                }

                boxes.push_back(std::move(*handed));
            }

            auto pointers = std::vector<rei_nsh_element*>{};
            for (auto& made : boxes) {
                pointers.push_back(made.release());
            }

            return nsh::region{
                detail::make<detail::element_box>(rei_nsh_windows, pointers.data(), pointers.size())};
        }
    };

    namespace detail {
        template <typename Result> struct result_value {
            using type = Result;
        };

        template <typename Value> struct result_value<std::expected<Value, rei::error>> {
            using type = Value;
        };

        template <typename Make>
        concept declares_windows =
            std::same_as<typename detail::result_value<std::invoke_result_t<Make&>>::type, nsh::window> ||
            std::same_as<typename detail::result_value<std::invoke_result_t<Make&>>::type, nsh::windows>;

        [[nodiscard]] inline auto window_size(nsh::size given) -> std::expected<nsh::size, rei::error> {
            if (!std::isfinite(given.width) || !std::isfinite(given.height) || given.width < 1.0F ||
                given.height < 1.0F) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  "a window size is finite and at least 1 by 1 point"});
            }

            return given;
        }
    } // namespace detail

    using window_mode = rei_nsh_window_mode;
    using window_state = rei_nsh_window_state;

    class window_ref {
      private:
        rei_nsh_node m_node;

        template <typename... Args>
        [[nodiscard]] auto _send(detail::operation<rei_nsh_node, Args...> request,
                                 std::type_identity_t<Args>... args) const
            -> std::expected<void, rei::error> {
            return detail::call(request, m_node, args...);
        }

      public:
        window_ref([[maybe_unused]] detail::from_handle tag, rei_nsh_node node) : m_node(node) {}

        [[nodiscard]] auto state() const -> std::expected<std::optional<nsh::window_state>, rei::error> {
            auto seen = rei_nsh_window_state_option{};
            return _send(rei_nsh_window_ref_state, &seen).transform([&] -> std::optional<nsh::window_state> {
                if (seen.kind == rei_nsh_option_kind::absent) {
                    return std::nullopt;
                }

                return seen.state;
            });
        }

        [[nodiscard]] auto resize(nsh::size size) const -> std::expected<void, rei::error> {
            return detail::window_size(size).and_then(
                [&](nsh::size checked) -> std::expected<void, rei::error> {
                    return _send(rei_nsh_window_ref_resize, checked);
                });
        }

        [[nodiscard]] auto minimize() const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_minimize);
        }

        [[nodiscard]] auto restore() const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_restore);
        }

        [[nodiscard]] auto set_mode(nsh::window_mode mode) const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_set_mode, mode);
        }

        [[nodiscard]] auto show() const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_show);
        }

        [[nodiscard]] auto hide() const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_hide);
        }

        [[nodiscard]] auto focus() const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_focus);
        }

        [[nodiscard]] auto close() const -> std::expected<void, rei::error> {
            return _send(rei_nsh_window_ref_close);
        }

        [[nodiscard]] auto set(const nsh::window_attributes& attributes) const
            -> std::expected<void, rei::error> {
            const auto crossed = detail::crossing(attributes);
            return _send(rei_nsh_window_ref_set, &crossed);
        }

        [[nodiscard]] auto title_bar() const -> std::expected<nsh::edge_insets, rei::error> {
            auto area = nsh::edge_insets{};
            return _send(rei_nsh_window_ref_title_bar, &area).transform([&] -> nsh::edge_insets {
                return area;
            });
        }
    };

    [[nodiscard]] inline auto current_window() -> std::expected<nsh::window_ref, rei::error> {
        auto made = rei_nsh_node{};
        return detail::call(rei_nsh_current_window, &made).transform([&] -> nsh::window_ref {
            return nsh::window_ref{detail::from_handle{}, made};
        });
    }

    [[nodiscard]] inline auto pixel_ratio() -> std::expected<float, rei::error> {
        auto ratio = 0.0F;
        return detail::call(rei_nsh_pixel_ratio, &ratio).transform([&] -> float { return ratio; });
    }
} // namespace rei::nsh
