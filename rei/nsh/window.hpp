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

    namespace detail {
        using window_box = std::unique_ptr<rei_nsh_window, detail::deleter<rei_nsh_window_free>>;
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

        template <typename Self> auto close_on_press(this Self&& self, bool close) -> Self {
            self.m_window.set(rei_nsh_window_close_on_press, close);
            return std::forward<Self>(self);
        }

        template <typename Self> auto transparent(this Self&& self, bool transparent) -> Self {
            self.m_window.set(rei_nsh_window_transparent, transparent);
            return std::forward<Self>(self);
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

        inline auto window_size(nsh::size given) -> std::expected<nsh::size, rei::error> {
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
