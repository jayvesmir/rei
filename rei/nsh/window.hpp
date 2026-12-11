#pragma once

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

        template <typename... Args>
        auto _set(detail::operation<rei_nsh_window*, Args...> set, std::type_identity_t<Args>... args)
            -> void {
            m_window.apply([&](rei_nsh_window* made) -> std::expected<void, rei::error> {
                return detail::call(set, made, args...);
            });
        }

        template <typename Crossing, typename Make>
        auto _make(detail::operation<rei_nsh_window*, Crossing> set, Make make) -> void {
            m_window.apply([&](rei_nsh_window* made) -> std::expected<void, rei::error> {
                return detail::call(set, made, make());
            });
        }

      public:
        window() : m_window(detail::make<detail::window_box>(rei_nsh_window_new)) {}

        template <typename Self> auto id(this Self&& self, std::string_view name) -> Self {
            self._set(rei_nsh_window_id, rei_nsh_str{.data = name.data(), .size = name.size()});
            return std::forward<Self>(self);
        }

        template <typename Self> auto kind(this Self&& self, nsh::window_kind kind) -> Self {
            self._set(rei_nsh_window_set_kind, kind);
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<std::string_view> Title>
        auto title(this Self&& self, Title title) -> Self {
            self._make(rei_nsh_window_title,
                       [&] -> rei_nsh_prop { return detail::prop<std::string_view>(std::move(title)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Open> auto open(this Self&& self, Open open) -> Self {
            self._make(rei_nsh_window_open,
                       [&] -> rei_nsh_prop { return detail::prop<bool>(std::move(open)); });
            return std::forward<Self>(self);
        }

        template <typename Self> auto parent(this Self&& self, std::string_view name) -> Self {
            self._set(rei_nsh_window_parent, rei_nsh_str{.data = name.data(), .size = name.size()});
            return std::forward<Self>(self);
        }

        template <typename Self> auto modal(this Self&& self, bool modal) -> Self {
            self._set(rei_nsh_window_modal, modal);
            return std::forward<Self>(self);
        }

        template <typename Self> auto default_size(this Self&& self, nsh::size size) -> Self {
            self._set(rei_nsh_window_default_size, size);
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::listener_of<nsh::open_change> Listener>
        auto on_open_change(this Self&& self, Listener listener) -> Self {
            self._make(rei_nsh_window_on_open_change,
                       [&] -> rei_nsh_fn { return detail::hearing<nsh::open_change>(std::move(listener)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_close_press(this Self&& self, Listener listener) -> Self {
            self._make(rei_nsh_window_on_close_press,
                       [&] -> rei_nsh_fn { return detail::hearing<void>(std::move(listener)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<nsh::element> Content>
        auto content(this Self&& self, Content content) -> Self {
            self._make(rei_nsh_window_content,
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
    } // namespace detail
} // namespace rei::nsh
