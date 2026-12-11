#pragma once

#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/detail/built.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/flow.hpp"
#include "rei/nsh/window.hpp"

namespace rei::nsh {
    namespace detail {
        using navigation_box = std::unique_ptr<rei_nsh_navigation, detail::deleter<rei_nsh_navigation_free>>;

        class navigation {
          private:
            detail::built<detail::navigation_box> m_made;

          protected:
            explicit navigation(bool page)
                : m_made(detail::make<detail::navigation_box>(rei_nsh_navigation_new, page)) {}

            template <typename... Args>
            auto _set(detail::operation<rei_nsh_navigation*, Args...> set, std::type_identity_t<Args>... args)
                -> void {
                m_made.apply([&](rei_nsh_navigation* made) -> std::expected<void, rei::error> {
                    return detail::call(set, made, args...);
                });
            }

            template <typename Crossing, typename Make>
            auto _make(detail::operation<rei_nsh_navigation*, Crossing> set, Make make) -> void {
                m_made.apply([&](rei_nsh_navigation* made) -> std::expected<void, rei::error> {
                    return detail::call(set, made, make());
                });
            }

            auto _child(nsh::element kid) -> void {
                m_made.apply([&](rei_nsh_navigation* made) -> std::expected<void, rei::error> {
                    return detail::hand_over(std::move(kid))
                        .and_then([&](detail::element_box handed) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_navigation_child, made, handed.release());
                        });
                });
            }

          public:
            [[nodiscard]] auto error() const -> std::optional<rei::error> { return m_made.error(); }

            operator nsh::element() && {
                return nsh::region{m_made.take().and_then(
                    [](detail::navigation_box made) -> std::expected<detail::element_box, rei::error> {
                        return detail::make<detail::element_box>(rei_nsh_navigation_element, made.release());
                    })};
            }
        };
    } // namespace detail

    class nav_page : public detail::navigation {
      private:
      public:
        nav_page() : detail::navigation(true) {}

        template <typename Self, nsh::reactive<std::string_view> Title>
        auto title(this Self&& self, Title title) -> Self {
            self._make(rei_nsh_nav_page_title,
                       [&] -> rei_nsh_prop { return detail::prop<std::string_view>(std::move(title)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Visible>
        auto header_back_visible(this Self&& self, Visible visible) -> Self {
            self._make(rei_nsh_nav_page_header_back_visible,
                       [&] -> rei_nsh_prop { return detail::prop<bool>(std::move(visible)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::reactive<bool> Pops>
        auto pop_on_back(this Self&& self, Pops pops) -> Self {
            self._make(rei_nsh_nav_page_pop_on_back,
                       [&] -> rei_nsh_prop { return detail::prop<bool>(std::move(pops)); });
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_dismiss(this Self&& self, Listener listener) -> Self {
            self._make(rei_nsh_nav_page_on_dismiss,
                       [&] -> rei_nsh_fn { return detail::hearing<void>(std::move(listener)); });
            return std::forward<Self>(self);
        }

        template <typename Self> auto child(this Self&& self, nsh::element kid) -> Self {
            self._child(std::move(kid));
            return std::forward<Self>(self);
        }
    };

    class nav_stack : public detail::navigation {
      private:
      public:
        nav_stack() : detail::navigation(false) {}

        template <typename Self> auto child(this Self&& self, nsh::element page) -> Self {
            self._child(std::move(page));
            return std::forward<Self>(self);
        }
    };
} // namespace rei::nsh
