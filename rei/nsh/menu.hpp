#pragma once

#include <concepts>
#include <expected>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/detail/built.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/window.hpp"

namespace rei::nsh {
    using menu_role = rei_nsh_menu_role;

    class menu_item;

    namespace detail {
        using menu_box = std::unique_ptr<rei_nsh_menu_item, detail::deleter<rei_nsh_menu_item_free>>;

        [[nodiscard]] inline auto taken_items(std::vector<nsh::menu_item>& items)
            -> std::expected<std::vector<detail::menu_box>, rei::error>;
    } // namespace detail

    class menu_item {
      private:
        detail::built<detail::menu_box> m_item;

        explicit menu_item(std::expected<detail::menu_box, rei::error> made) : m_item(std::move(made)) {}

        friend auto detail::taken_items(std::vector<nsh::menu_item>& items)
            -> std::expected<std::vector<detail::menu_box>, rei::error>;

      public:
        explicit menu_item(std::string_view label)
            : m_item(detail::make<detail::menu_box>(
                  rei_nsh_menu_item_new, rei_nsh_str{.data = label.data(), .size = label.size()})) {}

        [[nodiscard]] static auto separator() -> menu_item {
            return menu_item{detail::make<detail::menu_box>(rei_nsh_menu_separator)};
        }

        [[nodiscard]] static auto role(nsh::menu_role role) -> menu_item {
            return menu_item{detail::make<detail::menu_box>(rei_nsh_menu_role_item, role)};
        }

        [[nodiscard]] static auto submenu(std::string_view label, std::vector<menu_item> items) -> menu_item;

        template <std::same_as<menu_item>... Items>
        [[nodiscard]] static auto submenu(std::string_view label, menu_item first, Items... rest)
            -> menu_item {
            auto items = std::vector<menu_item>{};
            items.push_back(std::move(first));
            (items.push_back(std::move(rest)), ...);
            return menu_item::submenu(label, std::move(items));
        }

        template <typename Self> auto shortcut(this Self&& self, std::string_view keystroke) -> Self {
            self.m_item.set(rei_nsh_menu_item_shortcut,
                            rei_nsh_str{.data = keystroke.data(), .size = keystroke.size()});
            return std::forward<Self>(self);
        }

        template <typename Self> auto disabled(this Self&& self, bool disabled) -> Self {
            self.m_item.set(rei_nsh_menu_item_disabled, disabled);
            return std::forward<Self>(self);
        }

        template <typename Self> auto checked(this Self&& self, bool checked) -> Self {
            self.m_item.set(rei_nsh_menu_item_checked, checked);
            return std::forward<Self>(self);
        }

        template <typename Self, nsh::yields<void> Listener>
        auto on_select(this Self&& self, Listener listener) -> Self {
            self.m_item.make(rei_nsh_menu_item_on_select,
                             [&] -> rei_nsh_fn { return detail::hearing<void>(std::move(listener)); });
            return std::forward<Self>(self);
        }

        [[nodiscard]] auto error() const -> std::optional<rei::error> { return m_item.error(); }
    };

    inline auto detail::taken_items(std::vector<nsh::menu_item>& items)
        -> std::expected<std::vector<detail::menu_box>, rei::error> {
        auto taken = std::vector<detail::menu_box>{};
        for (auto& item : items) {
            auto made = item.m_item.take();
            if (!made) {
                return std::unexpected(std::move(made.error()));
            }

            taken.push_back(std::move(*made));
        }

        return taken;
    }

    namespace detail {
        inline auto released(std::vector<detail::menu_box>& boxes) -> std::vector<rei_nsh_menu_item*> {
            auto pointers = std::vector<rei_nsh_menu_item*>{};
            for (auto& made : boxes) {
                pointers.push_back(made.release());
            }

            return pointers;
        }
    } // namespace detail

    inline auto menu_item::submenu(std::string_view label, std::vector<menu_item> items) -> menu_item {
        return menu_item{detail::taken_items(items).and_then(
            [&](std::vector<detail::menu_box> boxes) -> std::expected<detail::menu_box, rei::error> {
                auto pointers = detail::released(boxes);
                return detail::make<detail::menu_box>(rei_nsh_menu_submenu,
                                                      rei_nsh_str{.data = label.data(), .size = label.size()},
                                                      pointers.data(), pointers.size());
            })};
    }

    [[nodiscard]] inline auto set_application_menu(std::vector<nsh::menu_item> items)
        -> std::expected<void, rei::error> {
        return detail::taken_items(items).and_then(
            [](std::vector<detail::menu_box> boxes) -> std::expected<void, rei::error> {
                auto pointers = detail::released(boxes);
                return detail::call(rei_nsh_set_application_menu, pointers.data(), pointers.size());
            });
    }

    template <std::same_as<nsh::menu_item>... Items>
    [[nodiscard]] auto set_application_menu(nsh::menu_item first, Items... rest)
        -> std::expected<void, rei::error> {
        auto items = std::vector<nsh::menu_item>{};
        items.push_back(std::move(first));
        (items.push_back(std::move(rest)), ...);
        return nsh::set_application_menu(std::move(items));
    }
} // namespace rei::nsh
