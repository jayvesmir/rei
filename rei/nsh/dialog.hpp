#pragma once

#include <coroutine>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/app.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/task.hpp"
#include "rei/nsh/window.hpp"

namespace rei::nsh {
    using alert_role = rei_nsh_alert_role;

    struct alert_input {
        std::string default_value;
        std::optional<std::string> placeholder = std::nullopt;
        bool select_text_on_focus = false;
        bool required = false;
    };

    struct alert_result {
        std::optional<std::string> action;
        std::optional<std::string> value;
    };

    namespace detail {
        class shown_alert;
    } // namespace detail

    class alert_dialog {
      private:
        struct action_of {
            std::string id;
            std::string label;
            nsh::alert_role role;
        };

        std::optional<std::string> m_title;
        std::optional<std::string> m_description;
        std::vector<action_of> m_actions;
        std::optional<nsh::alert_input> m_input;
        bool m_sheet = false;

        template <typename Self>
        auto _add(this Self&& self, std::string_view name, std::string_view label, nsh::alert_role role)
            -> Self {
            self.m_actions.push_back(
                action_of{.id = std::string{name}, .label = std::string{label}, .role = role});
            return std::forward<Self>(self);
        }

        friend class detail::shown_alert;

      public:
        template <typename Self> auto title(this Self&& self, std::string_view title) -> Self {
            self.m_title = std::string{title};
            return std::forward<Self>(self);
        }

        template <typename Self> auto description(this Self&& self, std::string_view description) -> Self {
            self.m_description = std::string{description};
            return std::forward<Self>(self);
        }

        template <typename Self>
        auto action(this Self&& self, std::string_view name, std::string_view label) -> Self {
            return std::forward<Self>(self)._add(name, label, nsh::alert_role::regular);
        }

        template <typename Self>
        auto cancel(this Self&& self, std::string_view name, std::string_view label) -> Self {
            return std::forward<Self>(self)._add(name, label, nsh::alert_role::cancel);
        }

        template <typename Self>
        auto destructive(this Self&& self, std::string_view name, std::string_view label) -> Self {
            return std::forward<Self>(self)._add(name, label, nsh::alert_role::destructive);
        }

        template <typename Self> auto input(this Self&& self, nsh::alert_input input) -> Self {
            self.m_input = std::move(input);
            return std::forward<Self>(self);
        }

        template <typename Self> auto action_sheet(this Self&& self) -> Self {
            self.m_sheet = true;
            return std::forward<Self>(self);
        }

        [[nodiscard]] auto show() && -> detail::shown_alert;
    };

    namespace detail {
        class shown_alert {
          private:
            nsh::alert_dialog m_dialog;
            nsh::alert_result m_result;

          public:
            using awaited_in_a_task = void;

            explicit shown_alert(nsh::alert_dialog dialog) : m_dialog(std::move(dialog)) {}

            [[nodiscard]] static auto await_ready() noexcept -> bool { return false; }

            auto await_suspend(std::coroutine_handle<nsh::task::promise_type> handle) -> void {
                auto actions = std::vector<rei_nsh_alert_action>{};
                for (const auto& made : m_dialog.m_actions) {
                    actions.push_back(rei_nsh_alert_action{
                        .id = rei_nsh_str{.data = made.id.data(), .size = made.id.size()},
                        .label = rei_nsh_str{.data = made.label.data(), .size = made.label.size()},
                        .role = made.role,
                    });
                }

                auto field = rei_nsh_alert_input{
                    .default_value = {},
                    .placeholder = {.kind = rei_nsh_option_kind::absent, .text = {}},
                    .select_text_on_focus = false,
                    .required = false,
                };
                if (const auto& input = m_dialog.m_input) {
                    field = rei_nsh_alert_input{
                        .default_value =
                            {
                                .data = input->default_value.data(),
                                .size = input->default_value.size(),
                            },
                        .placeholder = detail::text_option(input->placeholder),
                        .select_text_on_focus = input->select_text_on_focus,
                        .required = input->required,
                    };
                }

                auto crossing = rei_nsh_alert{
                    .title = detail::text_option(m_dialog.m_title),
                    .description = detail::text_option(m_dialog.m_description),
                    .actions = actions.data(),
                    .count = actions.size(),
                    .input_kind = m_dialog.m_input ? rei_nsh_option_kind::given : rei_nsh_option_kind::absent,
                    .input = field,
                    .sheet = m_dialog.m_sheet,
                };
                auto answer = rei_nsh_alert_sink{
                    .into = &m_result,
                    .write = [](void* into, rei_nsh_alert_field which, rei_nsh_str text) noexcept -> void {
                        auto& answered = *static_cast<nsh::alert_result*>(into);
                        if (which == rei_nsh_alert_field::action) {
                            answered.action.emplace(text.data, text.size);
                        } else {
                            answered.value.emplace(text.data, text.size);
                        }
                    },
                };

                auto& promise = handle.promise();
                auto registered = detail::call(rei_nsh_await_alert, promise.step(), &crossing, answer);
                if (!registered) {
                    promise.fail(std::move(registered.error()));
                }
            }

            auto await_resume() -> nsh::alert_result { return std::move(m_result); }
        };
    } // namespace detail

    inline auto alert_dialog::show() && -> detail::shown_alert {
        return detail::shown_alert{std::move(*this)};
    }
} // namespace rei::nsh
