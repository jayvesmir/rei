#pragma once

#include <concepts>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"

namespace rei::nsh {
    template <typename Callable, typename T>
    concept yields = std::invocable<Callable&> &&
                     (std::convertible_to<std::invoke_result_t<Callable&>, T> ||
                      std::convertible_to<std::invoke_result_t<Callable&>, std::expected<T, rei::error>>);

    template <typename Value, typename T>
    concept reactive = std::convertible_to<Value, T> || yields<Value, T>;

    namespace detail {
        template <typename Value, typename Read>
        auto read(detail::operation<rei_nsh_node, rei_nsh_borrowed> run, detail::node kept, Read& read)
            -> detail::expected_for<std::invoke_result_t<Read&, const Value&>> {
            if (!kept) {
                return std::unexpected(rei::error{kept.error(), "when it was made"});
            }

            auto made = std::optional<detail::expected_for<std::invoke_result_t<Read&, const Value&>>>{};
            auto reader = [&](void* value) -> void {
                made.emplace(detail::attempt(read, *static_cast<const Value*>(value)));
            };

            auto ran = detail::call(run, *kept, detail::borrow(reader));
            if (!ran) {
                return std::unexpected(std::move(ran.error()));
            }

            return std::move(*made);
        }

        template <typename... Args>
        auto make_node(detail::operation<rei_nsh_node*, Args...> run, std::type_identity_t<Args>... args)
            -> detail::node {
            auto made = rei_nsh_node{};
            return detail::call(run, &made, args...)
                .transform([&] -> rei_nsh_node { return made; })
                .transform_error([](const rei::error& failed) -> nsh::error_code {
                    return static_cast<nsh::error_code>(failed.code().value());
                });
        }

        struct from_handle {};
    } // namespace detail

    template <typename T> class signal {
      private:
        detail::node m_node;

        signal([[maybe_unused]] detail::from_handle tag, detail::node made) : m_node(made) {}

        template <std::default_initializable Value> friend auto global() -> nsh::signal<Value>;

      public:
        explicit signal(T value)
            : m_node(detail::make_node(rei_nsh_signal, new T(std::move(value)), &detail::value_vt<T>)) {}

        [[nodiscard]] auto get() const -> std::expected<T, rei::error> {
            auto copy = [](const T& value) -> std::expected<T, rei::error> {
                return std::expected<T, rei::error>(value);
            };
            return detail::read<T>(rei_nsh_read, m_node, copy);
        }

        [[nodiscard]] auto get_untracked() const -> std::expected<T, rei::error> {
            auto copy = [](const T& value) -> std::expected<T, rei::error> {
                return std::expected<T, rei::error>(value);
            };
            return detail::read<T>(rei_nsh_read_untracked, m_node, copy);
        }

        [[nodiscard]] auto operator()() const -> std::expected<T, rei::error> { return get(); }

        template <std::invocable<const T&> Read>
        [[nodiscard]] auto with(Read&& read) const
            -> detail::expected_for<std::invoke_result_t<Read&, const T&>> {
            return detail::read<T>(rei_nsh_read, m_node, read);
        }

        [[nodiscard]] auto set(T value) const -> std::expected<void, rei::error> {
            if (!m_node) {
                return std::unexpected(rei::error{m_node.error(), "when it was made"});
            }

            return detail::call(rei_nsh_write, *m_node, new T(std::move(value)), &detail::value_vt<T>);
        }

        template <std::invocable<T&> Change>
        [[nodiscard]] auto update(Change&& change) const -> std::expected<void, rei::error> {
            return get_untracked().and_then([&](T value) -> std::expected<void, rei::error> {
                return detail::attempt(change, value)
                    .and_then(
                        [&](auto&&...) -> std::expected<void, rei::error> { return set(std::move(value)); });
            });
        }
    };

    template <typename T> class computed {
      private:
        detail::node m_node;

      public:
        template <yields<T> Compute>
        explicit computed(Compute compute)
            : m_node(detail::make_node(
                  rei_nsh_computed,
                  detail::closure([compute = std::move(compute)](
                                      void* out) mutable -> std::expected<void, rei::error> {
                      *static_cast<void**>(out) = new std::expected<T, rei::error>(detail::attempt(compute));
                      return {};
                  }),
                  &detail::memo_vt<T>)) {}

        [[nodiscard]] auto get() const -> std::expected<T, rei::error> {
            auto copy = [](const std::expected<T, rei::error>& stored) -> std::expected<T, rei::error> {
                return stored;
            };
            return detail::read<std::expected<T, rei::error>>(rei_nsh_read, m_node, copy);
        }

        [[nodiscard]] auto get_untracked() const -> std::expected<T, rei::error> {
            auto copy = [](const std::expected<T, rei::error>& stored) -> std::expected<T, rei::error> {
                return stored;
            };
            return detail::read<std::expected<T, rei::error>>(rei_nsh_read_untracked, m_node, copy);
        }

        [[nodiscard]] auto operator()() const -> std::expected<T, rei::error> { return get(); }

        template <std::invocable<const T&> Read>
        [[nodiscard]] auto with(Read&& read) const
            -> detail::expected_for<std::invoke_result_t<Read&, const T&>> {
            auto unwrap = [&](const std::expected<T, rei::error>& stored)
                -> detail::expected_for<std::invoke_result_t<Read&, const T&>> {
                if (!stored) {
                    return std::unexpected(stored.error());
                }

                return detail::attempt(read, *stored);
            };
            return detail::read<std::expected<T, rei::error>>(rei_nsh_read, m_node, unwrap);
        }
    };

    template <typename Compute>
    computed(Compute)
        -> computed<typename detail::unwrapped<std::remove_cvref_t<std::invoke_result_t<Compute&>>>::type>;

    template <typename T> class read_signal {
      private:
        detail::node m_node;

      public:
        explicit read_signal(rei_nsh_node node) : m_node(node) {}

        [[nodiscard]] auto get() const -> std::expected<T, rei::error> {
            auto copy = [](const T& value) -> std::expected<T, rei::error> {
                return std::expected<T, rei::error>(value);
            };
            return detail::read<T>(rei_nsh_read, m_node, copy);
        }

        [[nodiscard]] auto get_untracked() const -> std::expected<T, rei::error> {
            auto copy = [](const T& value) -> std::expected<T, rei::error> {
                return std::expected<T, rei::error>(value);
            };
            return detail::read<T>(rei_nsh_read_untracked, m_node, copy);
        }

        [[nodiscard]] auto operator()() const -> std::expected<T, rei::error> { return get(); }

        template <std::invocable<const T&> Read>
        [[nodiscard]] auto with(Read&& read) const
            -> detail::expected_for<std::invoke_result_t<Read&, const T&>> {
            return detail::read<T>(rei_nsh_read, m_node, read);
        }
    };

    namespace detail {
        template <typename Source> struct source_value;

        template <typename T> struct source_value<nsh::signal<T>> {
            using type = T;
        };

        template <typename T> struct source_value<nsh::computed<T>> {
            using type = T;
        };

        template <typename T> struct source_value<nsh::read_signal<T>> {
            using type = T;
        };

        template <typename Read, typename... Sources>
        using read_result =
            std::invoke_result_t<Read&, const typename detail::source_value<Sources>::type&...>;

        template <typename Read, typename Source, typename... Rest>
        auto read_each(Read& read, const Source& source, const Rest&... rest)
            -> detail::expected_for<detail::read_result<Read, Source, Rest...>> {
            if constexpr (sizeof...(Rest) == 0) {
                return source.with(read);
            } else {
                return source.with([&](const auto& value)
                                       -> detail::expected_for<detail::read_result<Read, Source, Rest...>> {
                    auto bound = [&](const auto&... values) -> decltype(auto) {
                        return std::invoke(read, value, values...);
                    };
                    return detail::read_each(bound, rest...);
                });
            }
        }
    } // namespace detail

    template <typename Read, typename... Sources>
        requires(sizeof...(Sources) > 0)
    [[nodiscard]] auto with(Read&& read, const Sources&... sources)
        -> detail::expected_for<detail::read_result<Read, Sources...>> {
        return detail::read_each(read, sources...);
    }

    template <yields<void> Run> [[nodiscard]] auto effect(Run run) -> std::expected<void, rei::error> {
        return detail::call(
            rei_nsh_effect,
            detail::closure([run = std::move(run)](void*) mutable -> std::expected<void, rei::error> {
                return detail::attempt(run);
            }));
    }

    template <yields<void> Run> [[nodiscard]] auto batch(Run&& run) -> std::expected<void, rei::error> {
        auto made = std::expected<void, rei::error>{};
        auto inside = [&](void*) -> void { made = detail::attempt(run); };

        return detail::call(rei_nsh_batch, detail::borrow(inside))
            .and_then([&] -> std::expected<void, rei::error> { return made; });
    }

    template <std::invocable Run>
    [[nodiscard]] auto untracked(Run&& run) -> detail::expected_for<std::invoke_result_t<Run&>> {
        auto made = std::optional<detail::expected_for<std::invoke_result_t<Run&>>>{};
        auto inside = [&](void*) -> void { made.emplace(detail::attempt(run)); };

        auto ran = detail::call(rei_nsh_untracked, detail::borrow(inside));
        if (!ran) {
            return std::unexpected(std::move(ran.error()));
        }

        return std::move(*made);
    }

    template <yields<void> Run> [[nodiscard]] auto cleanup(Run run) -> std::expected<void, rei::error> {
        return detail::call(
            rei_nsh_cleanup,
            detail::closure([run = std::move(run)](void*) mutable -> std::expected<void, rei::error> {
                return detail::attempt(run);
            }));
    }

    namespace detail {
        template <typename T> inline constinit char context_key = 0;
    } // namespace detail

    template <std::copy_constructible T>
    [[nodiscard]] auto provide_context(T value) -> std::expected<void, rei::error> {
        return detail::call(rei_nsh_provide_context, &detail::context_key<T>, new T(std::move(value)),
                            &detail::value_vt<T>);
    }

    template <std::copy_constructible T>
    [[nodiscard]] auto use_context() -> std::expected<std::optional<T>, rei::error> {
        auto copy = [](const T& value) -> T { return value; };
        auto found = std::optional<std::expected<T, rei::error>>{};
        auto reader = [&](void* value) -> void {
            found.emplace(detail::attempt(copy, *static_cast<const T*>(value)));
        };

        auto ran = detail::call(rei_nsh_use_context, &detail::context_key<T>, detail::borrow(reader));
        if (!ran) {
            return std::unexpected(std::move(ran.error()));
        }
        if (!found) {
            return std::optional<T>{};
        }

        return std::move(*found).transform([](T value) -> std::optional<T> { return value; });
    }

    namespace detail {
        template <typename T> inline constinit char global_key = 0;
    } // namespace detail

    template <std::default_initializable T> [[nodiscard]] auto global() -> nsh::signal<T> {
        auto present = false;
        auto found = detail::make_node(rei_nsh_global, &present, &detail::global_key<T>);
        if (!found || present) {
            return nsh::signal<T>{detail::from_handle{}, found};
        }

        auto made =
            detail::make_node(rei_nsh_global_make, &detail::global_key<T>, new T{}, &detail::value_vt<T>);
        return nsh::signal<T>{detail::from_handle{}, made};
    }
} // namespace rei::nsh
