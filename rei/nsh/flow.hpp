#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    namespace detail {
        template <typename Result>
        concept builds = std::convertible_to<Result, nsh::element> ||
                         std::convertible_to<Result, std::expected<nsh::element, rei::error>>;

        template <typename Items>
        using items_of = detail::unwrapped<std::remove_cvref_t<std::invoke_result_t<Items&>>>::type;

        template <typename Items> using item_of = std::ranges::range_value_t<detail::items_of<Items>>;

        template <typename Key, typename Item>
        using key_of = detail::unwrapped<std::remove_cvref_t<std::invoke_result_t<Key&, const Item&>>>::type;

        template <typename Fallback>
        concept fallback = std::invocable<Fallback&, const rei::error&> &&
                           detail::builds<std::invoke_result_t<Fallback&, const rei::error&>>;

        template <typename Items>
        concept item_list = std::invocable<Items&> && std::ranges::input_range<detail::items_of<Items>> &&
                            std::copy_constructible<detail::item_of<Items>>;

        template <typename Key, typename Item>
        concept key_for = std::invocable<Key&, const Item&> &&
                          (std::integral<detail::key_of<Key, Item>> ||
                           std::convertible_to<const detail::key_of<Key, Item>&, std::string_view>);

        template <typename Row, typename Item>
        concept row_for =
            std::invocable<Row&, nsh::read_signal<Item>, nsh::read_signal<std::size_t>> &&
            detail::builds<std::invoke_result_t<Row&, nsh::read_signal<Item>, nsh::read_signal<std::size_t>>>;
    } // namespace detail

    class region {
      private:
        nsh::element m_element;

      public:
        explicit region(std::expected<detail::element_box, rei::error> made) : m_element(std::move(made)) {}

        [[nodiscard]] auto error() const -> std::optional<rei::error> { return m_element.error(); }

        operator nsh::element() && { return std::move(m_element); }
    };

    namespace detail {
        template <yields<nsh::element> Builder> auto builder(Builder build) -> rei_nsh_fn {
            return detail::closure(
                [build = std::move(build)](void* out) mutable -> std::expected<void, rei::error> {
                    return detail::give(build(), static_cast<rei_nsh_element**>(out));
                });
        }

        template <reactive<bool> Condition> auto holds(Condition condition) -> rei_nsh_fn {
            if constexpr (std::invocable<Condition&>) {
                return detail::closure([condition = std::move(condition)](
                                           void* held) mutable -> std::expected<void, rei::error> {
                    return detail::attempt(condition).transform(
                        [held](bool value) -> void { *static_cast<bool*>(held) = value; });
                });
            } else {
                return detail::closure(
                    [value = static_cast<bool>(condition)](void* held) -> std::expected<void, rei::error> {
                        *static_cast<bool*>(held) = value;
                        return {};
                    });
            }
        }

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
    } // namespace detail

    template <reactive<bool> Condition, yields<nsh::element> Then>
    [[nodiscard]] auto when(Condition condition, Then then) -> nsh::region {
        auto made = detail::make<detail::element_box>(rei_nsh_when, detail::holds(std::move(condition)),
                                                      detail::builder(std::move(then)));
        return nsh::region{std::move(made)};
    }

    template <reactive<bool> Condition, yields<nsh::element> Then, yields<nsh::element> Otherwise>
    [[nodiscard]] auto when(Condition condition, Then then, Otherwise otherwise) -> nsh::region {
        auto made = detail::make<detail::element_box>(
            rei_nsh_when_otherwise, detail::holds(std::move(condition)), detail::builder(std::move(then)),
            detail::builder(std::move(otherwise)));
        return nsh::region{std::move(made)};
    }

    template <yields<nsh::element> Builder> [[nodiscard]] auto dynamic(Builder builder) -> nsh::region {
        auto made = detail::make<detail::element_box>(rei_nsh_dynamic, detail::builder(std::move(builder)));
        return nsh::region{std::move(made)};
    }

    template <yields<nsh::element> View, detail::fallback Fallback>
    [[nodiscard]] auto catch_error(View view, Fallback fallback) -> nsh::region {
        auto shown = detail::closure(
            [fallback = std::move(fallback)](void* arg) mutable -> std::expected<void, rei::error> {
                auto& given = *static_cast<rei_nsh_fallback*>(arg);
                auto message = std::string_view{given.message.data, given.message.size};
                auto taken = detail::kept != nullptr ? detail::kept->take(message) : std::nullopt;
                auto caught =
                    std::move(taken).value_or(rei::error{nsh::error_code::failed, std::string{message}});

                return detail::give(fallback(std::as_const(caught)), given.out);
            });

        auto made =
            detail::make<detail::element_box>(rei_nsh_catch_error, detail::builder(std::move(view)), shown);
        return nsh::region{std::move(made)};
    }

    template <detail::item_list Items, detail::key_for<detail::item_of<Items>> Key,
              detail::row_for<detail::item_of<Items>> Row>
    [[nodiscard]] auto each(Items items, Key key, Row row) -> nsh::region {
        using item = detail::item_of<Items>;

        auto listed = detail::closure([items = std::move(items), key = std::move(key)](
                                          void* list) mutable -> std::expected<void, rei::error> {
            return detail::attempt(items).and_then([&](auto produced) -> std::expected<void, rei::error> {
                for (auto&& listed_item : produced) {
                    auto held = [&] -> std::unique_ptr<item> {
                        if constexpr (std::ranges::view<detail::items_of<Items>>) {
                            return std::make_unique<item>(std::forward<decltype(listed_item)>(listed_item));
                        } else {
                            return std::make_unique<item>(std::move(listed_item));
                        }
                    }();

                    auto keyed = detail::attempt(key, std::as_const(*held));
                    if (!keyed) {
                        return std::unexpected(std::move(keyed.error()));
                    }

                    auto pushed = detail::call(rei_nsh_item, static_cast<rei_nsh_items*>(list),
                                               static_cast<void*>(held.release()), &detail::value_vt<item>,
                                               detail::item_key(*keyed));
                    if (!pushed) {
                        return pushed;
                    }
                }

                return {};
            });
        });

        auto shown =
            detail::closure([row = std::move(row)](void* arg) mutable -> std::expected<void, rei::error> {
                auto& given = *static_cast<rei_nsh_row*>(arg);
                return detail::give(
                    row(nsh::read_signal<item>{given.item}, nsh::read_signal<std::size_t>{given.index}),
                    given.out);
            });

        auto made = detail::make<detail::element_box>(rei_nsh_each, listed, shown);
        return nsh::region{std::move(made)};
    }
} // namespace rei::nsh
