#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/element.hpp"
#include "rei/nsh/flow.hpp"
#include "rei/nsh/pixels.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    namespace detail {
        template <typename Source>
        concept image_source = nsh::reactive<Source, std::string_view> || nsh::reactive<Source, nsh::pixels>;

        template <typename Source>
        using shown_value = std::conditional_t<nsh::reactive<Source, nsh::pixels>, nsh::pixels, std::string>;

        template <typename Value, typename Source>
        [[nodiscard]] auto current(Source& source) -> std::expected<Value, rei::error> {
            if constexpr (std::invocable<Source&>) {
                return detail::attempt(source).transform(
                    [](const auto& read) -> Value { return Value(read); });
            } else {
                return Value(source);
            }
        }

        template <typename Value, typename OnError> struct steady_slots {
            std::array<nsh::signal<Value>, 2> sources;
            std::array<Value, 2> held;
            std::array<bool, 2> loading;
            std::array<bool, 2> loaded;
            nsh::signal<std::size_t> front_signal;
            std::size_t front;
            std::optional<Value> waiting;
            OnError on_error;

            [[nodiscard]] auto show(std::size_t index) -> std::expected<void, rei::error> {
                front = index;
                return front_signal.set(index);
            }

            [[nodiscard]] auto arrive(const Value& wanted) -> std::expected<void, rei::error> {
                auto back = 1uz - front;
                if (loading.at(back)) {
                    waiting = wanted;
                    return {};
                }
                if (wanted == held.at(front)) {
                    return {};
                }
                if (wanted == held.at(back)) {
                    if (!loaded.at(back)) {
                        return {};
                    }

                    return show(back);
                }

                held.at(back) = wanted;
                loading.at(back) = true;
                loaded.at(back) = false;
                return sources.at(back).set(wanted);
            }

            [[nodiscard]] auto take_waiting() -> std::expected<void, rei::error> {
                if (!waiting) {
                    return {};
                }

                auto wanted = std::move(*waiting);
                waiting.reset();
                return arrive(wanted);
            }

            [[nodiscard]] auto load(std::size_t index) -> std::expected<void, rei::error> {
                if (!loading.at(index)) {
                    return {};
                }

                loading.at(index) = false;
                loaded.at(index) = true;
                auto shown = index == front ? std::expected<void, rei::error>{} : show(index);
                auto taken = take_waiting();
                return shown.and_then([&] -> std::expected<void, rei::error> { return taken; });
            }

            [[nodiscard]] auto fail(std::size_t index, std::string_view said)
                -> std::expected<void, rei::error> {
                if (!loading.at(index)) {
                    return {};
                }

                loading.at(index) = false;
                if (index == front) {
                    return take_waiting();
                }

                auto told = std::expected<void, rei::error>{};
                if constexpr (std::invocable<OnError&, const std::string_view&>) {
                    told = detail::attempt(on_error, said);
                } else {
                    told = detail::attempt(on_error);
                }
                auto taken = take_waiting();
                return told.and_then([&] -> std::expected<void, rei::error> { return taken; });
            }
        };
    } // namespace detail

    class steady_image : public nsh::element {
      public:
        using filtering = std::function<auto(nsh::image)->nsh::image>;

      private:
        std::shared_ptr<filtering> m_filtering;

        template <detail::image_source Source, nsh::listener_of<std::string_view> OnError>
        steady_image(Source source, OnError on_error, std::shared_ptr<filtering> filtering)
            : nsh::element(detail::hand_over(nsh::view().child(
                  nsh::dynamic([source = std::move(source), on_error = std::move(on_error),
                                filtering] mutable -> std::expected<nsh::element, rei::error> {
                      using value = detail::shown_value<Source>;
                      using slots_type = detail::steady_slots<value, OnError>;

                      auto first = nsh::untracked(
                          [&] -> std::expected<value, rei::error> { return detail::current<value>(source); });
                      if (!first) {
                          return std::unexpected(std::move(first.error()));
                      }

                      auto slots = std::make_shared<slots_type>(slots_type{
                          .sources = {nsh::signal<value>{*first}, nsh::signal<value>{*first}},
                          .held = {*first, *first},
                          .loading = {true, true},
                          .loaded = {false, false},
                          .front_signal = nsh::signal<std::size_t>{0uz},
                          .front = 0uz,
                          .waiting = std::nullopt,
                          .on_error = on_error,
                      });
                      auto watched = nsh::effect([source, slots] mutable -> std::expected<void, rei::error> {
                          return detail::current<value>(source).and_then(
                              [&](const value& wanted) -> std::expected<void, rei::error> {
                                  return slots->arrive(wanted);
                              });
                      });
                      if (!watched) {
                          return std::unexpected(std::move(watched.error()));
                      }

                      auto slot = [&slots, &filtering](std::size_t index) -> nsh::image {
                          auto picture =
                              nsh::image(slots->sources.at(index))
                                  .tw([slots, index] -> std::expected<std::string, rei::error> {
                                      return slots->front_signal.get().transform(
                                          [index](std::size_t shown) -> std::string {
                                              return shown == index ? "relative w-full h-full opacity-100"
                                                                    : "absolute inset-0 opacity-0";
                                          });
                                  })
                                  .on_load([slots, index] -> std::expected<void, rei::error> {
                                      return slots->load(index);
                                  })
                                  .on_error([slots, index](
                                                std::string_view said) -> std::expected<void, rei::error> {
                                      return slots->fail(index, said);
                                  });
                          if (!*filtering) {
                              return picture;
                          }

                          return (*filtering)(std::move(picture));
                      };
                      return nsh::view().tw("w-full h-full").child(slot(0)).child(slot(1));
                  })))),
              m_filtering(std::move(filtering)) {}

      public:
        template <detail::image_source Source>
        explicit steady_image(Source source) : steady_image(std::move(source), [] -> void {}) {}

        template <detail::image_source Source, nsh::listener_of<std::string_view> OnError>
        steady_image(Source source, OnError on_error)
            : steady_image(std::move(source), std::move(on_error), std::make_shared<filtering>()) {}

        template <typename Self, typename Kid> auto child(this Self&& self, Kid&& kid) -> Self = delete;

        template <typename Self, std::copy_constructible... Filters>
            requires requires(nsh::image picture, Filters... filters) {
                std::move(picture).filter(filters...);
            }
        auto filter(this Self&& self, Filters... filters) -> Self {
            *self.m_filtering = [filters...](nsh::image picture) -> nsh::image {
                return std::move(picture).filter(filters...);
            };
            return std::forward<Self>(self);
        }
    };
} // namespace rei::nsh
