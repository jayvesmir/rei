#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/detail/formatters.hpp"
#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/signal.hpp"

namespace rei::nsh {
    namespace detail {
        enum class length_unit : std::uint8_t {
            points,
            fraction,
            automatic,
        };

        struct measure {
            detail::length_unit unit = detail::length_unit::points;
            float value = 0.0F;
        };
    } // namespace detail

    class absolute_length {
      private:
        float m_points;

      public:
        constexpr explicit absolute_length(float points) : m_points(points) {}

        [[nodiscard]] constexpr auto points() const -> float { return m_points; }
    };

    class definite_length {
      private:
        detail::measure m_measure;

      public:
        constexpr explicit definite_length(detail::measure given) : m_measure(given) {}
        constexpr definite_length(nsh::absolute_length given)
            : m_measure{.unit = detail::length_unit::points, .value = given.points()} {}

        [[nodiscard]] constexpr auto measured() const -> detail::measure { return m_measure; }
    };

    class length {
      private:
        detail::measure m_measure;

      public:
        constexpr explicit length(detail::measure given) : m_measure(given) {}
        constexpr length(nsh::definite_length given) : m_measure(given.measured()) {}
        constexpr length(nsh::absolute_length given) : length(nsh::definite_length{given}) {}

        [[nodiscard]] constexpr auto measured() const -> detail::measure { return m_measure; }
    };

    class color {
      private:
        std::uint32_t m_packed;

      public:
        constexpr explicit color(std::uint32_t packed) : m_packed(packed) {}

        [[nodiscard]] constexpr auto packed() const -> std::uint32_t { return m_packed; }
    };

    [[nodiscard]] constexpr auto px(float points) -> nsh::absolute_length {
        return nsh::absolute_length{points};
    }

    [[nodiscard]] constexpr auto rems(float count) -> nsh::absolute_length {
        return nsh::absolute_length{count * 16.0F};
    }

    [[nodiscard]] constexpr auto relative(float fraction) -> nsh::definite_length {
        return nsh::definite_length{
            detail::measure{.unit = detail::length_unit::fraction, .value = fraction}};
    }

    [[nodiscard]] constexpr auto percentage(float fraction) -> nsh::definite_length {
        return nsh::relative(fraction);
    }

    [[nodiscard]] constexpr auto auto_() -> nsh::length {
        return nsh::length{detail::measure{.unit = detail::length_unit::automatic, .value = 0.0F}};
    }

    [[nodiscard]] constexpr auto rgb(std::uint32_t hex) -> nsh::color {
        return nsh::color{(hex << 8U) | 0xffU};
    }

    [[nodiscard]] constexpr auto rgba(std::uint32_t hex) -> nsh::color {
        return nsh::color{hex};
    }

    [[nodiscard]] inline auto hsla(float hue, float saturation, float lightness, float alpha) -> nsh::color {
        auto degrees = std::fmod(std::clamp(hue, 0.0F, 1.0F), 1.0F) * 360.0F;
        auto light = std::clamp(lightness, 0.0F, 1.0F);
        auto chroma = std::clamp(saturation, 0.0F, 1.0F) * std::min(light, 1.0F - light);
        auto channel = [&](float offset) -> float {
            auto turn = std::fmod(offset + (degrees / 30.0F), 12.0F);
            return light - (chroma * std::clamp(std::min(turn - 3.0F, 9.0F - turn), -1.0F, 1.0F));
        };
        auto byte = [](float part) -> std::uint32_t {
            return static_cast<std::uint32_t>(std::round(std::clamp(part, 0.0F, 1.0F) * 255.0F));
        };

        return nsh::color{(byte(channel(0.0F)) << 24U) | (byte(channel(8.0F)) << 16U) |
                          (byte(channel(4.0F)) << 8U) | byte(std::clamp(alpha, 0.0F, 1.0F))};
    }

    using filter_kind = rei_nsh_filter_kind;
    using filter = rei_nsh_filter;

    [[nodiscard]] constexpr auto blur(nsh::absolute_length radius) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::blur, .amount = radius.points()};
    }

    [[nodiscard]] constexpr auto brightness(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::brightness, .amount = amount};
    }

    [[nodiscard]] constexpr auto contrast(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::contrast, .amount = amount};
    }

    [[nodiscard]] constexpr auto grayscale(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::grayscale, .amount = amount};
    }

    [[nodiscard]] constexpr auto hue_rotate(float degrees) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::hue_rotate, .amount = degrees};
    }

    [[nodiscard]] constexpr auto invert(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::invert, .amount = amount};
    }

    [[nodiscard]] constexpr auto opacity(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::opacity, .amount = amount};
    }

    [[nodiscard]] constexpr auto saturate(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::saturate, .amount = amount};
    }

    [[nodiscard]] constexpr auto sepia(float amount) -> nsh::filter {
        return nsh::filter{.kind = nsh::filter_kind::sepia, .amount = amount};
    }

    [[nodiscard]] constexpr auto drop_shadow(nsh::absolute_length offset_x, nsh::absolute_length offset_y,
                                             nsh::absolute_length blur, nsh::color color) -> nsh::filter {
        return nsh::filter{
            .kind = nsh::filter_kind::drop_shadow,
            .amount = blur.points(),
            .offset_x = offset_x.points(),
            .offset_y = offset_y.points(),
            .color = color.packed(),
        };
    }

    enum class blend_mode : std::uint8_t {
        normal,
        multiply,
        screen,
        overlay,
        darken,
        lighten,
        color_dodge,
        color_burn,
        hard_light,
        soft_light,
        difference,
        exclusion,
        hue,
        saturation,
        color,
        luminosity,
        plus_darker,
        plus_lighter,
    };

    enum class glass_effect : std::uint8_t {
        none,
        regular,
        clear,
    };

    namespace detail {
        using shown_style = std::variant<float, std::string>;

        inline auto shown(nsh::length given) -> detail::shown_style {
            auto measured = given.measured();
            switch (measured.unit) {
            case detail::length_unit::points:
                return measured.value;
            case detail::length_unit::fraction:
                return std::format("{}%", measured.value * 100.0F);
            case detail::length_unit::automatic:
                return std::string{"auto"};
            }
            std::unreachable();
        }

        inline auto shown(nsh::color given) -> std::string {
            return std::format("#{:08x}", given.packed());
        }

        inline auto shown(std::span<const nsh::filter> list) -> std::string {
            if (list.empty()) {
                return "none";
            }

            auto text = std::string{};
            auto out = std::back_inserter(text);
            for (const auto& each : list) {
                if (!text.empty()) {
                    text += ' ';
                }

                switch (each.kind) {
                case nsh::filter_kind::blur:
                    std::format_to(out, "blur({}px)", each.amount);
                    break;
                case nsh::filter_kind::brightness:
                    std::format_to(out, "brightness({})", each.amount);
                    break;
                case nsh::filter_kind::contrast:
                    std::format_to(out, "contrast({})", each.amount);
                    break;
                case nsh::filter_kind::grayscale:
                    std::format_to(out, "grayscale({})", each.amount);
                    break;
                case nsh::filter_kind::hue_rotate:
                    std::format_to(out, "hue-rotate({}deg)", each.amount);
                    break;
                case nsh::filter_kind::invert:
                    std::format_to(out, "invert({})", each.amount);
                    break;
                case nsh::filter_kind::opacity:
                    std::format_to(out, "opacity({})", each.amount);
                    break;
                case nsh::filter_kind::saturate:
                    std::format_to(out, "saturate({})", each.amount);
                    break;
                case nsh::filter_kind::sepia:
                    std::format_to(out, "sepia({})", each.amount);
                    break;
                case nsh::filter_kind::drop_shadow:
                    std::format_to(out, "drop-shadow({}px {}px {}px #{:08x})", each.offset_x, each.offset_y,
                                   each.amount, each.color);
                    break;
                }
            }

            return text;
        }

        constexpr auto shown(nsh::blend_mode given) -> std::string_view {
            switch (given) {
            case nsh::blend_mode::normal:
                return "normal";
            case nsh::blend_mode::multiply:
                return "multiply";
            case nsh::blend_mode::screen:
                return "screen";
            case nsh::blend_mode::overlay:
                return "overlay";
            case nsh::blend_mode::darken:
                return "darken";
            case nsh::blend_mode::lighten:
                return "lighten";
            case nsh::blend_mode::color_dodge:
                return "color-dodge";
            case nsh::blend_mode::color_burn:
                return "color-burn";
            case nsh::blend_mode::hard_light:
                return "hard-light";
            case nsh::blend_mode::soft_light:
                return "soft-light";
            case nsh::blend_mode::difference:
                return "difference";
            case nsh::blend_mode::exclusion:
                return "exclusion";
            case nsh::blend_mode::hue:
                return "hue";
            case nsh::blend_mode::saturation:
                return "saturation";
            case nsh::blend_mode::color:
                return "color";
            case nsh::blend_mode::luminosity:
                return "luminosity";
            case nsh::blend_mode::plus_darker:
                return "plus-darker";
            case nsh::blend_mode::plus_lighter:
                return "plus-lighter";
            }
            std::unreachable();
        }

        constexpr auto shown(nsh::glass_effect given) -> std::string_view {
            switch (given) {
            case nsh::glass_effect::none:
                return "none";
            case nsh::glass_effect::regular:
                return "regular";
            case nsh::glass_effect::clear:
                return "clear";
            }
            std::unreachable();
        }

        inline auto number_of(float given) -> float {
            return given;
        }

        inline auto number_of(nsh::absolute_length given) -> float {
            return given.points();
        }

        template <typename Value> auto style_value(const Value& value) -> rei_nsh_style_value {
            if constexpr (std::convertible_to<const Value&, float>) {
                return rei_nsh_style_value{
                    .kind = rei_nsh_style_kind::number,
                    .number = static_cast<float>(value),
                    .text = {},
                };
            } else {
                auto viewed = std::string_view{value};
                return rei_nsh_style_value{
                    .kind = rei_nsh_style_kind::text,
                    .number = 0.0F,
                    .text = {.data = viewed.data(), .size = viewed.size()},
                };
            }
        }

        inline auto put_value(const detail::shown_style& shown) -> rei_nsh_style_value {
            if (const auto* number = std::get_if<float>(&shown)) {
                return rei_nsh_style_value{.kind = rei_nsh_style_kind::number, .number = *number, .text = {}};
            }

            const auto& text = std::get<std::string>(shown);
            return rei_nsh_style_value{
                .kind = rei_nsh_style_kind::text,
                .number = 0.0F,
                .text = {.data = text.data(), .size = text.size()},
            };
        }

        [[nodiscard]] inline auto fixed_style(rei_nsh_element* into, std::string_view key,
                                              rei_nsh_style_value value) -> std::expected<void, rei::error> {
            return detail::call(rei_nsh_style, into, rei_nsh_str{.data = key.data(), .size = key.size()},
                                value);
        }

        [[nodiscard]] inline auto fixed_style(rei_nsh_styles* into, std::string_view key,
                                              rei_nsh_style_value value) -> std::expected<void, rei::error> {
            return detail::call(rei_nsh_styles_put, into, rei_nsh_str{.data = key.data(), .size = key.size()},
                                value);
        }

        [[nodiscard]] inline auto bound_style(rei_nsh_element* into, std::string_view key, rei_nsh_fn bound)
            -> std::expected<void, rei::error> {
            return detail::call(rei_nsh_style_bound, into,
                                rei_nsh_str{.data = key.data(), .size = key.size()}, bound);
        }

        [[nodiscard]] inline auto bound_style(rei_nsh_styles* into, std::string_view key, rei_nsh_fn bound)
            -> std::expected<void, rei::error> {
            return detail::call(rei_nsh_styles_bound, into,
                                rei_nsh_str{.data = key.data(), .size = key.size()}, bound);
        }

        class typed_styles {
          private:
            template <typename T, typename Self, typename Value>
            static auto _numbered(Self&& self, std::string_view key, Value value) -> Self {
                if constexpr (std::convertible_to<Value, T>) {
                    return std::forward<Self>(self).style(key, detail::number_of(static_cast<T>(value)));
                } else {
                    return std::forward<Self>(self).style(
                        key, [value = std::move(value)] mutable -> std::expected<float, rei::error> {
                            return detail::attempt(value).transform(
                                [](const T& now) -> float { return detail::number_of(now); });
                        });
                }
            }

            template <typename Self, typename Value>
            static auto _colored(Self&& self, std::string_view key, Value value) -> Self {
                if constexpr (std::convertible_to<Value, nsh::color>) {
                    return std::forward<Self>(self).style(
                        key, std::string_view{detail::shown(static_cast<nsh::color>(value))});
                } else {
                    return std::forward<Self>(self).style(
                        key, [value = std::move(value)] mutable -> std::expected<std::string, rei::error> {
                            return detail::attempt(value).transform(
                                [](const nsh::color& now) -> std::string { return detail::shown(now); });
                        });
                }
            }

            template <typename T, typename Self, typename Value>
            static auto _named(Self&& self, std::string_view key, Value value) -> Self {
                if constexpr (std::convertible_to<Value, T>) {
                    return std::forward<Self>(self).style(key, detail::shown(static_cast<T>(value)));
                } else {
                    return std::forward<Self>(self).style(
                        key,
                        [value = std::move(value)] mutable -> std::expected<std::string_view, rei::error> {
                            return detail::attempt(value).transform(
                                [](const T& now) -> std::string_view { return detail::shown(now); });
                        });
                }
            }

            template <typename Self, typename Value>
            static auto _filtered(Self&& self, std::string_view key, Value value) -> Self {
                if constexpr (std::invocable<Value&>) {
                    return std::forward<Self>(self).style(
                        key, [value = std::move(value)] mutable -> std::expected<std::string, rei::error> {
                            return detail::attempt(value).transform(
                                [](const std::vector<nsh::filter>& now) -> std::string {
                                    return detail::shown(now);
                                });
                        });
                } else {
                    return std::forward<Self>(self).style(key, std::string_view{detail::shown(value)});
                }
            }

            template <typename T, typename Self, typename Value>
            static auto _measured(Self&& self, std::string_view key, Value value) -> Self {
                if constexpr (std::convertible_to<Value, T>) {
                    auto shown = detail::shown(nsh::length{static_cast<T>(value)});
                    if (const auto* number = std::get_if<float>(&shown)) {
                        return std::forward<Self>(self).style(key, *number);
                    }

                    return std::forward<Self>(self).style(key,
                                                          std::string_view{std::get<std::string>(shown)});
                } else {
                    self._apply([&](auto* into) -> std::expected<void, rei::error> {
                        auto bound =
                            detail::closure([value = std::move(value)](
                                                void* slot) mutable -> std::expected<void, rei::error> {
                                return detail::attempt(value).and_then(
                                    [slot](const T& now) -> std::expected<void, rei::error> {
                                        auto shown = detail::shown(nsh::length{now});
                                        return detail::call(rei_nsh_style_put,
                                                            static_cast<rei_nsh_style_slot*>(slot),
                                                            detail::put_value(shown));
                                    });
                            });
                        return detail::bound_style(into, key, bound);
                    });

                    return std::forward<Self>(self);
                }
            }

          public:
            template <typename Self>
            auto style(this Self&& self, std::string_view key, std::string_view value) -> Self {
                self._apply([&](auto* into) -> std::expected<void, rei::error> {
                    return detail::fixed_style(into, key, detail::style_value(value));
                });

                return std::forward<Self>(self);
            }

            template <typename Self, typename Number>
                requires std::is_arithmetic_v<Number>
            auto style(this Self&& self, std::string_view key, Number value) -> Self {
                self._apply([&](auto* into) -> std::expected<void, rei::error> {
                    return detail::fixed_style(into, key, detail::style_value(static_cast<float>(value)));
                });

                return std::forward<Self>(self);
            }

            template <typename Self, typename Value>
                requires nsh::yields<Value, float> || nsh::yields<Value, std::string_view>
            auto style(this Self&& self, std::string_view key, Value value) -> Self {
                self._apply([&](auto* into) -> std::expected<void, rei::error> {
                    auto bound = detail::closure([value = std::move(value)](
                                                     void* slot) mutable -> std::expected<void, rei::error> {
                        auto produced = detail::attempt(value);
                        return produced.and_then(
                            [slot](const auto& current) -> std::expected<void, rei::error> {
                                return detail::call(rei_nsh_style_put, static_cast<rei_nsh_style_slot*>(slot),
                                                    detail::style_value(current));
                            });
                    });

                    return detail::bound_style(into, key, bound);
                });

                return std::forward<Self>(self);
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto p(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "padding",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto px(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self),
                                                                     "paddingHorizontal", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto py(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self),
                                                                     "paddingVertical", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto pt(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "paddingTop",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto pr(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "paddingRight",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto pb(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self),
                                                                     "paddingBottom", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto pl(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "paddingLeft",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto m(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "margin",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto mx(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "marginHorizontal",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto my(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "marginVertical",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto mt(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "marginTop",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto mr(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "marginRight",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto mb(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "marginBottom",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto ml(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "marginLeft",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto gap(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "gap",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto gap_x(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "columnGap",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto gap_y(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "rowGap",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto w(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "width",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto h(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "height",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto size(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(
                    typed_styles::_measured<nsh::length>(std::forward<Self>(self), "width", value), "height",
                    std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto min_w(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "minWidth",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto min_h(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "minHeight",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto max_w(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "maxWidth",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto max_h(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "maxHeight",
                                                            std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::length> Value>
            auto basis(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::length>(std::forward<Self>(self), "flexBasis",
                                                            std::move(value));
            }

            template <typename Self> auto flex_row(this Self&& self) -> Self {
                return std::forward<Self>(self).style("flexDirection", "row");
            }

            template <typename Self> auto flex_col(this Self&& self) -> Self {
                return std::forward<Self>(self).style("flexDirection", "column");
            }

            template <typename Self> auto flex_wrap(this Self&& self) -> Self {
                return std::forward<Self>(self).style("flexWrap", "wrap");
            }

            template <typename Self> auto flex_none(this Self&& self) -> Self {
                return std::forward<Self>(self).style("flexGrow", 0.0F).style("flexShrink", 0.0F);
            }

            template <typename Self, nsh::reactive<float> Value>
            auto flex_grow(this Self&& self, Value value) -> Self {
                return typed_styles::_numbered<float>(std::forward<Self>(self), "flexGrow", std::move(value));
            }

            template <typename Self, nsh::reactive<float> Value>
            auto flex_shrink(this Self&& self, Value value) -> Self {
                return typed_styles::_numbered<float>(std::forward<Self>(self), "flexShrink",
                                                      std::move(value));
            }

            template <typename Self> auto items_start(this Self&& self) -> Self {
                return std::forward<Self>(self).style("alignItems", "flex-start");
            }

            template <typename Self> auto items_center(this Self&& self) -> Self {
                return std::forward<Self>(self).style("alignItems", "center");
            }

            template <typename Self> auto items_end(this Self&& self) -> Self {
                return std::forward<Self>(self).style("alignItems", "flex-end");
            }

            template <typename Self> auto items_stretch(this Self&& self) -> Self {
                return std::forward<Self>(self).style("alignItems", "stretch");
            }

            template <typename Self> auto justify_start(this Self&& self) -> Self {
                return std::forward<Self>(self).style("justifyContent", "flex-start");
            }

            template <typename Self> auto justify_center(this Self&& self) -> Self {
                return std::forward<Self>(self).style("justifyContent", "center");
            }

            template <typename Self> auto justify_end(this Self&& self) -> Self {
                return std::forward<Self>(self).style("justifyContent", "flex-end");
            }

            template <typename Self> auto justify_between(this Self&& self) -> Self {
                return std::forward<Self>(self).style("justifyContent", "space-between");
            }

            template <typename Self> auto justify_around(this Self&& self) -> Self {
                return std::forward<Self>(self).style("justifyContent", "space-around");
            }

            template <typename Self> auto justify_evenly(this Self&& self) -> Self {
                return std::forward<Self>(self).style("justifyContent", "space-evenly");
            }

            template <typename Self, nsh::reactive<nsh::color> Value>
            auto bg(this Self&& self, Value value) -> Self {
                return typed_styles::_colored(std::forward<Self>(self), "backgroundColor", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::color> Value>
            auto text_color(this Self&& self, Value value) -> Self {
                return typed_styles::_colored(std::forward<Self>(self), "color", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::color> Value>
            auto border_color(this Self&& self, Value value) -> Self {
                return typed_styles::_colored(std::forward<Self>(self), "borderColor", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::absolute_length> Value>
            auto border(this Self&& self, Value value) -> Self {
                return typed_styles::_numbered<nsh::absolute_length>(std::forward<Self>(self), "borderWidth",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::absolute_length> Value>
            auto rounded(this Self&& self, Value value) -> Self {
                return typed_styles::_numbered<nsh::absolute_length>(std::forward<Self>(self), "borderRadius",
                                                                     std::move(value));
            }

            template <typename Self, nsh::reactive<float> Value>
            auto opacity(this Self&& self, Value value) -> Self {
                return typed_styles::_numbered<float>(std::forward<Self>(self), "opacity", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::definite_length> Value>
            auto text_size(this Self&& self, Value value) -> Self {
                return typed_styles::_measured<nsh::definite_length>(std::forward<Self>(self), "fontSize",
                                                                     std::move(value));
            }

            template <typename Self, std::convertible_to<nsh::filter>... Filters>
            auto filter(this Self&& self, Filters... filters) -> Self {
                return typed_styles::_filtered(std::forward<Self>(self), "filter",
                                               std::array<nsh::filter, sizeof...(Filters)>{filters...});
            }

            template <typename Self, nsh::yields<std::vector<nsh::filter>> Value>
            auto filter(this Self&& self, Value value) -> Self {
                return typed_styles::_filtered(std::forward<Self>(self), "filter", std::move(value));
            }

            template <typename Self, std::convertible_to<nsh::filter>... Filters>
            auto backdrop_filter(this Self&& self, Filters... filters) -> Self {
                return typed_styles::_filtered(std::forward<Self>(self), "backdropFilter",
                                               std::array<nsh::filter, sizeof...(Filters)>{filters...});
            }

            template <typename Self, nsh::yields<std::vector<nsh::filter>> Value>
            auto backdrop_filter(this Self&& self, Value value) -> Self {
                return typed_styles::_filtered(std::forward<Self>(self), "backdropFilter", std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::blend_mode> Value>
            auto mix_blend_mode(this Self&& self, Value value) -> Self {
                return typed_styles::_named<nsh::blend_mode>(std::forward<Self>(self), "mixBlendMode",
                                                             std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::glass_effect> Value>
            auto glass_effect(this Self&& self, Value value) -> Self {
                return typed_styles::_named<nsh::glass_effect>(std::forward<Self>(self), "glassEffect",
                                                               std::move(value));
            }

            template <typename Self, nsh::reactive<nsh::color> Value>
            auto glass_tint_color(this Self&& self, Value value) -> Self {
                return typed_styles::_colored(std::forward<Self>(self), "glassTintColor", std::move(value));
            }
        };
    } // namespace detail
} // namespace rei::nsh

template <> struct std::formatter<rei::nsh::blend_mode> : rei::core::detail::enum_formatter {};
template <> struct std::formatter<rei::nsh::glass_effect> : rei::core::detail::enum_formatter {};
