#pragma once

#include <chrono>
#include <concepts>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <span>
#include <system_error>
#include <type_traits>
#include <utility>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/error_code.hpp"
#include "rei/nsh/signal.hpp"
#include "rei/nsh/styled.hpp"

namespace rei::nsh {
    class easing;
    class animated_node;
    class animated_value;

    using extrapolate = rei_nsh_extrapolate;
    using transform_kind = rei_nsh_transform_kind;

    namespace detail {
        constexpr auto curve_of(const nsh::easing& given) -> rei_nsh_easing;

        class animated_bindings;
    } // namespace detail

    class easing {
      private:
        rei_nsh_easing m_curve;

        constexpr explicit easing(rei_nsh_easing curve) : m_curve(curve) {}

        friend constexpr auto detail::curve_of(const nsh::easing& given) -> rei_nsh_easing;

      public:
        static const nsh::easing linear;
        static const nsh::easing ease_in;
        static const nsh::easing ease_out;
        static const nsh::easing ease_in_out;
        static const nsh::easing ease;

        [[nodiscard]] static constexpr auto bezier(float first_x, float first_y, float second_x,
                                                   float second_y) -> nsh::easing {
            return nsh::easing{rei_nsh_easing{
                .kind = rei_nsh_easing_kind::bezier,
                .x1 = first_x,
                .y1 = first_y,
                .x2 = second_x,
                .y2 = second_y,
            }};
        }
    };

    inline constexpr nsh::easing easing::linear{rei_nsh_easing{
        .kind = rei_nsh_easing_kind::linear,
        .x1 = 0.0F,
        .y1 = 0.0F,
        .x2 = 1.0F,
        .y2 = 1.0F,
    }};

    inline constexpr nsh::easing easing::ease_in{rei_nsh_easing{
        .kind = rei_nsh_easing_kind::ease_in,
        .x1 = 0.42F,
        .y1 = 0.0F,
        .x2 = 1.0F,
        .y2 = 1.0F,
    }};

    inline constexpr nsh::easing easing::ease_out{rei_nsh_easing{
        .kind = rei_nsh_easing_kind::ease_out,
        .x1 = 0.0F,
        .y1 = 0.0F,
        .x2 = 0.58F,
        .y2 = 1.0F,
    }};

    inline constexpr nsh::easing easing::ease_in_out{rei_nsh_easing{
        .kind = rei_nsh_easing_kind::ease_in_out,
        .x1 = 0.42F,
        .y1 = 0.0F,
        .x2 = 0.58F,
        .y2 = 1.0F,
    }};

    inline constexpr nsh::easing easing::ease = nsh::easing::bezier(0.25F, 0.1F, 0.25F, 1.0F);

    constexpr auto detail::curve_of(const nsh::easing& given) -> rei_nsh_easing {
        return given.m_curve;
    }

    struct timing {
        std::chrono::milliseconds duration = std::chrono::milliseconds{300};
        nsh::easing easing = nsh::easing::ease_in_out;
        std::chrono::milliseconds delay = std::chrono::milliseconds{0};
    };

    struct spring {
        float stiffness = 170.0F;
        float damping = 26.0F;
        float mass = 1.0F;
        std::optional<float> velocity = std::nullopt;
    };

    struct interpolation {
        nsh::extrapolate extrapolate_left = nsh::extrapolate::clamp;
        nsh::extrapolate extrapolate_right = nsh::extrapolate::clamp;
        nsh::easing easing = nsh::easing::linear;
    };

    namespace detail {
        template <typename Callback, typename Arg>
        concept receives =
            std::invocable<Callback&, Arg> &&
            (std::is_void_v<std::invoke_result_t<Callback&, Arg>> ||
             std::convertible_to<std::invoke_result_t<Callback&, Arg>, std::expected<void, rei::error>>);

        inline auto handle_of(const detail::node& kept) -> std::expected<rei_nsh_node, rei::error> {
            if (!kept) {
                return std::unexpected(rei::error{kept.error(), "when it was made"});
            }

            return *kept;
        }

        template <typename Arg, typename Callback> auto receiving(Callback callback) -> rei_nsh_fn {
            return detail::closure(
                [callback = std::move(callback)](void* arg) mutable -> std::expected<void, rei::error> {
                    return detail::attempt(callback, *static_cast<const Arg*>(arg));
                });
        }

        inline auto floats(std::span<const float> given) -> rei_nsh_floats {
            return rei_nsh_floats{.data = given.data(), .size = given.size()};
        }

        inline auto timing_of(const nsh::timing& how) -> std::expected<rei_nsh_timing, rei::error> {
            if (how.duration < std::chrono::milliseconds::zero()) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  "a timing's duration is not negative"});
            }
            if (how.delay < std::chrono::milliseconds::zero()) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                                  "a timing's delay is not negative"});
            }

            return rei_nsh_timing{
                .duration_ms = how.duration.count(),
                .easing = detail::curve_of(how.easing),
                .delay_ms = how.delay.count(),
            };
        }

        inline auto spring_of(const nsh::spring& how) -> rei_nsh_spring {
            return rei_nsh_spring{
                .stiffness = how.stiffness,
                .damping = how.damping,
                .mass = how.mass,
                .velocity_kind = how.velocity ? rei_nsh_option_kind::given : rei_nsh_option_kind::absent,
                .velocity = how.velocity.value_or(0.0F),
            };
        }

        inline auto no_end() -> rei_nsh_ended {
            return rei_nsh_ended{.kind = rei_nsh_option_kind::absent, .listener = {}};
        }

        template <typename End> auto end_with(End on_end) -> rei_nsh_ended {
            return rei_nsh_ended{
                .kind = rei_nsh_option_kind::given,
                .listener = detail::receiving<bool>(std::move(on_end)),
            };
        }
    } // namespace detail

    class animated_node {
      private:
        detail::node m_node;

        friend class nsh::animated_value;
        friend class detail::animated_bindings;

        explicit animated_node(detail::node made) : m_node(made) {}

      public:
        [[nodiscard]] auto interpolate(std::span<const float> input, std::span<const float> output,
                                       const nsh::interpolation& how = {}) const -> nsh::animated_node {
            if (!m_node) {
                return nsh::animated_node{m_node};
            }

            auto crossing = rei_nsh_interpolation{
                .extrapolate_left = how.extrapolate_left,
                .extrapolate_right = how.extrapolate_right,
                .easing = detail::curve_of(how.easing),
            };
            return nsh::animated_node{detail::make_node(rei_nsh_interpolate, *m_node, detail::floats(input),
                                                        detail::floats(output), crossing)};
        }

        [[nodiscard]] auto interpolate(std::initializer_list<float> input,
                                       std::initializer_list<float> output,
                                       const nsh::interpolation& how = {}) const -> nsh::animated_node {
            return interpolate(std::span{input}, std::span{output}, how);
        }
    };

    class animated_value : public nsh::animated_node {
      private:
      public:
        explicit animated_value(float value)
            : nsh::animated_node(detail::make_node(rei_nsh_animated_value, value)) {}

        [[nodiscard]] auto set(float value) const -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                    return detail::call(rei_nsh_animated_set, kept, value);
                });
        }

        [[nodiscard]] auto stop() const -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [](rei_nsh_node kept) -> std::expected<void, rei::error> {
                    return detail::call(rei_nsh_animated_stop, kept);
                });
        }

        [[nodiscard]] auto timing(float target, const nsh::timing& how = {}) const
            -> std::expected<void, rei::error> {
            return detail::timing_of(how).and_then(
                [&](rei_nsh_timing crossing) -> std::expected<void, rei::error> {
                    return detail::handle_of(m_node).and_then(
                        [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_animated_timing, kept, target, crossing,
                                                detail::no_end());
                        });
                });
        }

        template <detail::receives<bool> End>
        [[nodiscard]] auto timing(float target, const nsh::timing& how, End on_end) const
            -> std::expected<void, rei::error> {
            return detail::timing_of(how).and_then(
                [&](rei_nsh_timing crossing) -> std::expected<void, rei::error> {
                    return detail::handle_of(m_node).and_then(
                        [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_animated_timing, kept, target, crossing,
                                                detail::end_with(std::move(on_end)));
                        });
                });
        }

        [[nodiscard]] auto spring(float target, const nsh::spring& how = {}) const
            -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                    return detail::call(rei_nsh_animated_spring, kept, target, detail::spring_of(how),
                                        detail::no_end());
                });
        }

        template <detail::receives<bool> End>
        [[nodiscard]] auto spring(float target, const nsh::spring& how, End on_end) const
            -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                    return detail::call(rei_nsh_animated_spring, kept, target, detail::spring_of(how),
                                        detail::end_with(std::move(on_end)));
                });
        }

        template <detail::receives<float> Read>
        [[nodiscard]] auto value(Read read) const -> std::expected<void, rei::error> {
            return detail::handle_of(m_node).and_then(
                [&](rei_nsh_node kept) -> std::expected<void, rei::error> {
                    return detail::call(rei_nsh_animated_read, kept,
                                        detail::receiving<float>(std::move(read)));
                });
        }
    };

    namespace detail {
        class animated_bindings : public detail::typed_styles {
          private:
          public:
            template <typename Self>
            auto bind_opacity(this Self&& self, const nsh::animated_node& node) -> Self {
                self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                    return detail::handle_of(node.m_node)
                        .and_then([into](rei_nsh_node kept) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_bind_opacity, into, kept);
                        });
                });

                return std::forward<Self>(self);
            }

            template <typename Self>
            auto bind_transform(this Self&& self, nsh::transform_kind kind, const nsh::animated_node& node)
                -> Self {
                self._apply([&](rei_nsh_element* into) -> std::expected<void, rei::error> {
                    return detail::handle_of(node.m_node)
                        .and_then([into, kind](rei_nsh_node kept) -> std::expected<void, rei::error> {
                            return detail::call(rei_nsh_bind_transform, into, kind, kept);
                        });
                });

                return std::forward<Self>(self);
            }

            template <typename Self>
            auto bind_translate_x(this Self&& self, const nsh::animated_node& node) -> Self {
                return std::forward<Self>(self).bind_transform(nsh::transform_kind::translate_x, node);
            }

            template <typename Self>
            auto bind_translate_y(this Self&& self, const nsh::animated_node& node) -> Self {
                return std::forward<Self>(self).bind_transform(nsh::transform_kind::translate_y, node);
            }

            template <typename Self>
            auto bind_scale(this Self&& self, const nsh::animated_node& node) -> Self {
                return std::forward<Self>(self).bind_transform(nsh::transform_kind::scale, node);
            }

            template <typename Self>
            auto bind_rotate(this Self&& self, const nsh::animated_node& node) -> Self {
                return std::forward<Self>(self).bind_transform(nsh::transform_kind::rotate, node);
            }
        };
    } // namespace detail
} // namespace rei::nsh
