#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::nsh {
    enum class error_code {
        no_backend = 1,
        not_main_thread,
        platform,
        disposed,
        off_engine_thread,
        on_engine_thread,
        closed,
        empty_element,
        invalid_style,
        exception,
        failed,
        step,
        not_allowed,
        network,
        decode,
        not_supported,
        limit_exceeded,
        unavailable,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.nsh"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<nsh::error_code>(code)) {
                case nsh::error_code::no_backend:
                    return "no platform backend in this build";
                case nsh::error_code::not_main_thread:
                    return "not on the main thread";
                case nsh::error_code::platform:
                    return "the platform failed";
                case nsh::error_code::disposed:
                    return "its owner is gone";
                case nsh::error_code::off_engine_thread:
                    return "not on nsh's engine thread";
                case nsh::error_code::on_engine_thread:
                    return "on nsh's engine thread";
                case nsh::error_code::closed:
                    return "closed";
                case nsh::error_code::empty_element:
                    return "empty element";
                case nsh::error_code::invalid_style:
                    return "invalid style";
                case nsh::error_code::exception:
                    return "an exception was thrown";
                case nsh::error_code::failed:
                    return "nsh failed";
                case nsh::error_code::step:
                    return "the step did not happen";
                case nsh::error_code::not_allowed:
                    return "not allowed";
                case nsh::error_code::network:
                    return "the network failed";
                case nsh::error_code::decode:
                    return "the sound cannot be decoded";
                case nsh::error_code::not_supported:
                    return "not supported";
                case nsh::error_code::limit_exceeded:
                    return "limit exceeded";
                case nsh::error_code::unavailable:
                    return "nothing plays sound here";
                }

                return "unknown nsh error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (static_cast<nsh::error_code>(code)) {
                case nsh::error_code::no_backend:
                case nsh::error_code::not_supported:
                    return std::make_error_condition(std::errc::not_supported);
                case nsh::error_code::invalid_style:
                    return std::make_error_condition(std::errc::invalid_argument);
                case nsh::error_code::decode:
                    return std::make_error_condition(std::errc::bad_message);
                case nsh::error_code::limit_exceeded:
                    return std::make_error_condition(std::errc::value_too_large);
                default:
                    return {code, *this};
                }
            }
        };
    } // namespace detail

    inline auto make_error_code(nsh::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::nsh

namespace std {
    template <> class is_error_code_enum<rei::nsh::error_code> : public true_type {};
} // namespace std
