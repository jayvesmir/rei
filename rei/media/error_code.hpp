#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::media {
    enum class error_code {
        unknown_format = 1,
        invalid_data,
        truncated,
        not_supported,
        limit_exceeded,
        invalid_argument,
        no_device,
        device_failed,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.media"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<media::error_code>(code)) {
                case media::error_code::unknown_format:
                    return "unknown format";
                case media::error_code::invalid_data:
                    return "invalid data";
                case media::error_code::truncated:
                    return "data ends early";
                case media::error_code::not_supported:
                    return "not supported";
                case media::error_code::limit_exceeded:
                    return "limit exceeded";
                case media::error_code::invalid_argument:
                    return "invalid argument";
                case media::error_code::no_device:
                    return "no sound output";
                case media::error_code::device_failed:
                    return "the sound output failed";
                }

                return "unknown media error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (static_cast<media::error_code>(code)) {
                case media::error_code::unknown_format:
                case media::error_code::invalid_data:
                case media::error_code::truncated:
                    return std::make_error_condition(std::errc::bad_message);
                case media::error_code::limit_exceeded:
                    return std::make_error_condition(std::errc::value_too_large);
                case media::error_code::not_supported:
                    return std::make_error_condition(std::errc::not_supported);
                case media::error_code::invalid_argument:
                    return std::make_error_condition(std::errc::invalid_argument);
                default:
                    return {code, *this};
                }
            }
        };
    } // namespace detail

    inline auto make_error_code(media::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::media

namespace std {
    template <> class is_error_code_enum<rei::media::error_code> : public true_type {};
} // namespace std
