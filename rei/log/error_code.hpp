#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::log {
    enum class error_code {
        bad_pattern = 1,
        message_failed,
        lines_dropped,
        export_refused,
        export_failed,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.log"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<log::error_code>(code)) {
                case error_code::bad_pattern:
                    return "bad pattern";
                case error_code::message_failed:
                    return "the message could not be formatted";
                case error_code::lines_dropped:
                    return "lines dropped";
                case error_code::export_refused:
                    return "export refused";
                case error_code::export_failed:
                    return "export failed";
                }

                return "unknown log error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                if (static_cast<log::error_code>(code) == error_code::bad_pattern) {
                    return std::make_error_condition(std::errc::invalid_argument);
                }

                return {code, *this};
            }
        };
    } // namespace detail

    inline auto make_error_code(log::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::log

namespace std {
    template <> class is_error_code_enum<rei::log::error_code> : public true_type {};
} // namespace std
