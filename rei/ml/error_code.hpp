#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::ml {
    enum class error_code {
        invalid_argument = 1,
        shape_mismatch,
        duplicate_name,
        unsupported_conversion,
        too_large,
        no_kernel,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.ml"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<ml::error_code>(code)) {
                case error_code::invalid_argument:
                    return "invalid argument";
                case error_code::shape_mismatch:
                    return "bytes, shape or element type don't match";
                case error_code::duplicate_name:
                    return "a tensor of this name exists";
                case error_code::unsupported_conversion:
                    return "no conversion between these element types";
                case error_code::too_large:
                    return "tensor exceeds a limit";
                case error_code::no_kernel:
                    return "no kernel computes this with this element type";
                }

                return "unknown ml error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (static_cast<ml::error_code>(code)) {
                case error_code::invalid_argument:
                case error_code::shape_mismatch:
                case error_code::duplicate_name:
                    return std::make_error_condition(std::errc::invalid_argument);
                case error_code::unsupported_conversion:
                case error_code::no_kernel:
                    return std::make_error_condition(std::errc::not_supported);
                case error_code::too_large:
                    return std::make_error_condition(std::errc::value_too_large);
                }

                return {code, *this};
            }
        };
    } // namespace detail

    inline auto make_error_code(ml::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::ml

namespace std {
    template <> class is_error_code_enum<rei::ml::error_code> : public true_type {};
} // namespace std
