#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::crypto {
    enum class error_code {
        corrupt_data = 1,
        truncated_data,
        output_too_large,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.crypto"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<crypto::error_code>(code)) {
                case error_code::corrupt_data:
                    return "data that isn't valid in its format";
                case error_code::truncated_data:
                    return "data that ends inside a stream";
                case error_code::output_too_large:
                    return "output larger than allowed";
                }

                return "unknown crypto error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (static_cast<crypto::error_code>(code)) {
                case error_code::corrupt_data:
                case error_code::truncated_data:
                    return std::make_error_condition(std::errc::bad_message);
                case error_code::output_too_large:
                    return std::make_error_condition(std::errc::value_too_large);
                }

                return {code, *this};
            }
        };
    } // namespace detail

    inline auto make_error_code(crypto::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::crypto

namespace std {
    template <> class is_error_code_enum<rei::crypto::error_code> : public true_type {};
} // namespace std
