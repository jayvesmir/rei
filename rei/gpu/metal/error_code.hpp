#pragma once

#include <string>
#include <system_error>
#include <type_traits>

namespace rei::gpu::metal {
    enum class error_code {
        no_suitable_device = 1,
        invalid_argument,
        out_of_memory,
        device_lost,
        timed_out,
        driver_error,
        compiler_not_found,
        compile_failed,
    };

    namespace detail {
        class error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.gpu.metal"; }

            [[nodiscard]] auto message(int code) const -> std::string override {
                switch (static_cast<metal::error_code>(code)) {
                case metal::error_code::no_suitable_device:
                    return "no suitable device";
                case metal::error_code::invalid_argument:
                    return "invalid argument";
                case metal::error_code::out_of_memory:
                    return "out of memory";
                case metal::error_code::device_lost:
                    return "device lost";
                case metal::error_code::timed_out:
                    return "timed out";
                case metal::error_code::driver_error:
                    return "driver error";
                case metal::error_code::compiler_not_found:
                    return "Slang compiler not found";
                case metal::error_code::compile_failed:
                    return "shader failed to compile";
                }

                return "unknown Metal error";
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (static_cast<metal::error_code>(code)) {
                case metal::error_code::invalid_argument:
                    return std::make_error_condition(std::errc::invalid_argument);
                case metal::error_code::out_of_memory:
                    return std::make_error_condition(std::errc::not_enough_memory);
                case metal::error_code::timed_out:
                    return std::make_error_condition(std::errc::timed_out);
                default:
                    return {code, *this};
                }
            }
        };
    } // namespace detail

    inline auto make_error_code(metal::error_code code) noexcept -> std::error_code {
        static const detail::error_category category;
        return {static_cast<int>(code), category};
    }
} // namespace rei::gpu::metal

namespace std {
    template <> class is_error_code_enum<rei::gpu::metal::error_code> : public true_type {};
} // namespace std
