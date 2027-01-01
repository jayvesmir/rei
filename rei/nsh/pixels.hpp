#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/detail/formatters.hpp"

namespace rei::nsh {
    class pixels;

    using pixel_size = rei_nsh_pixel_size;

    namespace detail {
        template <typename T> auto put(void* out, const T& value) -> void;

        using pixels_box = std::unique_ptr<rei_nsh_pixels, detail::deleter<rei_nsh_pixels_free>>;
    } // namespace detail

    class pixels {
      private:
        std::shared_ptr<const rei_nsh_pixels> m_made;

        explicit pixels(detail::pixels_box made) : m_made(std::move(made)) {}

        friend auto detail::put<nsh::pixels>(void* out, const nsh::pixels& value) -> void;

      public:
        [[nodiscard]] static auto make(std::uint32_t width, std::uint32_t height, std::vector<std::byte> rgba)
            -> std::expected<nsh::pixels, rei::error> {
            auto count = std::uint64_t{width} * height;
            if (count == 0 || rgba.size() % 4 != 0 || rgba.size() / 4 != count) {
                return std::unexpected(rei::error{
                    std::make_error_code(std::errc::invalid_argument),
                    std::format("{} bytes do not fill a {}x{} RGBA picture", rgba.size(), width, height)});
            }

            auto held = std::make_unique<std::vector<std::byte>>(std::move(rgba));
            auto viewed = std::span{std::as_const(*held)};
            auto bytes = rei_nsh_pixel_bytes{
                .data = viewed.data(),
                .size = viewed.size(),
                .owner = held.release(),
                .drop = [](void* owner) noexcept -> void {
                    std::default_delete<std::vector<std::byte>>{}(
                        static_cast<std::vector<std::byte>*>(owner));
                },
            };
            return detail::make<detail::pixels_box>(rei_nsh_pixels_make, width, height, bytes)
                .transform(
                    [](detail::pixels_box made) -> nsh::pixels { return nsh::pixels{std::move(made)}; });
        }

        auto operator==(const pixels& other) const -> bool = default;
    };

    namespace detail {
        template <> inline auto put<nsh::pixels>(void* out, const nsh::pixels& value) -> void {
            auto& into = *static_cast<rei_nsh_pixels_sink*>(out);
            into.take(into.data, value.m_made.get());
        }
    } // namespace detail
} // namespace rei::nsh
