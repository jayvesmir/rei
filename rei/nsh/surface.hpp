#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <variant>

#include "rei/nsh/detail/abi.hpp"
#include "rei/nsh/element.hpp"

struct wl_display;
struct wl_surface;
struct xcb_connection_t;
struct HINSTANCE__;
struct HWND__;

namespace rei::nsh {
    using extent = rei_nsh_extent;
    using surface_layer = rei_nsh_surface_layer;

    struct wayland_target {
        wl_display* display;
        wl_surface* surface;
    };

    struct x11_target {
        xcb_connection_t* connection;
        std::uint32_t window;
    };

    struct win32_target {
        HINSTANCE__* instance;
        HWND__* window;
    };

    struct metal_target {
        void* layer;
    };

    using surface_target =
        std::variant<nsh::wayland_target, nsh::x11_target, nsh::win32_target, nsh::metal_target>;

    class native_surface {
      private:
        std::shared_ptr<rei_nsh_surface> m_handle;

      public:
        native_surface([[maybe_unused]] detail::from_handle tag, const rei_nsh_surface* shared)
            : m_handle(rei_nsh_surface_clone(shared), rei_nsh_surface_free) {}

        native_surface(const native_surface& other) = default;
        auto operator=(const native_surface& other) -> native_surface& = default;

        [[nodiscard]] auto extent() const -> nsh::extent { return rei_nsh_surface_extent(m_handle.get()); }

        [[nodiscard]] auto open() const -> bool { return rei_nsh_surface_open(m_handle.get()); }

        [[nodiscard]] auto target() const -> nsh::surface_target {
            const auto given = rei_nsh_surface_target(m_handle.get());
            switch (given.kind) {
            case rei_nsh_target_kind::wayland:
                return nsh::wayland_target{
                    .display = static_cast<wl_display*>(given.display),
                    .surface = static_cast<wl_surface*>(given.surface),
                };
            case rei_nsh_target_kind::x11:
                return nsh::x11_target{
                    .connection = static_cast<xcb_connection_t*>(given.display),
                    .window = given.window,
                };
            case rei_nsh_target_kind::win32:
                return nsh::win32_target{
                    .instance = static_cast<HINSTANCE__*>(given.display),
                    .window = static_cast<HWND__*>(given.surface),
                };
            case rei_nsh_target_kind::metal:
                return nsh::metal_target{.layer = given.surface};
            }

            std::unreachable();
        }
    };

    namespace detail {
        template <> inline auto arrived<nsh::native_surface>(void* event) -> nsh::native_surface {
            return nsh::native_surface{detail::from_handle{},
                                       *static_cast<const rei_nsh_surface* const*>(event)};
        }
    } // namespace detail

    class surface_view : public nsh::element {
      private:
      public:
        template <nsh::listener_of<nsh::native_surface> Listener>
        explicit surface_view(Listener listener, nsh::surface_layer layer = nsh::surface_layer::over_content)
            : nsh::element(detail::make<detail::element_box>(
                  rei_nsh_surface_view, detail::hearing<nsh::native_surface>(std::move(listener)), layer)) {}

        template <typename Self, typename Kid> auto child(this Self&& self, Kid&& kid) -> Self = delete;
    };
} // namespace rei::nsh
