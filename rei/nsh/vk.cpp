#include <concepts>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "volk/volk.h"

using xcb_connection_t = struct xcb_connection_t;
using xcb_window_t = std::uint32_t;
using xcb_visualid_t = std::uint32_t;

#include <vulkan/vulkan_metal.h>
#include <vulkan/vulkan_wayland.h>
#include <vulkan/vulkan_xcb.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/nsh/surface.hpp"
#include "rei/nsh/vk.hpp"

#if defined(_WIN32)
#include <windows.h>

#include <vulkan/vulkan_win32.h>
#endif

namespace rei::nsh::vk {
    namespace {
        auto extension_of(const nsh::surface_target& target) -> std::string_view {
            return std::visit(
                [](const auto& given) -> std::string_view {
                    using kind = std::remove_cvref_t<decltype(given)>;
                    if constexpr (std::same_as<kind, nsh::wayland_target>) {
                        return VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME;
                    } else if constexpr (std::same_as<kind, nsh::x11_target>) {
                        return VK_KHR_XCB_SURFACE_EXTENSION_NAME;
                    } else if constexpr (std::same_as<kind, nsh::win32_target>) {
                        return "VK_KHR_win32_surface";
                    } else {
                        return VK_EXT_METAL_SURFACE_EXTENSION_NAME;
                    }
                },
                target);
        }

        auto created(const gpu::vk::instance& instance, const nsh::wayland_target& target, VkSurfaceKHR& made)
            -> std::expected<VkResult, std::string_view> {
            const auto create = reinterpret_cast<PFN_vkCreateWaylandSurfaceKHR>(
                volk::vkGetInstanceProcAddr(instance.handle(), "vkCreateWaylandSurfaceKHR"));
            if (create == nullptr) {
                return std::unexpected(VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME);
            }

            const auto info = VkWaylandSurfaceCreateInfoKHR{
                .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                .display = target.display,
                .surface = target.surface,
            };
            return create(instance.handle(), &info, nullptr, &made);
        }

        auto created(const gpu::vk::instance& instance, const nsh::x11_target& target, VkSurfaceKHR& made)
            -> std::expected<VkResult, std::string_view> {
            const auto create = reinterpret_cast<PFN_vkCreateXcbSurfaceKHR>(
                volk::vkGetInstanceProcAddr(instance.handle(), "vkCreateXcbSurfaceKHR"));
            if (create == nullptr) {
                return std::unexpected(VK_KHR_XCB_SURFACE_EXTENSION_NAME);
            }

            const auto info = VkXcbSurfaceCreateInfoKHR{
                .sType = VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR,
                .connection = target.connection,
                .window = target.window,
            };
            return create(instance.handle(), &info, nullptr, &made);
        }

        auto created([[maybe_unused]] const gpu::vk::instance& instance, const nsh::win32_target& target,
                     [[maybe_unused]] VkSurfaceKHR& made) -> std::expected<VkResult, std::string_view> {
#if defined(_WIN32)
            const auto create = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
                volk::vkGetInstanceProcAddr(instance.handle(), "vkCreateWin32SurfaceKHR"));
            if (create == nullptr) {
                return std::unexpected(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
            }

            const auto info = VkWin32SurfaceCreateInfoKHR{
                .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                .hinstance = target.instance,
                .hwnd = target.window,
            };
            return create(instance.handle(), &info, nullptr, &made);
#else
            return std::unexpected(vk::extension_of(target));
#endif
        }

        auto created(const gpu::vk::instance& instance, const nsh::metal_target& target, VkSurfaceKHR& made)
            -> std::expected<VkResult, std::string_view> {
            const auto create = reinterpret_cast<PFN_vkCreateMetalSurfaceEXT>(
                volk::vkGetInstanceProcAddr(instance.handle(), "vkCreateMetalSurfaceEXT"));
            if (create == nullptr) {
                return std::unexpected(VK_EXT_METAL_SURFACE_EXTENSION_NAME);
            }

            const auto info = VkMetalSurfaceCreateInfoEXT{
                .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
                .pLayer = target.layer,
            };
            return create(instance.handle(), &info, nullptr, &made);
        }
    } // namespace

    auto instance_extensions(const nsh::native_surface& surface) -> std::vector<std::string> {
        return {std::string{vk::extension_of(surface.target())}};
    }

    auto make_surface(const gpu::vk::instance& instance, const nsh::native_surface& surface)
        -> std::expected<gpu::vk::surface, rei::error> {
        VkSurfaceKHR made{};
        const auto result = std::visit(
            [&](const auto& target) -> std::expected<VkResult, std::string_view> {
                return vk::created(instance, target, made);
            },
            surface.target());
        if (!result) {
            return std::unexpected(rei::error{
                gpu::vk::error_code::missing_extension,
                std::format(
                    "a surface of nsh needs the instance extension {}, and the instance was made without it",
                    result.error()),
            });
        }
        if (*result != VK_SUCCESS) {
            return std::unexpected(rei::error{
                gpu::vk::error_code::driver_error,
                std::format("creating a Vulkan surface for an nsh surface failed with VkResult {}",
                            std::to_underlying(*result)),
            });
        }

        return gpu::vk::surface::adopt(instance, made, std::make_shared<const nsh::native_surface>(surface));
    }
} // namespace rei::nsh::vk
