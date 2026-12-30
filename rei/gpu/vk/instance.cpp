#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/detail/features.hpp"
#include "rei/gpu/vk/detail/loader.hpp"
#include "rei/gpu/vk/detail/state.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/instance.hpp"
#include "rei/log/console.hpp"
#include "rei/log/record.hpp"

namespace rei::gpu::vk {
    namespace {
        constexpr std::string_view validation_layer{"VK_LAYER_KHRONOS_validation"};
        constexpr std::string_view debug_utils{VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
        constexpr std::string_view layer_settings{VK_EXT_LAYER_SETTINGS_EXTENSION_NAME};
        constexpr std::string_view surfaces{VK_KHR_SURFACE_EXTENSION_NAME};
        constexpr std::string_view headless_surfaces{VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};

        constexpr std::string_view hidden_setting{"syncval_load_op_after_store_op_validation"};
        constexpr auto synchronization_settings = std::to_array<std::string_view>({
            "validate_sync",
            "syncval_shader_accesses_heuristic",
            hidden_setting,
        });

        constexpr auto message_levels = std::to_array<log::level>({
            log::level::trace,
            log::level::debug,
            log::level::info,
            log::level::warning,
            log::level::error,
        });

        VKAPI_ATTR auto VKAPI_CALL forward_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                   [[maybe_unused]] VkDebugUtilsMessageTypeFlagsEXT types,
                                                   const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                   void* user) -> VkBool32 {
            auto converted = vk::severity::verbose;
            if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
                converted = vk::severity::error;
            } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
                converted = vk::severity::warning;
            } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
                converted = vk::severity::info;
            }

            const auto message = vk::message{
                .severity = converted,
                .id = data->pMessageIdName != nullptr ? data->pMessageIdName : "",
                .text = data->pMessage,
            };
            if (message.id == "VALIDATION-SETTINGS" && message.text.contains(hidden_setting) &&
                message.text.contains("not recognized")) {
                return VK_FALSE;
            }

            const auto& on_message = *static_cast<const std::function<void(const vk::message&)>*>(user);
            on_message(message);

            return VK_FALSE;
        }
    } // namespace

    auto physical_device::supports(vk::feature feature) const noexcept -> bool {
        return std::ranges::contains(features, feature);
    }

    instance::state::~state() {
        if (handle == VK_NULL_HANDLE) {
            return;
        }

        if (messenger != VK_NULL_HANDLE) {
            table.vkDestroyDebugUtilsMessengerEXT(handle, messenger, nullptr);
        }
        table.vkDestroyInstance(handle, nullptr);
    }

    instance::instance(std::shared_ptr<instance::state> state) noexcept : m_state(std::move(state)) {}

    auto instance::make(const vk::instance_options& options) -> std::expected<vk::instance, rei::error> {
        static const auto loaded = volk::volkInitialize() == VK_SUCCESS;
        if (!loaded) {
            return std::unexpected(rei::error{
                vk::error_code::loader_not_found,
                "the Vulkan loader library was not found",
            });
        }

        const auto optional = options.validation == vk::validation::available;
        auto validation = optional ? vk::validation::full : options.validation;

        auto available = detail::enumerate<VkExtensionProperties>(
            "vkEnumerateInstanceExtensionProperties",
            [](std::uint32_t* count, VkExtensionProperties* items) -> VkResult {
                return volk::vkEnumerateInstanceExtensionProperties(nullptr, count, items);
            });
        if (!available) {
            return std::unexpected(available.error());
        }

        if (validation != vk::validation::none) {
            const auto layers = detail::enumerate<VkLayerProperties>(
                "vkEnumerateInstanceLayerProperties",
                [](std::uint32_t* count, VkLayerProperties* items) -> VkResult {
                    return volk::vkEnumerateInstanceLayerProperties(count, items);
                });
            if (!layers) {
                return std::unexpected(layers.error());
            }
            if (!std::ranges::contains(*layers, validation_layer,
                                       [](const VkLayerProperties& layer) -> std::string_view {
                                           return std::string_view{layer.layerName};
                                       })) {
                if (!optional) {
                    return std::unexpected(rei::error{
                        vk::error_code::missing_layer,
                        std::format("the layer {} is not installed", validation_layer),
                    });
                }

                validation = vk::validation::none;
            }
        }

        if (validation != vk::validation::none) {
            const auto provided = detail::enumerate<VkExtensionProperties>(
                "vkEnumerateInstanceExtensionProperties",
                [](std::uint32_t* count, VkExtensionProperties* items) -> VkResult {
                    return volk::vkEnumerateInstanceExtensionProperties(validation_layer.data(), count,
                                                                        items);
                });
            if (!provided) {
                return std::unexpected(provided.error());
            }

            available->append_range(*provided);
        }

        if (validation == vk::validation::full && !detail::has_extension(*available, layer_settings)) {
            if (!optional) {
                return std::unexpected(rei::error{
                    vk::error_code::missing_extension,
                    std::format("{} is too old for validation::full, it lacks {}", validation_layer,
                                layer_settings),
                });
            }

            validation = vk::validation::core;
        }

        const auto validating = validation != vk::validation::none;
        const auto synchronizing = validation == vk::validation::full;

        auto state = std::make_shared<instance::state>();
        state->validation = validation;
        state->on_message = options.on_message;
        if (!state->on_message) {
            state->on_message = [console = log::console{}](const vk::message& message) -> void {
                const auto text = message.id.empty() ? std::string{message.text}
                                                     : std::format("{}: {}", message.id, message.text);
                std::ignore = console.write({
                    .level = message_levels[std::to_underlying(message.severity)],
                    .logger = "vulkan",
                    .message = text,
                });
            };
        }

        const auto* const variable = std::getenv("REI_GPU_VK_TRACE");
        state->trace = options.trace || (variable != nullptr && std::string_view{variable} == "1");

        for (const auto& name : options.extensions) {
            if (!detail::has_extension(*available, name)) {
                return std::unexpected(rei::error{
                    vk::error_code::missing_extension,
                    std::format("the instance extension {} is not available", name),
                });
            }
            if (!std::ranges::contains(state->extensions, name)) {
                state->extensions.push_back(name);
            }
        }

        const auto debugging = detail::has_extension(*available, debug_utils);
        const auto reporting = debugging && (validating || options.on_message);
        for (const auto name : {debug_utils, surfaces, headless_surfaces}) {
            if (detail::has_extension(*available, name) && !std::ranges::contains(state->extensions, name)) {
                state->extensions.emplace_back(name);
            }
        }
        if (synchronizing && !std::ranges::contains(state->extensions, layer_settings)) {
            state->extensions.emplace_back(layer_settings);
        }

        const auto enabled = VkBool32{VK_TRUE};
        const auto settings = synchronization_settings |
                              std::views::transform([&](std::string_view setting) -> VkLayerSettingEXT {
                                  return {
                                      .pLayerName = validation_layer.data(),
                                      .pSettingName = setting.data(),
                                      .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,
                                      .valueCount = 1,
                                      .pValues = &enabled,
                                  };
                              }) |
                              std::ranges::to<std::vector>();
        const auto layer_configuration = VkLayerSettingsCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
            .settingCount = static_cast<std::uint32_t>(settings.size()),
            .pSettings = settings.data(),
        };

        const auto problems = VkDebugUtilsMessageSeverityFlagsEXT{
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        };
        const auto everything = problems | VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
        auto messenger = VkDebugUtilsMessengerCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .pNext = synchronizing ? &layer_configuration : nullptr,
            .messageSeverity = options.on_message ? everything : problems,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = forward_message,
            .pUserData = &state->on_message,
        };

        const auto application = VkApplicationInfo{
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = options.application.c_str(),
            .pEngineName = "rei",
            .apiVersion = VK_API_VERSION_1_4,
        };
        const auto* const layer_name = validation_layer.data();
        const auto extension_names =
            state->extensions |
            std::views::transform([](const std::string& name) -> const char* { return name.c_str(); }) |
            std::ranges::to<std::vector>();
        const auto info = VkInstanceCreateInfo{
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pNext = reporting ? &messenger : messenger.pNext,
            .pApplicationInfo = &application,
            .enabledLayerCount = validating ? 1U : 0U,
            .ppEnabledLayerNames = &layer_name,
            .enabledExtensionCount = static_cast<std::uint32_t>(extension_names.size()),
            .ppEnabledExtensionNames = extension_names.data(),
        };

        const auto result = volk::vkCreateInstance(&info, nullptr, &state->handle);
        if (result == VK_ERROR_INCOMPATIBLE_DRIVER) {
            return std::unexpected(rei::error{
                vk::error_code::no_suitable_device,
                "no Vulkan driver was found, vkCreateInstance returned VK_ERROR_INCOMPATIBLE_DRIVER",
            });
        }
        if (result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateInstance"));
        }

        detail::load(state->table, state->handle);

        if (reporting) {
            messenger.pNext = nullptr;
            const auto created = state->table.vkCreateDebugUtilsMessengerEXT(state->handle, &messenger,
                                                                             nullptr, &state->messenger);
            if (created != VK_SUCCESS) {
                return std::unexpected(detail::vulkan_error(created, "vkCreateDebugUtilsMessengerEXT"));
            }
        }

        const auto handles = detail::enumerate<VkPhysicalDevice>(
            "vkEnumeratePhysicalDevices", [&](std::uint32_t* count, VkPhysicalDevice* items) -> VkResult {
                return state->table.vkEnumeratePhysicalDevices(state->handle, count, items);
            });
        if (!handles) {
            return std::unexpected(handles.error());
        }

        const auto every_feature = std::views::iota(0uz, detail::feature_table.size()) |
                                   std::views::transform([](std::size_t index) -> vk::feature {
                                       return static_cast<vk::feature>(index);
                                   }) |
                                   std::ranges::to<std::vector>();
        state->physical_devices =
            *handles | std::views::transform([&](VkPhysicalDevice handle) -> vk::physical_device {
                auto properties = VkPhysicalDeviceProperties{};
                state->table.vkGetPhysicalDeviceProperties(handle, &properties);

                auto memory = VkPhysicalDeviceMemoryProperties{};
                state->table.vkGetPhysicalDeviceMemoryProperties(handle, &memory);
                auto memory_size = std::uint64_t{};
                for (const auto& heap : std::span{memory.memoryHeaps}.first(memory.memoryHeapCount)) {
                    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                        memory_size = std::max(memory_size, heap.size);
                    }
                }

                const auto extensions =
                    detail::enumerate<VkExtensionProperties>(
                        "vkEnumerateDeviceExtensionProperties",
                        [&](std::uint32_t* count, VkExtensionProperties* items) -> VkResult {
                            return state->table.vkEnumerateDeviceExtensionProperties(handle, nullptr, count,
                                                                                     items);
                        })
                        .value_or(std::vector<VkExtensionProperties>{});

                return {
                    .name = properties.deviceName,
                    .type = static_cast<vk::device_type>(properties.deviceType),
                    .handle = handle,
                    .api_version = properties.apiVersion,
                    .memory_size = memory_size,
                    .features = detail::supported_features(
                        state->table, handle, {.instance = state->extensions, .device = extensions},
                        every_feature),
                };
            }) |
            std::ranges::to<std::vector>();

        return vk::instance{std::move(state)};
    }

    auto instance::physical_devices() const -> std::vector<vk::physical_device> {
        return m_state->physical_devices;
    }

    auto instance::handle() const noexcept -> VkInstance {
        return m_state->handle;
    }

    auto instance::raw() const noexcept -> const volk::VolkInstanceTable& {
        return m_state->table;
    }

    surface::state::state(vk::instance instance, VkSurfaceKHR handle,
                          std::shared_ptr<const void> owner) noexcept
        : instance(std::move(instance)), handle(handle), owner(std::move(owner)) {}

    surface::state::~state() {
        instance.raw().vkDestroySurfaceKHR(instance.handle(), handle, nullptr);
    }

    surface::surface(std::shared_ptr<surface::state> state) noexcept : m_state(std::move(state)) {}

    auto surface::adopt(const vk::instance& instance, VkSurfaceKHR handle, std::shared_ptr<const void> owner)
        -> vk::surface {
        return vk::surface{std::make_shared<surface::state>(instance, handle, std::move(owner))};
    }

    auto surface::headless(const vk::instance& instance) -> std::expected<vk::surface, rei::error> {
        if (!std::ranges::contains(instance.m_state->extensions, headless_surfaces)) {
            return std::unexpected(rei::error{
                vk::error_code::missing_extension,
                std::format("a headless surface needs the instance extension {}, and no driver here has it",
                            headless_surfaces),
            });
        }

        const auto info = VkHeadlessSurfaceCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
        };
        VkSurfaceKHR handle{};
        if (const auto result =
                instance.raw().vkCreateHeadlessSurfaceEXT(instance.handle(), &info, nullptr, &handle);
            result != VK_SUCCESS) {
            return std::unexpected(detail::vulkan_error(result, "vkCreateHeadlessSurfaceEXT"));
        }

        return surface::adopt(instance, handle);
    }

    auto surface::handle() const noexcept -> VkSurfaceKHR {
        return m_state->handle;
    }
} // namespace rei::gpu::vk
