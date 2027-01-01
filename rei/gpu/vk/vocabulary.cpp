#include <string>
#include <string_view>

#include "magic_enum/magic_enum_flags.hpp"

#include "rei/core/detail/enum_text.hpp"
#include "rei/gpu/vk/detail/formats.hpp"
#include "rei/gpu/vk/vocabulary.hpp"

namespace rei::gpu::vk {
    template <typename EnumType>
        requires vk::is_flags<EnumType>
    auto to_string(EnumType flags) -> std::string {
        if constexpr (requires { EnumType::all; }) {
            if (flags == EnumType::all) {
                return "all";
            }
        }

        const auto names = magic_enum::enum_flags_name(flags);
        return names.empty() ? std::to_string(std::to_underlying(flags)) : names;
    }

    auto to_string(vk::component_type type) -> std::string {
        switch (type) {
        case component_type::bfloat16:
            return "bfloat16";
        case component_type::sint8_packed:
            return "sint8_packed";
        case component_type::uint8_packed:
            return "uint8_packed";
        case component_type::float8_e4m3:
            return "float8_e4m3";
        case component_type::float8_e5m2:
            return "float8_e5m2";
        default:
            return core::detail::enum_text(type);
        }
    }

    auto to_string(vk::format format) noexcept -> std::string_view {
        return detail::info_of(format).name;
    }
} // namespace rei::gpu::vk

template auto rei::gpu::vk::to_string(rei::gpu::vk::buffer_usage flags) -> std::string;
template auto rei::gpu::vk::to_string(rei::gpu::vk::image_usage flags) -> std::string;
template auto rei::gpu::vk::to_string(rei::gpu::vk::shader_stage flags) -> std::string;

template auto rei::core::detail::enum_text(rei::gpu::vk::descriptor_type value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::present_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::load_op value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::store_op value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::index_type value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::topology value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::polygon_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::cull_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::front_face value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::compare_op value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::blend_factor value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::blend_op value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::filter value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::address_mode value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::device_type value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::access value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::scope value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::host_access value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::severity value) -> std::string;
template auto rei::core::detail::enum_text(rei::gpu::vk::validation value) -> std::string;
