#include <format>
#include <optional>
#include <utility>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/gpu/vk/vocabulary.hpp"

namespace rei::gpu::tests {
    namespace {
        template <typename LeftType, typename RightType>
        concept combinable = requires(LeftType left, RightType right) { left | right; };
    } // namespace

    static_assert(std::to_underlying(vk::format::r8g8b8a8_srgb) == VK_FORMAT_R8G8B8A8_SRGB);
    static_assert(vk::has(vk::image_usage::sampled | vk::image_usage::storage, vk::image_usage::storage));
    static_assert(!vk::has(vk::image_usage::sampled, vk::image_usage::storage));
    static_assert(!combinable<vk::image_usage, vk::buffer_usage>);
    static_assert(!combinable<vk::filter, vk::filter>);

    TEST(vulkan_vocabulary, a_feature_is_found_by_its_name_or_by_the_name_it_was_promoted_from) {
        EXPECT_EQ(vk::to_string(vk::feature::sampler_anisotropy), "sampler_anisotropy");
        EXPECT_EQ(vk::to_string(vk::feature::mesh_shader_ext), "mesh_shader_ext");

        EXPECT_EQ(vk::to_feature("mesh_shader_nv"), vk::feature::mesh_shader_nv);
        EXPECT_EQ(vk::to_feature("timeline_semaphore_khr"), vk::feature::timeline_semaphore);
        EXPECT_EQ(vk::to_feature("mesh_shader"), std::nullopt);
    }

    TEST(vulkan_vocabulary, its_values_can_be_printed) {
        EXPECT_EQ(std::format("{} {} {}", vk::format::r8g8b8a8_srgb, vk::present_mode::fifo_relaxed,
                              vk::feature::sampler_anisotropy),
                  "r8g8b8a8_srgb fifo_relaxed sampler_anisotropy");
        EXPECT_EQ(std::format("{} {} {}", vk::component_type::float32, vk::component_type::bfloat16,
                              static_cast<vk::component_type>(1'000'000'000)),
                  "float32 bfloat16 1000000000");
        EXPECT_EQ(std::format("{} {} {}", vk::image_usage::storage | vk::image_usage::sampled,
                              vk::shader_stage::all, vk::buffer_usage{}),
                  "sampled|storage all 0");
        EXPECT_EQ(std::format("{} {}", vk::extent{.width = 1920, .height = 1080},
                              vk::extent{.width = 64, .height = 32, .depth = 8}),
                  "1920x1080 64x32x8");
    }
} // namespace rei::gpu::tests
