#include <algorithm>
#include <array>
#include <functional>
#include <iostream>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/gpu/tests/metal_text.hpp"
#include "rei/ml/backend/metal/shaders.hpp"
#include "rei/ml/backend/metal/texts.hpp"
#include "rei/ml/backend/vk/shaders.hpp"

namespace backend = rei::ml::backend;
namespace metal = rei::gpu::metal;

namespace {
    struct feature {
        std::string_view name;
        std::string_view kernel;
    };

    constexpr auto features = std::array{
        feature{
            .name = "bfloat",
            .kernel = "kernel void ask(device bfloat* number [[buffer(0)]]) { *number = bfloat(1.5f); }",
        },
        feature{
            .name = "atomic_float",
            .kernel = "#include <metal_stdlib>\n"
                      "kernel void ask(device metal::atomic_float* sum [[buffer(0)]]) {"
                      "    metal::atomic_fetch_add_explicit(sum, 1.0f, metal::memory_order_relaxed);"
                      "}",
        },
        feature{
            .name = "simdgroup_load",
            .kernel = "#include <metal_stdlib>\n"
                      "kernel void ask(device float* numbers [[buffer(0)]]) {"
                      "    metal::simdgroup_float8x8 factor;"
                      "    metal::simdgroup_load(factor, numbers, 8);"
                      "    metal::simdgroup_store(factor * factor, numbers, 8);"
                      "}",
        },
    };

    TEST(ml_metal_shaders, every_converted_text_stays_right) {
        const auto device = metal::device::make();
        if (!device && device.error().code() == metal::error_code::no_suitable_device) {
            GTEST_SKIP() << device.error();
        }
        ASSERT_TRUE(device) << device.error();

        auto missing = std::vector<std::string_view>{};
        for (const auto& [name, kernel] : features) {
            const auto made = metal::compute_pipeline::make(*device, {.text = std::string{kernel}});
            if (!made) {
                std::cout << "left out, texts with " << name << ": " << made.error().detail() << "\n";
                missing.push_back(name);
            }
        }

        const auto& texts = backend::metal::kernels::texts;
        const auto kernels = texts |
                             std::views::transform([](const metal::shader_text& shader) -> std::string_view {
                                 return shader.name.substr(0, shader.name.find('/'));
                             }) |
                             std::ranges::to<std::set>();

        auto found = 0uz;
        for (const auto kernel : kernels) {
            const auto modules = backend::vk::modules_of(kernel);
            for (auto variant = 0U; variant < modules.size(); variant++) {
                const auto shader = backend::metal::text_of(kernel, variant);
                if (!shader) {
                    continue;
                }

                found++;
                const auto is_left_out = std::ranges::any_of(missing, [&](std::string_view name) -> bool {
                    return shader->get().text.contains(name);
                });
                EXPECT_TRUE(is_left_out || rei::gpu::tests::stays_right(*device, *shader, modules[variant]));
            }
        }
        EXPECT_EQ(found, texts.size());
    }
} // namespace
