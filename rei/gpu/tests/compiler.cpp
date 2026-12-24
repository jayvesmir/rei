#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/tests/shaders/doubling.hpp"
#include "rei/gpu/tests/shaders/surface.hpp"
#include "rei/gpu/tests/support.hpp"

namespace rei::gpu::tests {
    namespace {
#if defined(_WIN32)
        constexpr auto sdk_libraries = std::string_view{"Bin"};
#else
        constexpr auto sdk_libraries = std::string_view{"lib"};
#endif

        auto sdk_compiler() -> vk::shader_compiler {
            const auto* const sdk = std::getenv("REI_GPU_VK_SDK");
            EXPECT_NE(sdk, nullptr) << "REI_GPU_VK_SDK should point to the Vulkan SDK";

            return vk::shader_compiler{std::filesystem::path{sdk != nullptr ? sdk : ""} / sdk_libraries};
        }

        auto source(std::string_view name) -> std::filesystem::path {
            const auto* const anchor = std::getenv("REI_GPU_VK_SLANG_SOURCES");
            EXPECT_NE(anchor, nullptr) << "REI_GPU_VK_SLANG_SOURCES should point to a test shader";

            return std::filesystem::path{anchor != nullptr ? anchor : ""}.parent_path() / name;
        }

        auto write(const std::filesystem::path& file, std::string_view text) -> void {
            auto out = std::ofstream{file, std::ios::binary | std::ios::trunc};
            out << text;
        }

        constexpr auto common = std::string_view{R"(
            module common;

            public float scaled(float value) {
                return value * 3.0;
            }
        )"};

        constexpr auto tripling = std::string_view{R"(
            import common;

            RWStructuredBuffer<float> numbers;

            [shader("compute")]
            [numthreads(64, 1, 1)]
            void triple(uint3 thread : SV_DispatchThreadID) {
                numbers[thread.x] = scaled(numbers[thread.x]);
            }
        )"};
    } // namespace

    TEST(vulkan_compiler, slang_compiled_at_run_time_is_what_the_build_compiled) {
        const auto compiler = sdk_compiler();

        const auto version = compiler.version();
        ASSERT_TRUE(version) << version.error();
        EXPECT_EQ(*version, "2026.23.1");

        const auto surface = compiler.compile(source("surface.slang"));
        ASSERT_TRUE(surface) << surface.error();
        EXPECT_TRUE(std::ranges::equal(*surface, shaders::surface::spirv));

        const auto doubling = compiler.compile(source("doubling.slang"));
        ASSERT_TRUE(doubling) << doubling.error();
        EXPECT_TRUE(std::ranges::equal(*doubling, shaders::doubling::spirv));

        const auto loaded = compiler.load(source("doubling.slang"));
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_EQ(loaded->stage(), vk::shader_stage::compute);
        EXPECT_EQ(loaded->local_size().width, 64U);
    }

    TEST(vulkan_compiler, entry_points_are_picked_by_name_and_a_missing_one_lists_the_others) {
        const auto compiler = sdk_compiler();
        const auto file = source("surface.slang");

        const auto pair = compiler.load(file, "vertex", "fragment");
        ASSERT_TRUE(pair) << pair.error();
        const auto& [vertex, fragment] = *pair;
        EXPECT_EQ(vertex.stage(), vk::shader_stage::vertex);
        EXPECT_EQ(fragment.stage(), vk::shader_stage::fragment);

        const auto all = compiler.load_all(file);
        ASSERT_TRUE(all) << all.error();
        ASSERT_EQ(all->size(), 2U);
        EXPECT_EQ((*all)[0].entry_point(), "vertex");
        EXPECT_EQ((*all)[1].entry_point(), "fragment");

        const auto alone = compiler.compile(file, "fragment");
        ASSERT_TRUE(alone) << alone.error();
        EXPECT_LT(alone->size(), shaders::surface::spirv.size());

        EXPECT_TRUE(has_error(compiler.load(file), vk::error_code::invalid_argument,
                              "surface.slang: the module has 2 entry points (vertex, fragment), name one"));
        EXPECT_TRUE(
            has_error(compiler.load(file, "vertex", "geometry"), vk::error_code::invalid_argument,
                      "surface.slang: the module has no entry point 'geometry', it has vertex, fragment"));
    }

    TEST(vulkan_compiler, an_edited_import_is_read_again_and_a_failure_carries_slangs_diagnostics) {
        const auto* const temporary = std::getenv("TEST_TMPDIR");
        ASSERT_NE(temporary, nullptr) << "TEST_TMPDIR should be set by Bazel";
        const auto directory = std::filesystem::path{temporary} / "reloaded";
        std::filesystem::create_directories(directory);
        write(directory / "common.slang", common);
        write(directory / "tripling.slang", tripling);

        const auto compiler = sdk_compiler();
        const auto first = compiler.load(directory / "tripling.slang");
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(first->entry_point(), "triple");

        write(directory / "common.slang",
              "module common;\npublic float scaled(float value) { return missing; }\n");
        const auto broken = compiler.load(directory / "tripling.slang");
        EXPECT_TRUE(has_error(broken, vk::error_code::compile_failed, "undefined identifier"));
        EXPECT_TRUE(has_error(broken, vk::error_code::compile_failed, "common.slang:2:"));

        write(directory / "common.slang", common);
        EXPECT_TRUE(compiler.load(directory / "tripling.slang"));

        EXPECT_TRUE(has_error(compiler.load(std::as_bytes(std::span{std::string_view{"float4 nothing("}})),
                              vk::error_code::compile_failed, "error"));
    }

    TEST(vulkan_compiler, spirv_needs_no_slang_and_data_that_is_neither_is_refused) {
        constexpr auto junk = std::array{1, 0, 2};
        const auto missing = vk::shader_compiler{"/nowhere/libslang-compiler.so"};
        const auto spirv = std::as_bytes(std::span{shaders::doubling::spirv});

        const auto passed = missing.load(spirv);
        ASSERT_TRUE(passed) << passed.error();
        EXPECT_EQ(passed->entry_point(), "main");
        const auto words = missing.compile(spirv);
        ASSERT_TRUE(words) << words.error();
        EXPECT_TRUE(std::ranges::equal(*words, shaders::doubling::spirv));

        EXPECT_TRUE(has_error(missing.load(source("doubling.slang")), vk::error_code::compiler_not_found,
                              "doubling.slang: Slang couldn't be loaded: "));
        EXPECT_TRUE(has_error(missing.load(source("doubling.slang")), vk::error_code::compiler_not_found,
                              "libslang-compiler.so"));
        EXPECT_TRUE(has_error(missing.version(), vk::error_code::compiler_not_found, "libslang-compiler.so"));
        EXPECT_TRUE(has_error(missing.load(std::as_bytes(std::span{junk})), vk::error_code::invalid_spirv,
                              "neither SPIR-V nor Slang source"));
        EXPECT_TRUE(has_error(vk::shader::load(source("doubling.slang")), vk::error_code::invalid_spirv,
                              "doubling.slang is Slang source, load it through a vk::shader_compiler"));

        const auto folder = vk::shader::load(source("doubling.slang").parent_path());
        ASSERT_FALSE(folder);
        EXPECT_EQ(folder.error().code(), std::errc::is_a_directory);
    }

    TEST(vulkan_compiler, copies_of_a_compiler_share_it_across_threads) {
        const auto compiler = sdk_compiler();
        auto results = std::vector<std::vector<std::expected<std::vector<std::uint32_t>, rei::error>>>(8);
        {
            auto threads = std::vector<std::jthread>{};
            for (auto& compiled : results) {
                threads.emplace_back([&compiled, copy = compiler] -> void {
                    for (auto i = 0; i < 4; i++) {
                        compiled.push_back(copy.compile(source("surface.slang")));
                    }
                });
            }
        }

        for (const auto& result : results | std::views::join) {
            ASSERT_TRUE(result) << result.error();
            EXPECT_TRUE(std::ranges::equal(*result, shaders::surface::spirv));
        }
    }
} // namespace rei::gpu::tests
