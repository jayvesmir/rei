#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"

namespace rei::gpu::tests {
    namespace {
#if defined(_WIN32)
        constexpr auto sdk_libraries = std::string_view{"Bin"};
#else
        constexpr auto sdk_libraries = std::string_view{"lib"};
#endif

        constexpr auto scaling = std::string_view{R"(
            module scaling;

            public float scaled(float value) {
                return value * 3.0;
            }
        )"};

        constexpr auto scaled = std::string_view{R"(
            import acme.scaling;

            RWStructuredBuffer<float> numbers;

            [shader("compute")]
            [numthreads(64, 1, 1)]
            void scale(uint3 thread : SV_DispatchThreadID) {
                numbers[thread.x] = scaled(numbers[thread.x]);
            }
        )"};

        auto write(const std::filesystem::path& file, std::string_view text) -> void {
            auto out = std::ofstream{file, std::ios::binary | std::ios::trunc};
            out << text;
        }
    } // namespace

    TEST(vulkan_compiler, imports_are_found_on_the_search_paths) {
        const auto* const sdk = std::getenv("REI_GPU_VK_SDK");
        const auto* const temporary = std::getenv("TEST_TMPDIR");
        ASSERT_NE(sdk, nullptr) << "REI_GPU_VK_SDK should point to the Vulkan SDK";
        ASSERT_NE(temporary, nullptr) << "TEST_TMPDIR should be set by Bazel";

        const auto library = std::filesystem::path{temporary} / "searched" / "library";
        const auto program = std::filesystem::path{temporary} / "searched" / "program" / "scaled.slang";
        std::filesystem::create_directories(library / "acme");
        std::filesystem::create_directories(program.parent_path());
        write(library / "acme" / "scaling.slang", scaling);
        write(program, scaled);

        const auto libraries = std::filesystem::path{sdk} / sdk_libraries;
        const auto searching = vk::shader_compiler{{.library = libraries, .search_paths = {library}}};
        const auto found = searching.load(program);
        ASSERT_TRUE(found) << found.error();
        EXPECT_EQ(found->entry_point(), "scale");

        EXPECT_TRUE(has_error(vk::shader_compiler{libraries}.load(program), vk::error_code::compile_failed,
                              "scaling.slang"));
    }
} // namespace rei::gpu::tests
