#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/gpu/tests/metal_text.hpp"

namespace rei::gpu::tests {
    namespace {
        constexpr auto common = std::string_view{R"(
            module common;

            public float summed(float value) {
                float sum = 0.0f;
                [unroll]
                for (uint i = 0u; i < 4u; i++) {
                    sum += value * float(i);
                }
                for (uint i = 0u; i < 3u; i++) {
                    sum += value;
                }
                return sum;
            }
        )"};

        constexpr auto weighing = std::string_view{R"(
            import common;

            struct sizes {
                uint count;
            }

            [[vk::binding(2)]] RWStructuredBuffer<float> results;
            [[vk::push_constant]] ConstantBuffer<sizes> pushed;
            [[vk::binding(0)]] StructuredBuffer<float> numbers;
            [[vk::binding(1)]] StructuredBuffer<float> weights;

            [shader("compute")]
            [numthreads(8, 4, 1)]
            void weigh(uint3 thread : SV_DispatchThreadID) {
                const uint at = (thread.y * 8u) + thread.x;
                float total = summed(numbers[at]);
                [unroll]
                for (uint i = 0u; i < 3u; i++) {
                    total += weights[(at + i) % pushed.count];
                }
                for (uint i = 0u; i < pushed.count; i++) {
                    total -= weights[i];
                }
                results[at] = total;
            }
        )"};

        constexpr auto arguments = std::string_view{R"(
            RWStructuredBuffer<uint> total;

            [shader("compute")]
            [numthreads(4, 1, 1)]
            void copy(uint3 thread : SV_DispatchThreadID, StructuredBuffer<uint> from, uniform uint count,
                      RWStructuredBuffer<uint> into) {
                if (thread.x < count) {
                    into[thread.x] = from[thread.x];
                    InterlockedAdd(total[0], from[thread.x]);
                }
            }
        )"};

        auto compiler(std::vector<std::filesystem::path> search_paths = {}) -> metal::shader_compiler {
            const auto* const sdk = std::getenv("REI_GPU_VK_SDK");
            EXPECT_NE(sdk, nullptr) << "REI_GPU_VK_SDK should point to the Vulkan SDK";

            return metal::shader_compiler{{
                .library = std::filesystem::path{sdk != nullptr ? sdk : ""} / "lib",
                .search_paths = std::move(search_paths),
            }};
        }

        auto has_error(std::string_view source, metal::error_code expected, std::string_view mentioned,
                       std::string_view entry_point = {}) -> testing::AssertionResult {
            const auto compiled = compiler().compile(source, entry_point);
            if (compiled) {
                return testing::AssertionFailure() << "the shader compiled";
            }
            if (compiled.error().code() != expected || !compiled.error().detail().contains(mentioned)) {
                return testing::AssertionFailure() << "unexpected error " << compiled.error();
            }

            return testing::AssertionSuccess();
        }
    } // namespace

    TEST(metal_compiler, slang_runs_in_metal_with_hints_only_where_it_says_unroll) {
        const auto* const temporary = std::getenv("TEST_TMPDIR");
        ASSERT_NE(temporary, nullptr) << "TEST_TMPDIR should be set by Bazel";
        std::ofstream{std::filesystem::path{temporary} / "common.slang", std::ios::binary} << common;

        const auto compiled = compiler({std::filesystem::relative(temporary)}).compile(weighing);
        ASSERT_TRUE(compiled) << compiled.error();
        EXPECT_EQ(compiled->threads, (std::array{8U, 4U, 1U}));
        EXPECT_EQ(compiled->push_constants, 1U);
        ASSERT_EQ(compiled->arrays.size(), 3U);
        for (const auto& [array, name, binding, buffer] :
             std::views::zip(compiled->arrays, std::array{"results", "numbers", "weights"},
                             std::array{2U, 0U, 1U}, std::array{0U, 2U, 3U})) {
            EXPECT_EQ(array.name, name);
            EXPECT_EQ(array.set, 0U);
            EXPECT_EQ(array.binding, binding);
            EXPECT_EQ(array.buffer, buffer);
        }

        const auto loops = std::ranges::count(compiled->text | std::views::split('\n') |
                                                  std::views::transform([](const auto& line) -> bool {
                                                      return std::string_view{line}.ends_with("for(;;)");
                                                  }),
                                              true);
        EXPECT_EQ(loops, 4);
        EXPECT_EQ(tests::loops_with_a_hint(compiled->text), 2U);

        const auto device = metal::device::make();
        ASSERT_TRUE(device) << device.error();
        const auto pipeline =
            metal::compute_pipeline::make(*device, {.text = compiled->text, .threads = compiled->threads});
        ASSERT_TRUE(pipeline) << pipeline.error();

        constexpr auto count = std::uint32_t{32};
        auto buffers = std::vector<metal::buffer>{};
        for (auto i = 0; i < 3; i++) {
            buffers.push_back(metal::buffer::make(*device, {.size = count * sizeof(float)}).value());
        }
        const auto values = [&](std::size_t binding) -> std::span<float> {
            return {reinterpret_cast<float*>(buffers[binding].bytes().data()), count};
        };
        for (auto i = 0U; i < count; i++) {
            values(0)[i] = static_cast<float>(i);
            values(1)[i] = static_cast<float>(i * i);
        }

        auto commands = device->record({.name = "weigh"});
        commands.bind(*pipeline);
        commands.push(*compiled->push_constants, std::as_bytes(std::span{&count, 1}));
        for (const auto& array : compiled->arrays) {
            commands.bind(array.buffer, buffers[array.binding]);
        }
        commands.dispatch(1);
        const auto ticket = device->submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        const auto waited = device->wait(*ticket);
        ASSERT_TRUE(waited) << waited.error();

        for (auto i = 0U; i < count; i++) {
            const auto near = values(1)[i] + values(1)[(i + 1) % count] + values(1)[(i + 2) % count];
            const auto all = std::ranges::fold_left(values(1), 0.0F, std::plus{});
            EXPECT_EQ(values(2)[i], (values(0)[i] * 9.0F) + near - all);
        }
    }

    TEST(metal_compiler, arguments_and_refusals_are_told_by_name) {
        const auto compiled = compiler().compile(arguments, "copy");
        ASSERT_TRUE(compiled) << compiled.error();
        EXPECT_EQ(compiled->push_constants, 1U);
        const auto placed =
            compiled->arrays |
            std::views::transform(
                [](const metal::shader_array& array) -> std::pair<std::string_view, std::uint32_t> {
                    return {array.name, array.buffer};
                }) |
            std::ranges::to<std::vector>();
        EXPECT_EQ(placed, (std::vector<std::pair<std::string_view, std::uint32_t>>{
                              {"total", 0},
                              {"from", 2},
                              {"into", 3},
                          }));

        EXPECT_TRUE(has_error(arguments, metal::error_code::invalid_argument,
                              "the module has no entry point 'lift', it has copy", "lift"));
        EXPECT_TRUE(has_error("[shader(\"compute\")] [numthreads(1, 1, 1)] void one() {}\n"
                              "[shader(\"compute\")] [numthreads(1, 1, 1)] void two() {}",
                              metal::error_code::invalid_argument,
                              "the module has 2 entry points (one, two), name one"));
        for (const std::string_view declared : {
                 "uniform uint count;",
                 "struct pair { StructuredBuffer<uint> one; StructuredBuffer<uint> two; }; pair count;",
                 "struct held { StructuredBuffer<uint> one; }; ParameterBlock<held> count;",
                 "StructuredBuffer<uint> count[2];",
                 "Texture2D<uint> count;",
             }) {
            EXPECT_TRUE(has_error(std::format("{} RWStructuredBuffer<uint> into;\n"
                                              "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
                                              "void fill() {{ into[0] = 1u; }}",
                                              declared),
                                  metal::error_code::invalid_argument,
                                  "'count' is neither one buffer nor push constants"));
        }
        EXPECT_TRUE(has_error("[shader(\"compute\")] [numthreads(1, 1, 1)] void broken() { missing = 1; }",
                              metal::error_code::compile_failed, "undefined identifier"));
        EXPECT_TRUE(has_error("RWStructuredBuffer<uint> into; StructuredBuffer<uint> from;\n"
                              "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
                              "void length() { uint stride; from.GetDimensions(into[0], stride); }",
                              metal::error_code::compile_failed, "GetDimensions"));

        const auto missing = metal::shader_compiler{{.library = "/nowhere/libslang-compiler.dylib"}};
        const auto refused = missing.compile(arguments);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), metal::error_code::compiler_not_found);
        EXPECT_TRUE(refused.error().detail().contains("Slang couldn't be loaded: "));
    }
} // namespace rei::gpu::tests
