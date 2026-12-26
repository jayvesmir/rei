#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <iterator>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/metal.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using words = std::vector<std::uint32_t>;

    constexpr auto divide_in_metal = std::string_view{R"(
        #include <metal_stdlib>
        using namespace metal;

        struct sizes {
            uint count;
            uint divisor;
        };

        kernel void divide(device const uint* numbers [[buffer(0)]], device uint* quotients [[buffer(1)]],
                           device uint* remainders [[buffer(2)]], device atomic_uint* counts [[buffer(3)]],
                           constant sizes& given [[buffer(4)]], uint at [[thread_position_in_grid]]) {
            if (at < given.count) {
                const uint remainder = numbers[at] % given.divisor;
                quotients[at] = numbers[at] / given.divisor;
                remainders[at] = remainder;
                atomic_fetch_add_explicit(&counts[remainder], 1u, memory_order_relaxed);
            }
        }
    )"};

    class ml_metal_custom : public ml::tests::engines {
      protected:
        static auto path_in(const char* variable) -> std::filesystem::path {
            const auto* const path = std::getenv(variable);
            EXPECT_NE(path, nullptr) << variable << " is set by the test's target";

            return path != nullptr ? path : "";
        }

        auto open_with_slang(std::vector<std::filesystem::path> search_paths = {}) -> void {
            open_metal({
                .compiler =
                    {
                        .library = path_in("REI_GPU_VK_SDK") / "lib",
                        .search_paths = std::move(search_paths),
                    },
            });
        }

        static auto divide_in(ml::shader_language language) -> ml::kernel {
            if (language == ml::shader_language::metal) {
                return {
                    .source = std::string{divide_in_metal},
                    .language = language,
                    .threads = std::array{4U, 1U, 1U},
                };
            }

            auto file = std::ifstream{path_in("REI_ML_TESTS_DIVIDE_SLANG"), std::ios::binary};
            return {.source = std::string{std::istreambuf_iterator<char>{file}, {}}};
        }

        static auto divided(ml::kernel kernel, const ml::array& numbers, std::uint32_t divisor)
            -> std::vector<ml::array> {
            const auto count = static_cast<std::uint32_t>(*numbers.shape().elements());
            const auto constants = std::array{count, divisor};
            kernel.groups = {(count + 3) / 4, 1, 1};
            kernel.constants = std::ranges::to<std::vector>(std::as_bytes(std::span{constants}));

            return ml::run(std::move(kernel), {numbers},
                           {
                               {.dtype = ml::dtype::uint32, .shape = numbers.shape()},
                               {.dtype = ml::dtype::uint32, .shape = numbers.shape()},
                               {.dtype = ml::dtype::uint32, .shape = {divisor}, .zeroed = true},
                           });
        }

        auto expect_divided(const std::vector<ml::array>& results, const words& numbers,
                            std::uint32_t divisor) const -> void {
            auto quotients = words{};
            auto remainders = words{};
            auto counts = words(divisor);
            for (const auto number : numbers) {
                quotients.push_back(number / divisor);
                remainders.push_back(number % divisor);
                counts[number % divisor]++;
            }

            ASSERT_EQ(results.size(), 3U);
            EXPECT_EQ(values_of<std::uint32_t>(results[0]), quotients);
            EXPECT_EQ(values_of<std::uint32_t>(results[1]), remainders);
            EXPECT_EQ(values_of<std::uint32_t>(results[2]), counts);
        }
    };

    TEST_F(ml_metal_custom, shaders_in_slang_and_in_metal_run_among_the_built_in_kernels) {
        open_with_slang();
        if (!ready()) {
            return;
        }

        auto numbers = words(3 * 1000);
        std::ranges::iota(numbers, 7U);
        const auto whole = array_of<std::uint32_t>(ml::dtype::uint32, {3, 1000}, numbers);
        const auto turned = ml::transpose(whole * 2U, {1, 0});
        auto of_turned = words{};
        for (auto i = 0uz; i < numbers.size(); i++) {
            of_turned.push_back(2 * numbers[(i % 3 * 1000) + (i / 3)]);
        }
        const auto second_row = ml::slice(whole, 0, {.begin = 1, .end = 2});
        const auto of_second_row = words{numbers.begin() + 1000, numbers.begin() + 2000};
        const auto from_the_second_number = ml::slice(whole, 1, {.begin = 1, .end = 1000});
        const auto off_an_alignment = ml::slice(from_the_second_number, 0, {.begin = 0, .end = 1});
        const auto of_the_rest = words{numbers.begin() + 1, numbers.begin() + 1000};

        for (const auto language : {ml::shader_language::slang, ml::shader_language::metal}) {
            SCOPED_TRACE(language == ml::shader_language::slang ? "in Slang" : "in Metal");
            const auto kernel = divide_in(language);
            const auto results = std::array{
                divided(kernel, whole, 10),
                divided(kernel, turned, 7),
                divided(kernel, second_row, 100),
                divided(kernel, off_an_alignment, 9),
            };
            {
                auto threads = std::vector<std::jthread>{};
                for (const auto& each : results) {
                    threads.emplace_back([&] -> void { EXPECT_TRUE(engine().evaluate(each)); });
                }
            }
            expect_divided(results[0], numbers, 10);
            expect_divided(results[1], of_turned, 7);
            expect_divided(results[2], of_second_row, 100);
            expect_divided(results[3], of_the_rest, 9);

            const auto first = divided(kernel, whole, 1000);
            const auto after_the_first = divided(kernel, first[1] + 3U, 9);
            auto remainders = words{};
            for (const auto number : numbers) {
                remainders.push_back((number % 1000) + 3);
            }
            expect_divided(after_the_first, remainders, 9);
        }
    }

    TEST_F(ml_metal_custom, a_shader_that_does_not_fit_its_arrays_is_refused_by_name) {
        open_with_slang();
        if (!ready()) {
            return;
        }

        const auto here = std::source_location::current();
        const auto run = [&](const ml::kernel& kernel, std::size_t inputs,
                             std::size_t outputs) -> std::vector<ml::array> {
            const auto output = ml::kernel_output{.dtype = ml::dtype::float32, .shape = {4}};
            return ml::run(kernel, std::vector(inputs, ml::full({4}, 1)), std::vector(outputs, output), here);
        };
        const auto expect_refusal = [&](const ml::kernel& kernel, std::size_t inputs, std::size_t outputs,
                                        std::error_code code, std::string_view reason) -> void {
            SCOPED_TRACE(reason);
            const auto refused = engine().evaluate(run(kernel, inputs, outputs));
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), code);
            EXPECT_TRUE(refused.error().detail().starts_with("twist of float32 [4]") &&
                        refused.error().detail().contains(reason))
                << refused.error();
            EXPECT_EQ(refused.error().location().line(), here.line());
        };

        const auto in_metal = [](std::string_view declared, std::string_view body = "") -> ml::kernel {
            return {
                .source = std::format("#include <metal_stdlib>\n"
                                      "kernel void twist({}) {{ result[0] = given.x; {} }}",
                                      declared, body),
                .language = ml::shader_language::metal,
                .threads = std::array{1U, 1U, 1U},
                .constants = std::vector<std::byte>(8),
                .name = "twist",
            };
        };
        const auto in_slang = [](std::string_view declared, std::string_view value) -> ml::kernel {
            return {
                .source = std::format("{} numbers;\n"
                                      "[[vk::binding(1)]] RWStructuredBuffer<float> result;\n"
                                      "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
                                      "void twist() {{ result[0] = {}; }}\n",
                                      declared, value),
                .name = "twist",
            };
        };
        constexpr auto fitting = std::string_view{"device const float* numbers [[buffer(0)]], "
                                                  "device float* result [[buffer(1)]], "
                                                  "constant float2& given [[buffer(2)]]"};
        constexpr auto buffer = std::string_view{"[[vk::binding(0)]] StructuredBuffer<float>"};
        EXPECT_TRUE(engine().evaluate(run(in_metal(fitting), 1, 1)));
        EXPECT_TRUE(engine().evaluate(run(in_slang(buffer, "numbers[0]"), 1, 1)));

        const auto invalid = make_error_code(ml::error_code::invalid_argument);
        auto spirv = in_metal(fitting);
        spirv.source = words{1, 2, 3};
        expect_refusal(spirv, 1, 1, ml::error_code::no_kernel, "its shader is SPIR-V");

        auto without_threads = in_metal(fitting);
        without_threads.threads.reset();
        auto named_twice = in_slang(buffer, "numbers[0]");
        named_twice.threads = std::array{1U, 1U, 1U};
        for (const auto& [kernel, reason] : {
                 std::pair{without_threads, "needs the threads of a group"},
                 std::pair{named_twice, "names the threads of a group itself"},
             }) {
            const auto refused = run(kernel, 1, 1).front();
            ASSERT_TRUE(has_error(refused, invalid));
            EXPECT_TRUE(refused.error()->detail().contains(reason)) << *refused.error();
        }

        expect_refusal(in_metal("device float* numbers [[buffer(0)]], device float* result [[buffer(1)]], "
                                "constant float2& given [[buffer(2)]]",
                                "numbers[0] = 1;"),
                       1, 1, invalid, "may write input 0 ('numbers')");
        expect_refusal(in_metal(fitting), 1, 2, invalid, "does not write output 1, array 2");
        expect_refusal(in_metal("device float* result [[buffer(1)]], constant float2& given [[buffer(5)]]"),
                       1, 1, invalid, "uses buffer 5 ('given'), and its arrays are the buffers 0 to 1");
        expect_refusal(in_metal("device float* result [[buffer(1)]], constant float4& given [[buffer(2)]]"),
                       1, 1, invalid, "reads 16 bytes of constants, and 8 are given");
        expect_refusal(in_metal(fitting), 30, 1, invalid, "it has 31 arrays");
        expect_refusal(in_metal(fitting, "missing = 1;"), 1, 1, gpu::metal::error_code::compile_failed,
                       "undeclared identifier 'missing'");
        expect_refusal(in_slang("[[vk::binding(0, 1)]] StructuredBuffer<float>", "numbers[0]"), 1, 1, invalid,
                       "uses set 1 binding 0 ('numbers')");
        expect_refusal(in_slang(buffer, "missing"), 1, 1, gpu::metal::error_code::compile_failed,
                       "undefined identifier 'missing'");

        auto with_too_many_constants = in_metal(fitting);
        with_too_many_constants.constants.resize(4100);
        expect_refusal(with_too_many_constants, 1, 1, invalid,
                       "4100 bytes of constants, and Metal takes 30 and 4096");
        auto with_another_entry = in_metal(fitting);
        with_another_entry.entry_point = "wrap";
        expect_refusal(with_another_entry, 1, 1, gpu::metal::error_code::invalid_argument,
                       "no function 'wrap'");
        auto with_too_many_threads = in_metal(fitting);
        with_too_many_threads.threads = std::array{device().limits().threads_of_a_group + 1, 1U, 1U};
        expect_refusal(with_too_many_threads, 1, 1, gpu::metal::error_code::invalid_argument,
                       "x 1 x 1 threads, and it runs 1 to");
        auto with_too_many_groups = in_metal(fitting);
        with_too_many_groups.groups = {1U, 1U, 0xFFFFFFFFU};
        expect_refusal(with_too_many_groups, 1, 1, invalid, "work groups");

        constexpr auto written_in_place = std::uint64_t{128 * 1024};
        auto stored = std::optional{ml::full({written_in_place}, 2) + 1.0F};
        ASSERT_TRUE(engine().evaluate({*stored}));
        const auto doubled = *stored * 2.0F;
        stored.reset();
        ASSERT_FALSE(engine().evaluate({doubled, run(in_metal(fitting, "missing = 2;"), 1, 1).front()}));
        EXPECT_FALSE(doubled.evaluated());
        EXPECT_EQ(values_of<float>(doubled), std::vector<float>(written_in_place, 6.0F));

        open_metal({.compiler = {.library = "/nowhere/libslang-compiler.dylib"}});
        EXPECT_TRUE(engine().evaluate(run(in_metal(fitting), 1, 1)));
        expect_refusal(in_slang(buffer, "numbers[0]"), 1, 1, gpu::metal::error_code::compiler_not_found,
                       "Slang couldn't be loaded");
    }

    TEST_F(ml_metal_custom, a_shader_that_failed_is_compiled_again) {
        const auto folder = std::filesystem::path{testing::TempDir()} / "ml_metal_custom";
        std::filesystem::remove_all(folder);
        std::filesystem::create_directories(folder);
        open_with_slang({folder});
        if (!ready()) {
            return;
        }

        const auto scaled = [] -> ml::array {
            constexpr auto text = R"(
                #include "factor.slang"

                StructuredBuffer<float> numbers;
                RWStructuredBuffer<float> results;

                [shader("compute")]
                [numthreads(4, 1, 1)]
                void scale(uint at : SV_GroupIndex) {
                    results[at] = numbers[at] * factor;
                }
            )";
            return ml::run({.source = std::string{text}}, {ml::full({4}, 2)},
                           {{.dtype = ml::dtype::float32, .shape = {4}}})
                .front();
        };
        EXPECT_TRUE(
            has_error(engine().read(scaled()), make_error_code(gpu::metal::error_code::compile_failed)));

        std::ofstream{folder / "factor.slang"} << "static const float factor = 3.0;\n";
        EXPECT_EQ(values_of<float>(scaled()), std::vector<float>(4, 6.0F));
    }

    TEST_F(ml_metal_custom, a_refusal_behind_many_steps_leaves_every_array_as_it_was) {
        constexpr auto written_in_place = std::uint64_t{128 * 1024};
        open_metal({.fuse = false});
        if (!ready()) {
            return;
        }

        const auto here = std::source_location::current();
        const auto behind = [&](std::int32_t steps, std::uint32_t numbers) -> ml::array {
            auto value = floats({4}, {1, 2, 3, 4});
            for (auto i = 0; i < steps; i++) {
                value = value + 1.0F;
            }
            const auto kernel = ml::kernel{
                .source = std::format("struct wide {{ float numbers[{}]; }};\n"
                                      "kernel void first(device const wide* given [[buffer(0)]],\n"
                                      "                  device float* result [[buffer(1)]]) {{\n"
                                      "    result[0] = given->numbers[0];\n"
                                      "}}\n",
                                      numbers),
                .language = ml::shader_language::metal,
                .threads = std::array{1U, 1U, 1U},
                .name = "first",
            };
            return ml::run(kernel, {value}, {{.dtype = ml::dtype::float32, .shape = {1}}}, here).front();
        };
        EXPECT_EQ(values_of<float>(behind(300, 4)), std::vector{301.0F});

        for (const auto& [steps, numbers] : {
                 std::pair{300, 4096U},
                 std::pair{300, 4096U},
                 std::pair{10, 4096U},
                 std::pair{300, 5U},
             }) {
            SCOPED_TRACE(std::format("{} numbers of 4 behind {} steps", numbers, steps));
            auto stored = std::optional{ml::full({written_in_place}, 2) + 1.0F};
            ASSERT_TRUE(engine().evaluate({*stored}));
            const auto doubled = *stored * 2.0F;
            stored.reset();

            const auto refused = engine().evaluate({doubled, behind(steps, numbers)});
            ASSERT_TRUE(has_error(refused, make_error_code(ml::error_code::invalid_argument)));
            EXPECT_TRUE(
                refused.error().detail().starts_with("first of float32 [4]") &&
                refused.error().detail().contains(std::format(
                    "array 0 ('given') has 16 bytes at offset 0, and its shader reads {} ", 4 * numbers)))
                << refused.error();
            EXPECT_EQ(refused.error().location().line(), here.line());
            EXPECT_FALSE(doubled.evaluated());
            EXPECT_EQ(values_of<float>(doubled), std::vector<float>(written_in_place, 6.0F));
        }
    }
} // namespace
