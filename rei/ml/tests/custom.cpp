#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <iterator>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/shaders/divide.hpp"
#include "rei/ml/tests/shaders/same.hpp"
#include "rei/ml/tests/shaders/warp.hpp"
#include "rei/ml/tests/shaders/warp_slopes.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using words = std::vector<std::uint32_t>;

#if defined(_WIN32)
    constexpr auto sdk_libraries = std::string_view{"Bin"};
#else
    constexpr auto sdk_libraries = std::string_view{"lib"};
#endif

    const auto divide_words = std::ranges::to<words>(shaders::divide::spirv);
    const auto same_words = std::ranges::to<words>(shaders::same::spirv);
    const auto warp_words = std::ranges::to<words>(shaders::warp::spirv);
    const auto warp_slopes_words = std::ranges::to<words>(shaders::warp_slopes::spirv);

    class ml_custom : public ml::tests::engines {
      protected:
        static auto path_in(const std::string& variable) -> std::filesystem::path {
            const auto* const path = std::getenv(variable.c_str());
            EXPECT_NE(path, nullptr) << variable << " is set by the test's target";

            return path != nullptr ? path : "";
        }

        template <typename ValueType> static auto bytes_of(const ValueType& value) -> std::vector<std::byte> {
            return std::ranges::to<std::vector>(std::as_bytes(std::span{&value, 1}));
        }

        static auto divide(const std::variant<words, std::string>& source, const words& numbers,
                           std::uint32_t divisor) -> std::vector<ml::array> {
            return divide(source, array_of<std::uint32_t>(ml::dtype::uint32, {numbers.size()}, numbers),
                          divisor);
        }

        static auto divide(const std::variant<words, std::string>& source, const ml::array& numbers,
                           std::uint32_t divisor) -> std::vector<ml::array> {
            const auto count = static_cast<std::uint32_t>(*numbers.shape().elements());

            return ml::run(
                {
                    .source = source,
                    .groups = {(count + 3) / 4, 1, 1},
                    .constants = bytes_of(shaders::divide::constants{.count = count, .divisor = divisor}),
                    .name = "divide",
                },
                {numbers},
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

        static auto warp(const ml::array& picture, const ml::array& positions) -> ml::array {
            const auto from = picture.shape().extents();
            const auto onto = positions.shape().extents();
            const auto sizes = shaders::warp::constants{
                .channels = static_cast<std::uint32_t>(from[1]),
                .height = static_cast<std::uint32_t>(onto[2]),
                .width = static_cast<std::uint32_t>(onto[3]),
                .source_height = static_cast<std::uint32_t>(from[2]),
                .source_width = static_cast<std::uint32_t>(from[3]),
            };
            const auto groups = std::array{
                (sizes.width + 7) / 8,
                (sizes.height + 7) / 8,
                static_cast<std::uint32_t>(from[0]),
            };
            const auto slopes_of =
                [=](std::span<const ml::array> inputs, [[maybe_unused]] std::span<const ml::array> outputs,
                    std::span<const ml::array> slopes) -> std::vector<std::optional<ml::array>> {
                const auto found = ml::run(
                    {
                        .source = warp_slopes_words,
                        .groups = groups,
                        .constants = bytes_of(sizes),
                        .name = "slopes of warp",
                    },
                    {inputs[0], inputs[1], slopes[0]},
                    {
                        {.dtype = ml::dtype::float32, .shape = inputs[0].shape(), .zeroed = true},
                        {.dtype = ml::dtype::float32, .shape = inputs[1].shape()},
                    });

                return {found[0], found[1]};
            };

            return ml::run(
                       {
                           .source = warp_words,
                           .groups = groups,
                           .constants = bytes_of(sizes),
                           .gradient = slopes_of,
                           .name = "warp",
                       },
                       {picture, positions},
                       {{.dtype = ml::dtype::float32, .shape = {from[0], from[1], onto[2], onto[3]}}})
                .front();
        }
    };

    TEST_F(ml_custom, a_warp_of_ones_own_equals_the_built_in_one_forward_and_backward) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto again_in_used_memory = std::array{0, 1, 0, 1};
        for (const auto index : again_in_used_memory) {
            SCOPED_TRACE(std::format("sample.{}", index));
            const auto name = std::format("sample.{}", index);
            const auto value = stored(ml::dtype::float32, name + ".value");
            const auto places = stored(ml::dtype::float32, name + ".positions");
            const auto weight = stored(ml::dtype::float32, name + ".slope");
            const auto picture = part_of_a_larger_one(value, {0, 1, 2, 3});
            const auto positions = part_of_a_larger_one(places, {1, 0, 3, 2});

            const auto ours = warp(picture, positions);
            const auto theirs = ml::sample(picture, positions);
            const auto our_slopes = ml::gradients(ml::sum(ours * weight), {value, places});
            const auto their_slopes = ml::gradients(ml::sum(theirs * weight), {value, places});
            EXPECT_EQ(values_of<float>(ours), values_of<float>(theirs));

            if (device().has(gpu::vk::feature::shader_buffer_float32_atomic_add_ext)) {
                const auto steps = engine().explain(our_slopes);
                ASSERT_TRUE(steps) << steps.error();
                EXPECT_EQ(std::ranges::count(*steps, "slopes of warp", &ml::engine_step::operation), 1);
                EXPECT_EQ(values_of<float>(our_slopes[0]), values_of<float>(their_slopes[0]));
                EXPECT_EQ(values_of<float>(our_slopes[1]), values_of<float>(their_slopes[1]));
            }
        }
    }

    TEST_F(ml_custom, text_and_words_give_the_same_and_text_without_a_library_says_so) {
        const auto folder = std::filesystem::path{testing::TempDir()} / "ml_custom";
        const auto compiler = gpu::vk::shader_compiler_options{
            .library = path_in("REI_GPU_VK_SDK") / sdk_libraries,
            .search_paths = {folder},
        };
        open_vulkan({}, {.compiler = compiler});
        if (!ready()) {
            return;
        }

        auto file = std::ifstream{path_in("REI_ML_TESTS_DIVIDE_SLANG"), std::ios::binary};
        const auto text = std::string{std::istreambuf_iterator<char>{file}, {}};
        const auto numbers = words{12, 7, 0, 345, 99, 1000, 21};
        expect_divided(divide(divide_words, numbers, 10), numbers, 10);

        const auto divided = std::array{
            divide(text, numbers, 10),
            divide(text, numbers, 7),
            divide(text, numbers, 100),
        };
        {
            auto threads = std::vector<std::jthread>{};
            for (const auto& results : divided) {
                threads.emplace_back([&] -> void { EXPECT_TRUE(engine().evaluate(results)); });
            }
        }
        expect_divided(divided[0], numbers, 10);
        expect_divided(divided[1], numbers, 7);
        expect_divided(divided[2], numbers, 100);

        const auto scaled = [&](const words& values) -> words {
            const auto count = static_cast<std::uint32_t>(values.size());
            const auto results = ml::run(
                {
                    .source = R"(
                        import scaling;

                        StructuredBuffer<uint> numbers;
                        RWStructuredBuffer<uint> results;

                        [shader("compute")]
                        [numthreads(1, 1, 1)]
                        void scale(uint3 thread : SV_DispatchThreadID) {
                            results[thread.x] = scaled(numbers[thread.x]);
                        }
                    )",
                    .groups = {count, 1, 1},
                },
                {array_of<std::uint32_t>(ml::dtype::uint32, {count}, values)},
                {{.dtype = ml::dtype::uint32, .shape = {count}}});

            return values_of<std::uint32_t>(results.front());
        };
        const auto imported = folder / "scaling.slang";
        std::filesystem::create_directories(folder);
        std::ofstream{imported} << "module scaling;\npublic uint scaled(uint value) { return 3u * value; }\n";
        EXPECT_EQ(scaled({1, 2, 3}), (words{3, 6, 9}));
        std::filesystem::remove(imported);
        EXPECT_EQ(scaled({5, 6, 7, 8, 9}), (words{15, 18, 21, 24, 27}));

        open_vulkan({}, {.compiler = {.library = "/nowhere/libslang-compiler.so"}});
        expect_divided(divide(divide_words, numbers, 10), numbers, 10);
        const auto refused = engine().evaluate(divide(text, numbers, 10));
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), gpu::vk::error_code::compiler_not_found);
        EXPECT_TRUE(refused.error().detail().starts_with("divide of uint32 [7]: Slang couldn't be loaded"))
            << refused.error();
    }

    TEST_F(ml_custom, inputs_arrive_without_gaps_from_their_first_element) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto views_of = [](const ml::array& value) -> std::vector<ml::array> {
            const auto lower = ml::slice(value, 0, {.begin = 1, .end = 2});

            return {
                value,
                lower,
                ml::slice(value, 1, {.begin = 1, .end = 3}),
                ml::slice(lower, 1, {.begin = 2, .end = 3}),
                ml::transpose(value, {1, 0}),
                ml::broadcast(lower, {4, 3}),
                ml::full({2, 2}, 7, value.dtype()),
            };
        };
        const auto expected = std::vector<words>{
            {0, 1, 2, 3, 4, 5}, {3, 4, 5},
            {1, 2, 4, 5},       {5},
            {0, 3, 1, 4, 2, 5}, {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5},
            {7, 7, 7, 7},
        };
        const auto wide = views_of(array_of<std::uint32_t>(ml::dtype::uint32, {2, 3}, expected.front()));
        const auto bytes = std::vector<std::uint8_t>{0, 1, 2, 3, 4, 5};
        const auto narrow = views_of(array_of<std::uint8_t>(ml::dtype::uint8, {2, 3}, bytes));
        ASSERT_EQ(wide.size(), expected.size());

        for (auto i = 0uz; i < expected.size(); i++) {
            SCOPED_TRACE(std::format("view {}, {}", i, wide[i].shape()));
            const auto count = static_cast<std::uint32_t>(expected[i].size());
            const auto seen =
                ml::run({.source = same_words, .groups = {(count + 3) / 4, 1, 1}}, {wide[i], narrow[i]},
                        {
                            {.dtype = ml::dtype::uint32, .shape = wide[i].shape()},
                            {.dtype = ml::dtype::uint32, .shape = narrow[i].shape()},
                            {.dtype = ml::dtype::uint32, .shape = {}},
                        });
            EXPECT_EQ(values_of<std::uint32_t>(seen[0]), expected[i]);
            EXPECT_EQ(values_of<std::uint32_t>(seen[1]), expected[i]);
            EXPECT_EQ(values_of<std::uint32_t>(seen[2]), words{count});
        }
    }

    TEST_F(ml_custom, several_results_come_from_one_run_and_stay_together) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto more_than_a_quarter_mebibyte = 70'000U;
        const auto many = std::views::iota(0U, more_than_a_quarter_mebibyte) |
                          std::views::transform(
                              [](std::uint32_t index) -> std::uint32_t { return index * 7919 % 100'003; }) |
                          std::ranges::to<std::vector>();
        for (auto round = 0; round < 3; round++) {
            const auto first = divide(divide_words, many, 1000);
            const auto second = divide(divide_words, first[1], 7);
            const auto third = divide(divide_words, first[2], 2);

            const auto steps = engine().explain({second[1], second[2], first[2], third[0]});
            ASSERT_TRUE(steps) << steps.error();
            ASSERT_EQ(steps->size(), 3U);
            for (const auto& step : *steps) {
                EXPECT_EQ(step.operation, "divide");
                EXPECT_EQ(step.path, std::nullopt);
            }

            ASSERT_TRUE(engine().evaluate({second[1], third[0]}));
            const auto left = engine().explain({first[1], second[0], third[2]});
            ASSERT_TRUE(left) << left.error();
            EXPECT_TRUE(left->empty());
            expect_divided(first, many, 1000);
            expect_divided(second, values_of<std::uint32_t>(first[1]), 7);
            expect_divided(third, values_of<std::uint32_t>(first[2]), 2);
        }

        const auto alone = divide(divide_words, divide(divide_words, many, 1000)[1], 5)[2];
        auto counted = words(5);
        for (const auto number : many) {
            counted[number % 1000 % 5]++;
        }
        EXPECT_EQ(values_of<std::uint32_t>(alone), counted);
    }

    TEST_F(ml_custom, a_gradient_may_read_values_and_every_result_has_a_slope) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto sizes = bytes_of(shaders::warp::constants{
            .channels = 1,
            .height = 4,
            .width = 4,
            .source_height = 4,
            .source_width = 4,
        });
        const auto positions = ml::full({1, 2, 4, 4}, 1);
        const auto start = ml::full({1, 1, 4, 4}, 3);
        const auto kernel = ml::kernel{
            .source = warp_words,
            .constants = sizes,
            .gradient = [&](std::span<const ml::array>, std::span<const ml::array> outputs,
                            std::span<const ml::array> slopes) -> std::vector<std::optional<ml::array>> {
                const auto largest = values_of<float>(ml::max(outputs[0]));
                return {slopes[0] * largest.front(), std::nullopt};
            },
        };
        auto warped = start * start;
        for (auto i = 0; i < 2; i++) {
            warped = ml::run(kernel, {warped, positions},
                             {{.dtype = ml::dtype::float32, .shape = start.shape()}})[0];
        }
        const auto slope = ml::gradients(ml::sum(warped), {start}).front();
        EXPECT_EQ(values_of<float>(slope), std::vector<float>(16, 2 * 3 * 9 * 9));

        auto state = start;
        auto used = std::uint64_t{};
        for (auto i = 0; i < 20; i++) {
            auto holding = kernel;
            holding.gradient =
                [state](std::span<const ml::array>, std::span<const ml::array>,
                        std::span<const ml::array> slopes) -> std::vector<std::optional<ml::array>> {
                return {ml::reshape(slopes[0], state.shape()), std::nullopt};
            };
            state = ml::run(holding, {state, positions},
                            {{.dtype = ml::dtype::float32, .shape = start.shape()}})[0];
            ASSERT_TRUE(engine().evaluate({state}));
            used = i == 9 ? engine().memory().used : used;
        }
        EXPECT_LE(engine().memory().used, used);

        if (!device().has(gpu::vk::feature::shader_buffer_float32_atomic_add_ext)) {
            return;
        }

        const auto two = ml::run(
            {
                .source = warp_slopes_words,
                .constants = sizes,
            },
            {start, positions, start},
            {
                {.dtype = ml::dtype::float32, .shape = start.shape(), .zeroed = true},
                {.dtype = ml::dtype::float32, .shape = positions.shape()},
            });
        ASSERT_TRUE(engine().evaluate(two));
        for (const auto& [result, other] : {std::pair{two[0], two[1] + 1}, std::pair{two[1], two[0]}}) {
            const auto expected = values_of<float>(ml::sum(other)).front();
            const auto loss = ml::sum(two[0]) * ml::sum(two[1] + 1);
            EXPECT_EQ(values_of<float>(ml::gradients(loss, {result}).front()),
                      std::vector<float>(*result.shape().elements(), expected));
        }
    }

    TEST_F(ml_custom, a_shader_that_does_not_fit_its_arrays_is_refused_by_name) {
        open_vulkan({}, {.compiler = {.library = path_in("REI_GPU_VK_SDK") / sdk_libraries}});
        if (!ready()) {
            return;
        }

        const auto here = std::source_location::current();
        const auto picture = ml::full({1, 1, 4, 4}, 1);
        const auto positions = ml::full({1, 2, 4, 4}, 1);
        const auto evaluate = [&](const ml::kernel& kernel, const std::vector<ml::array>& inputs,
                                  std::size_t outputs) -> std::expected<gpu::vk::ticket, rei::error> {
            const auto output = ml::kernel_output{.dtype = ml::dtype::float32, .shape = picture.shape()};
            return engine().evaluate(ml::run(kernel, inputs, std::vector(outputs, output), here));
        };
        const auto expect_refusal = [&](const ml::kernel& kernel, const std::vector<ml::array>& inputs,
                                        std::size_t outputs, std::error_code code,
                                        std::string_view reason) -> void {
            SCOPED_TRACE(reason);
            const auto refused = evaluate(kernel, inputs, outputs);
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), code);
            EXPECT_TRUE(refused.error().detail().starts_with("twist of float32 [1, 1, 4, 4]") &&
                        refused.error().detail().contains(reason))
                << refused.error();
            EXPECT_EQ(refused.error().location().line(), here.line());
        };

        const auto fitting = ml::kernel{
            .source = warp_words,
            .constants = bytes_of(shaders::warp::constants{
                .channels = 1,
                .height = 4,
                .width = 4,
                .source_height = 4,
                .source_width = 4,
            }),
            .name = "twist",
        };
        auto with_more_constants = fitting;
        with_more_constants.constants.resize(fitting.constants.size() + 4);
        EXPECT_TRUE(evaluate(fitting, {picture, positions}, 1));
        EXPECT_TRUE(evaluate(with_more_constants, {picture, positions}, 1));

        const auto invalid = make_error_code(ml::error_code::invalid_argument);
        expect_refusal(fitting, {picture}, 1, invalid, "uses set 0 binding 2 ('result')");
        expect_refusal(fitting, {picture, positions, picture}, 1, invalid, "may write input 2 ('result')");
        expect_refusal(fitting, {picture, positions}, 2, invalid, "does not write output 1, binding 3");
        expect_refusal(fitting, {picture}, 2, invalid, "does not write output 0, binding 1");

        const auto& limits = device().limits();
        auto with_fewer_constants = fitting;
        with_fewer_constants.constants.resize(fitting.constants.size() - 4);
        auto with_another_entry = fitting;
        with_another_entry.entry_point = "wrap";
        auto with_too_many_groups = fitting;
        with_too_many_groups.groups[2] = limits.maxComputeWorkGroupCount[2] + 1;
        expect_refusal(with_fewer_constants, {picture, positions}, 1, gpu::vk::error_code::layout_mismatch,
                       "end at byte 20");
        expect_refusal(with_another_entry, {picture, positions}, 1, gpu::vk::error_code::invalid_argument,
                       "no entry point 'wrap'");
        expect_refusal(with_too_many_groups, {picture, positions}, 1, invalid, "work groups");
        const auto in_metal = ml::kernel{
            .source = std::string{"kernel void twist() {}"},
            .language = ml::shader_language::metal,
            .threads = std::array{1U, 1U, 1U},
            .name = "twist",
        };
        expect_refusal(in_metal, {picture, positions}, 1, ml::error_code::no_kernel,
                       "text in Metal's language");

        const auto text = [](std::string_view declared, std::string_view first, std::uint32_t result = 1,
                             std::uint32_t threads = 1) -> ml::kernel {
            return {
                .source = std::format("{} numbers;\n"
                                      "[[vk::binding({})]] RWStructuredBuffer<float> result;\n"
                                      "[shader(\"compute\")] [numthreads({}, 1, 1)]\n"
                                      "void twist() {{ result[0] = {}; }}\n",
                                      declared, result, threads, first),
                .name = "twist",
            };
        };
        constexpr auto buffer = std::string_view{"[[vk::binding(0)]] StructuredBuffer<float>"};
        EXPECT_TRUE(evaluate(text(buffer, "1", 0), {}, 1));
        EXPECT_TRUE(evaluate(text(buffer, "numbers[0]", 31), std::vector(31, picture), 1));
        expect_refusal(text(buffer, "numbers[0]", 32), std::vector(32, picture), 1, invalid, "has 33 arrays");
        expect_refusal(text(buffer, "numbers[0]", 1, limits.maxComputeWorkGroupInvocations + 1), {picture}, 1,
                       invalid, "x 1 x 1 threads in a work group");

        const auto sharing = [&](std::uint32_t numbers) -> ml::kernel {
            return text(std::format("groupshared float shared[{}];\n"
                                    "float passed_on(float value) {{\n"
                                    "    shared[uint(value)] = value;\n"
                                    "    GroupMemoryBarrierWithGroupSync();\n"
                                    "    return shared[uint(value)];\n"
                                    "}}\n{}",
                                    numbers, buffer),
                        "passed_on(numbers[0])");
        };
        const auto shareable = limits.maxComputeSharedMemorySize;
        EXPECT_TRUE(evaluate(sharing(shareable / 4), {picture}, 1));
        expect_refusal(sharing((shareable / 4) + 1), {picture}, 1, invalid,
                       std::format("its shader shares {} bytes in a work group, and the device has {}",
                                   shareable + 4, shareable));

        expect_refusal(text("[[vk::binding(0, 1)]] StructuredBuffer<float>", "numbers[0]"), {picture}, 1,
                       invalid, "uses set 1 binding 0 ('numbers')");
        constexpr auto not_one = std::string_view{"binding 0 ('numbers') of its shader is not one storage"};
        expect_refusal(text("[[vk::binding(0)]] ConstantBuffer<float4>", "numbers.x"), {picture}, 1, invalid,
                       not_one);
        expect_refusal(text("[[vk::binding(0)]] StructuredBuffer<float>[2]", "numbers[0][0]"), {picture}, 1,
                       invalid, not_one);
        expect_refusal(text(buffer, "unheard_of"), {picture}, 1, gpu::vk::error_code::compile_failed,
                       "undefined identifier 'unheard_of'");
    }
} // namespace
