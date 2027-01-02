#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/kernels/convolve.hpp"
#include "rei/ml/backend/gpu/kernels/convolve_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/correlate.hpp"
#include "rei/ml/backend/gpu/kernels/correlate_tiles.hpp"
#include "rei/ml/backend/gpu/kernels/matmul.hpp"
#include "rei/ml/backend/gpu/kernels/matrices.hpp"
#include "rei/ml/backend/gpu/kernels/winograd_apart.hpp"
#include "rei/ml/backend/gpu/kernels/winograd_together.hpp"
#include "rei/ml/backend/vk/shaders.hpp"
#include "rei/ml/backend/vk/tuned.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/devices.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/tests/tensors.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/tuning.hpp"
#include "rei/ml/vk/tuning_file.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace backend = ml::backend;
    namespace kernels = ml::backend::kernels;
    using ml::matrix_units;
    using ml::preference;
    using ml::tests::chosen;
    using ml::tests::engine_options;
    using ml::tests::rdna4;

    struct operation {
        std::string_view name;
        ml::array array;
        bool is_small{false};
    };

    class ml_tuning : public ml::tests::engines {
      protected:
        static auto whole_numbers(ml::dtype dtype, const ml::shape& shape) -> ml::array {
            const auto lowest = dtype == ml::dtype::uint8 ? 0 : -2;
            const auto numbers = std::views::iota(std::uint64_t{0}, *shape.elements()) |
                                 std::views::transform([=](std::uint64_t index) -> std::int64_t {
                                     return static_cast<std::int64_t>(index * 7 % 11 % 5) + lowest;
                                 }) |
                                 std::ranges::to<std::vector>();
            const auto given = ml::bits(dtype) == 8 ? dtype : ml::dtype::int8;

            return ml::convert(ml::array{ml::tests::tensor_of(given, shape, numbers)}, dtype);
        }

        static auto operations_in(ml::dtype dtype) -> std::vector<operation> {
            const auto numbers = [&](const ml::shape& shape) -> ml::array {
                return whole_numbers(dtype, shape);
            };
            const auto padded = ml::convolution_options{.padding = {1, 1}};
            const auto upwards = ml::convolution_options{.stride = {2, 2}, .padding = {1, 1}};

            auto made = std::vector<operation>{
                {
                    .name = "a dot product",
                    .array = ml::matmul(numbers({1, 7}), numbers({7, 1})),
                    .is_small = true,
                },
                {
                    .name = "a small product",
                    .array = ml::matmul(numbers({5, 3}), numbers({3, 6})),
                    .is_small = true,
                },
                {
                    .name = "a stack that shares a small matrix",
                    .array = ml::matmul(numbers({5, 4}), numbers({2, 3, 4, 6})),
                    .is_small = true,
                },
                {
                    .name = "a product",
                    .array = ml::matmul(numbers({40, 33}), numbers({33, 70})),
                },
                {
                    .name = "a convolution",
                    .array =
                        ml::convolve(numbers({2, 3, 9, 10}), numbers({5, 3, 3, 3}), std::nullopt, padded),
                },
                {
                    .name = "a transposed convolution",
                    .array = ml::convolve_transposed(numbers({1, 3, 5, 6}), numbers({3, 5, 4, 4}),
                                                     std::nullopt, upwards),
                },
            };
            if (ml::bits(dtype) == 16) {
                const auto weight = numbers({5, 3, 3, 3});
                const auto values = ml::convolve(numbers({2, 3, 9, 10}), weight, std::nullopt, padded);
                made.push_back({
                    .name = "the slope for a weight",
                    .array = ml::gradients(ml::sum(values * 2), {weight})[0],
                });
            }
            if (dtype != ml::dtype::uint8) {
                made.push_back({
                    .name = "a convolution of float32 that multiplies in it",
                    .array = ml::convolve(whole_numbers(ml::dtype::float32, {2, 3, 9, 10}),
                                          whole_numbers(ml::dtype::float32, {5, 3, 3, 3}), std::nullopt,
                                          {.padding = {1, 1}, .multiply_in = dtype}),
                });
            }

            return made;
        }

        static auto zeros(const ml::shape& shape, ml::dtype dtype = ml::dtype::float16) -> ml::array {
            return ml::full(shape, 0, dtype);
        }

        template <typename VariantType>
        static auto words_of(std::string_view kernel, VariantType variant) -> std::span<const std::uint32_t> {
            const auto words = backend::vk::module_of(kernel, std::to_underlying(variant));
            EXPECT_TRUE(words) << words.error();

            return words.value_or(std::span<const std::uint32_t>{});
        }

        template <typename VariantType>
        static auto entry(std::string operation, std::string_view kernel, VariantType variant,
                          std::optional<std::uint32_t> lanes = {}) -> ml::vk::tuned_operation {
            return {
                .operation = std::move(operation),
                .kernel = std::string{kernel},
                .variant = std::to_underlying(variant),
                .lanes = lanes,
                .shader = backend::vk::hash_of(words_of(kernel, variant)),
            };
        }

        template <typename VariantType>
        static auto entry(const ml::array& array, std::string_view kernel, VariantType variant,
                          std::optional<std::uint32_t> lanes = {}) -> ml::vk::tuned_operation {
            return entry(backend::operation_of(array), kernel, variant, lanes);
        }

        static auto operations_apart_in_one_thing() -> std::vector<ml::array> {
            const auto value = [](std::uint64_t side) -> ml::array { return zeros({1, 32, side, side}); };
            const auto weight = zeros({32, 32, 3, 3});
            const auto slope = [&](std::uint64_t side) -> ml::array {
                const auto picture = value(side);
                const auto made = ml::convolve(picture, weight, std::nullopt, {.stride = {2, 2}});
                return ml::gradients(ml::sum(made), {picture})[0];
            };
            const auto in_float32 = [](std::optional<ml::dtype> narrow) -> ml::array {
                return ml::convolve(zeros({1, 32, 6, 6}, ml::dtype::float32),
                                    zeros({32, 32, 3, 3}, ml::dtype::float32), std::nullopt,
                                    {.multiply_in = narrow});
            };
            const auto stack = zeros({3, 64, 64});

            return {
                ml::convolve(value(6), weight, std::nullopt, {.stride = {2, 2}}),
                ml::convolve(value(6), weight, std::nullopt, {.stride = {3, 3}}),
                ml::convolve(value(6), weight, std::nullopt),
                ml::convolve(value(6), weight, std::nullopt, {.padding = {1, 1}, .dilation = {2, 2}}),
                ml::convolve(value(6), weight, std::nullopt, {.padding = {2, 2}, .dilation = {3, 3}}),
                ml::convolve(value(6), zeros({32, 32, 1, 1}), std::nullopt),
                ml::convolve_transposed(value(6), zeros({32, 32, 1, 1}), std::nullopt),
                in_float32(std::nullopt),
                in_float32(ml::dtype::float16),
                in_float32(ml::dtype::bfloat16),
                slope(17),
                slope(18),
                ml::matmul(zeros({64, 64}), zeros({64, 64})),
                ml::matmul(zeros({64, 64}, ml::dtype::bfloat16), zeros({64, 64}, ml::dtype::bfloat16)),
                ml::matmul(stack, zeros({3, 64, 64})),
                ml::matmul(zeros({64, 64}), stack),
            };
        }

        static auto file_with(std::string_view text) -> std::filesystem::path {
            const auto file = std::filesystem::path{testing::TempDir()} / "tuning.json";
            auto output = std::ofstream{file, std::ios::binary};
            output << text;

            return file;
        }

        static auto plain_first([[maybe_unused]] const backend::facts& facts,
                                std::vector<backend::candidate>& given) -> void {
            const auto plainly = std::ranges::find_if(
                given, [](const backend::candidate& each) -> bool { return each.choice.kernel == "matmul"; });
            std::ranges::rotate(given.begin(), plainly, std::next(plainly));
        }

        [[nodiscard]] auto tuned_with(
            std::span<const ml::array> arrays, std::chrono::seconds limit,
            const std::function<auto(const backend::facts& facts, std::vector<backend::candidate>& given)
                                    ->void>& change) const -> ml::vk::tuning_report {
            const auto report = backend::vk::tune(
                device(), arrays, {.limit = limit},
                [&](const backend::facts& facts, const ml::array& each) -> std::vector<backend::candidate> {
                    auto found = backend::candidates(facts, each);
                    if (!found.empty()) {
                        change(facts, found);
                    }
                    return found;
                },
                {.longest_beside_plain = std::chrono::hours{1}});
            EXPECT_TRUE(report) << report.error();

            return report.value_or(ml::vk::tuning_report{});
        }

        [[nodiscard]] auto path_of(const ml::array& array) const -> std::optional<ml::path> {
            return product_step_of(engine(), array).path;
        }
    };

    TEST_F(ml_tuning, a_table_comes_back_as_it_was_stored) {
        using tiled = kernels::matrices::variant;
        using plain = kernels::matmul::variant;

        const auto large = [] -> ml::array { return ml::matmul(zeros({64, 64}), zeros({64, 64})); };
        const auto small = [] -> ml::array { return ml::matmul(zeros({5, 3}), zeros({3, 6})); };
        const auto stored = ml::vk::tuning{
            .device = "a \"card\" \\ of 2026\u2122",
            .operations =
                {
                    entry(large(), "matmul", plain::float16_generic),
                    entry(small(), "matrices", tiled::float16_16_narrow, 64),
                    {
                        .operation = "another",
                        .kernel = "",
                        .variant = std::numeric_limits<std::uint32_t>::max(),
                        .lanes = 0,
                        .shader = std::numeric_limits<std::uint64_t>::max(),
                    },
                    {.operation = "", .kernel = "a kernel", .shader = 1},
                },
        };

        const auto file = std::filesystem::path{testing::TempDir()} / "stored.json";
        for (const auto& given : {ml::vk::tuning{}, stored}) {
            const auto saved = ml::vk::save_tuning(file, given);
            ASSERT_TRUE(saved) << saved.error();
            const auto opened = ml::vk::open_tuning(file);
            ASSERT_TRUE(opened) << opened.error();

            EXPECT_EQ(opened->device, given.device);
            ASSERT_EQ(opened->operations.size(), given.operations.size());
            for (const auto& [read, written] : std::views::zip(opened->operations, given.operations)) {
                EXPECT_EQ(read.operation, written.operation);
                EXPECT_EQ(read.kernel, written.kernel);
                EXPECT_EQ(read.variant, written.variant);
                EXPECT_EQ(read.lanes, written.lanes);
                EXPECT_EQ(read.shader, written.shader);
            }
        }

        std::filesystem::create_directory(file.string() + ".partial");
        EXPECT_FALSE(ml::vk::save_tuning(file, {}));
        EXPECT_EQ(ml::vk::open_tuning(file)->device, stored.device);

        const auto next_start = backend::vk::table_of(rdna4(), *ml::vk::open_tuning(file), stored.device);
        auto facts = rdna4();
        facts.tuned = next_start.choices;
        EXPECT_EQ(next_start.unused.size(), 2U);
        EXPECT_EQ(chosen(facts, large()), "plain");
        EXPECT_EQ(chosen(facts, small()), "4x4 tiles of 16, 64 lanes");
    }

    TEST_F(ml_tuning, a_table_cut_off_or_malformed_is_refused_by_name) {
        constexpr auto whole = std::string_view{
            R"({"version":1,"device":"a card","operations":[{"operation":"first","kernel":"matmul","variant":2,"shader":"0f"},)"
            R"({"operation":"second","kernel":"matrices","variant":3,"lanes":64,"shader":"a1b2c3d4e5f60718"}]})"};
        const auto refusal_of = [&](std::string_view text) -> std::string {
            const auto file = file_with(text);
            const auto opened = ml::vk::open_tuning(file);
            EXPECT_FALSE(opened) << text;
            EXPECT_TRUE(opened || opened.error() == std::errc::bad_message) << opened.error();
            const auto detail = opened ? std::string{} : opened.error().detail();
            EXPECT_TRUE(detail.starts_with(file.string())) << detail;
            EXPECT_FALSE(detail.contains("second")) << detail;

            return detail;
        };

        ASSERT_TRUE(ml::vk::open_tuning(file_with(whole)));
        for (auto length = 0uz; length < whole.size(); length++) {
            refusal_of(whole.substr(0, length));
        }

        for (const auto& [given, instead, named] : {
                 std::tuple{R"("version":1,)", "", "version"},
                 std::tuple{R"("version":1,)", R"("version":2,)", "version 2"},
                 std::tuple{R"("device":"a card",)", "", "device"},
                 std::tuple{R"("device":"a card",)", R"("device":7,)", "device"},
                 std::tuple{R"("operations":[)", R"("rows":[)", "operations"},
                 std::tuple{R"({"operation":"second",)", R"([],{)", "operations[1]: its operation"},
                 std::tuple{R"("operation":"second",)", "", "operations[1]: its operation"},
                 std::tuple{R"("operation":"second",)", R"("operation":"first",)",
                            "operations[1] is the same"},
                 std::tuple{R"("operation":"second",)", R"("operation":"second\u001b[2J",)",
                            "operations[1] has control characters"},
                 std::tuple{R"("kernel":"matrices",)", "", "operations[1]: its kernel"},
                 std::tuple{R"("variant":3,)", "", "operations[1]: its variant"},
                 std::tuple{R"("variant":3,)", R"("variant":"3",)", "operations[1]: its variant"},
                 std::tuple{R"("variant":3,)", R"("variant":-3,)", "operations[1]: its variant"},
                 std::tuple{R"("variant":3,)", R"("variant":4294967296,)", "operations[1]: its variant"},
                 std::tuple{R"("lanes":64,)", R"("lanes":"64",)", "operations[1]: its lanes"},
                 std::tuple{R"("lanes":64,)", R"("lanes":null,)", "operations[1]: its lanes"},
                 std::tuple{R"("shader":"0f")", "\"hash\":15", "operations[0]: its shader"},
                 std::tuple{R"("shader":"0f")", R"("shader":15)", "operations[0]: its shader"},
                 std::tuple{R"("shader":"0f")", R"("shader":"")", "operations[0]: its shader"},
                 std::tuple{R"("shader":"0f")", R"("shader":"0x0f")", "operations[0]: its shader"},
                 std::tuple{R"("shader":"0f")", R"("shader":"10000000000000000")",
                            "operations[0]: its shader"},
             }) {
            SCOPED_TRACE(instead);
            auto text = std::string{whole};
            text.replace(text.find(given), std::string_view{given}.size(), instead);
            EXPECT_TRUE(refusal_of(text).contains(named)) << refusal_of(text);
        }

        const auto folder = std::filesystem::path{testing::TempDir()};
        EXPECT_FALSE(ml::vk::open_tuning(folder / "missing.json"));
        EXPECT_FALSE(ml::vk::open_tuning(folder));
        EXPECT_FALSE(ml::vk::save_tuning(folder / "missing" / "tuning.json", {}));

        const auto twice = ml::vk::tuning{
            .device = "a card",
            .operations =
                {
                    {.operation = "one", .kernel = "matmul"},
                    {.operation = "one", .kernel = "matmul"},
                },
        };
        EXPECT_FALSE(ml::vk::save_tuning(folder / "twice.json", twice));
        EXPECT_FALSE(std::filesystem::exists(folder / "twice.json"));
    }

    TEST_F(ml_tuning, entries_of_another_device_or_shader_are_left_aside_by_name) {
        using tiled = kernels::convolve_tiles::variant;
        constexpr auto rei_as_a_word = std::array{0x21696572U};
        EXPECT_EQ(backend::vk::hash_of(rei_as_a_word), 0x4D013E1FBFF47A0EU);

        auto names = std::set<std::string>{};
        for (const auto& [array, again] :
             std::views::zip(operations_apart_in_one_thing(), operations_apart_in_one_thing())) {
            EXPECT_EQ(backend::operation_of(array), backend::operation_of(again));
            EXPECT_TRUE(names.insert(backend::operation_of(array)).second) << backend::operation_of(array);
        }

        const auto convolution = [](std::uint32_t stride) -> ml::array {
            return ml::convolve(zeros({1, 32, 17, 30}), zeros({32, 32, 3, 3}), std::nullopt,
                                {.stride = {stride, stride}});
        };
        constexpr auto built_in = "tiles of 16 in 1 lines, 32 lanes";
        constexpr auto tall = "tiles of 16 in 4 lines, 32 lanes";

        const auto good = entry(convolution(1), "convolve_tiles", tiled::float16_16_tall, 32);
        const auto given = ml::vk::tuning{.device = "this card", .operations = {good}};
        const auto facts_after = [](const backend::vk::table& table) -> backend::facts {
            auto facts = rdna4();
            facts.tuned = table.choices;
            return facts;
        };

        const auto used = backend::vk::table_of(rdna4(), given, "this card");
        EXPECT_TRUE(used.unused.empty()) << testing::PrintToString(used.unused);
        EXPECT_EQ(chosen(facts_after(used), convolution(1)), tall);
        EXPECT_EQ(chosen(facts_after(used), convolution(2)), built_in);

        const auto elsewhere = backend::vk::table_of(rdna4(), given, "that card");
        EXPECT_TRUE(elsewhere.choices.empty());
        ASSERT_EQ(elsewhere.unused.size(), 1U);
        EXPECT_TRUE(elsewhere.unused[0].contains("this card"));
        EXPECT_TRUE(elsewhere.unused[0].contains("that card"));
        for (const auto& [prefer, matrices, reason] : {
                 std::tuple{preference::accuracy, matrix_units::where_faster, "prefers accuracy"},
                 std::tuple{preference::speed, matrix_units::wherever_possible, "wherever it can"},
                 std::tuple{preference::speed, matrix_units::never, "takes no matrices"},
             }) {
            auto facts = rdna4();
            facts.prefer = prefer;
            facts.matrix_units = matrices;
            const auto unwanted = backend::vk::table_of(facts, given, "this card");
            EXPECT_TRUE(unwanted.choices.empty());
            ASSERT_EQ(unwanted.unused.size(), 1U);
            EXPECT_TRUE(unwanted.unused[0].contains(reason)) << unwanted.unused[0];
        }
        EXPECT_TRUE(backend::vk::table_of(rdna4(), {}, "that card").unused.empty());

        const auto without_matrices = rdna4({gpu::vk::feature::cooperative_matrix_khr});
        EXPECT_EQ(backend::vk::table_of(without_matrices, given, "this card").unused.size(), 1U);

        for (const auto& [name, change] : {
                 std::pair{"another shader",
                           std::function{[](ml::vk::tuned_operation& entry) -> void { entry.shader++; }}},
                 std::pair{"the shader of another variant",
                           std::function{[](ml::vk::tuned_operation& entry) -> void {
                               entry.variant = std::to_underlying(tiled::float16_16);
                           }}},
                 std::pair{"no such variant", std::function{[](ml::vk::tuned_operation& entry) -> void {
                               entry.variant = 1000;
                           }}},
                 std::pair{"more lanes than there are",
                           std::function{[](ml::vk::tuned_operation& entry) -> void { entry.lanes = 128; }}},
                 std::pair{"lanes that are no power of two",
                           std::function{[](ml::vk::tuned_operation& entry) -> void { entry.lanes = 48; }}},
                 std::pair{"no lanes", std::function{[](ml::vk::tuned_operation& entry) -> void {
                               entry.lanes.reset();
                           }}},
                 std::pair{"no such kernel", std::function{[](ml::vk::tuned_operation& entry) -> void {
                               entry.kernel = "convolve_faster";
                           }}},
             }) {
            SCOPED_TRACE(name);
            auto changed = given;
            change(changed.operations[0]);
            changed.operations.push_back(entry(convolution(2), "convolve_tiles", tiled::float16_16_tall, 32));

            const auto table = backend::vk::table_of(rdna4(), changed, "this card");
            ASSERT_EQ(table.unused.size(), 1U);
            EXPECT_TRUE(table.unused[0].starts_with(good.operation)) << table.unused[0];
            EXPECT_EQ(chosen(facts_after(table), convolution(1)), built_in);
            EXPECT_EQ(chosen(facts_after(table), convolution(2)), tall);
        }

        auto twice = given;
        twice.operations.push_back(good);
        EXPECT_EQ(backend::vk::table_of(rdna4(), twice, "this card").unused.size(), 1U);

        const auto one_of_each = ml::vk::tuning{
            .device = "this card",
            .operations =
                {
                    entry("a product", "matmul", kernels::matmul::variant::int32),
                    entry("a product on tiles", "matrices", kernels::matrices::variant::uint8_8, 32),
                    entry("a convolution", "convolve", kernels::convolve::variant::bfloat16),
                    entry("a convolution on tiles", "convolve_tiles", tiled::int8_8, 32),
                    entry("a slope", "correlate", kernels::correlate::variant::float16_generic),
                    entry("a slope on tiles", "correlate_tiles", kernels::correlate_tiles::variant::int8_16,
                          64),
                },
        };
        const auto all_used = backend::vk::table_of(rdna4(), one_of_each, "this card");
        EXPECT_TRUE(all_used.unused.empty()) << testing::PrintToString(all_used.unused);
        EXPECT_EQ(all_used.choices.size(), one_of_each.operations.size());

        const auto hash_with = [](kernels::matmul::variant product) -> std::uint64_t {
            const auto apart = words_of("winograd_apart", kernels::winograd_apart::variant::float32);
            const auto together = words_of("winograd_together", kernels::winograd_together::variant::float32);
            return backend::vk::hash_of(words_of("matmul", product),
                                        backend::vk::hash_of(together, backend::vk::hash_of(apart)));
        };
        auto by_winograd = ml::vk::tuned_operation{
            .operation = "winograd",
            .kernel = "winograd",
            .variant = 4,
            .shader = hash_with(kernels::matmul::variant::float32),
        };
        const auto unused_of = [&] -> std::size_t {
            const auto table = ml::vk::tuning{.device = "this card", .operations = {by_winograd}};
            return backend::vk::table_of(rdna4(), table, "this card").unused.size();
        };
        EXPECT_EQ(unused_of(), 0U);
        by_winograd.variant = 3;
        EXPECT_EQ(unused_of(), 1U);
        by_winograd.variant = 2;
        EXPECT_EQ(unused_of(), 0U);
        by_winograd.shader = hash_with(kernels::matmul::variant::float16_generic);
        EXPECT_EQ(unused_of(), 1U);

        make_engine();
        if (!ready() || !std::ranges::contains(built_matrices(), ml::dtype::float16)) {
            return;
        }

        const auto product = ml::matmul(zeros({64, 64}), zeros({64, 64}));
        EXPECT_EQ(path_of(product), ml::path::hardware);
        auto on_plain = entry(product, "matmul", kernels::matmul::variant::float16_generic);
        open_vulkan({},
                    {.tuning = ml::vk::tuning{.device = device().physical().name, .operations = {on_plain}}});
        EXPECT_EQ(path_of(product), ml::path::generic);
        EXPECT_TRUE(engine().unused_tuning().empty());

        on_plain.shader++;
        open_vulkan({},
                    {.tuning = ml::vk::tuning{.device = device().physical().name, .operations = {on_plain}}});
        EXPECT_EQ(path_of(product), ml::path::hardware);
        ASSERT_EQ(engine().unused_tuning().size(), 1U);
        EXPECT_TRUE(engine().unused_tuning()[0].starts_with(on_plain.operation));
    }

    TEST_F(ml_tuning, without_a_table_the_choice_is_the_built_in_one) {
        const auto lavapipe = ml::tests::lavapipe();
        const auto padded = ml::convolution_options{.padding = {1, 1}};
        const auto weight = zeros({32, 32, 3, 3});
        const auto slope = ml::gradients(
            ml::sum(ml::convolve(zeros({1, 32, 48, 48}), weight, std::nullopt, padded)), {weight});

        for (const auto& [facts, array, expected] : {
                 std::tuple{rdna4(), ml::matmul(zeros({64, 64}), zeros({64, 64})),
                            "4x4 tiles of 16, 32 lanes"},
                 std::tuple{rdna4(), ml::matmul(zeros({64, 64}), zeros({64, 128})),
                            "4x4 tiles of 16, 32 lanes"},
                 std::tuple{rdna4(), ml::matmul(zeros({16384, 64}), zeros({64, 128})),
                            "4x8 tiles of 16, 64 lanes"},
                 std::tuple{rdna4(), ml::matmul(zeros({31, 64}), zeros({64, 64})), "plain"},
                 std::tuple{
                     rdna4(),
                     ml::matmul(zeros({64, 64}, ml::dtype::float32), zeros({64, 64}, ml::dtype::float32)),
                     "plain"},
                 std::tuple{rdna4(), ml::convolve(zeros({1, 32, 48, 48}), weight, std::nullopt, padded),
                            "tiles of 16 in 4 lines, 64 lanes"},
                 std::tuple{rdna4(), ml::convolve(zeros({1, 32, 17, 30}), weight, std::nullopt, padded),
                            "tiles of 16 in 1 lines, 32 lanes"},
                 std::tuple{rdna4(), slope[0], "tiles of 16, 64 lanes"},
                 std::tuple{lavapipe, ml::matmul(zeros({64, 64}), zeros({64, 64})),
                            "2x4 tiles of 8, 8 lanes"},
                 std::tuple{lavapipe, ml::convolve(zeros({1, 32, 48, 48}), weight, std::nullopt, padded),
                            "tiles of 8 in 1 lines, 8 lanes"},
             }) {
            const auto name = backend::operation_of(array);
            SCOPED_TRACE(name);
            EXPECT_EQ(chosen(facts, array), expected);

            auto tuned = facts;
            tuned.tuned.emplace("another operation", backend::tuned_kernel{.kernel = "matmul"});
            EXPECT_EQ(chosen(tuned, array), expected);
            tuned.tuned.emplace(name, backend::tuned_kernel{.kernel = "matrices", .lanes = 128});
            EXPECT_EQ(chosen(tuned, array), expected);
        }

        using times = std::vector<std::vector<double>>;
        const auto speed_changed_midway =
            times{{100, 104, 300}, {100, 104, 300}, {200, 208, 600}, {200, 208, 600}, {200, 104, 90}};
        for (const auto& [rounds, winner, time] : {
                 std::tuple{times{{100, 98, 97.1}, {200, 196, 194.2}, {100, 98, 97.1}}, 0U, 100.0},
                 std::tuple{times{{100, 98, 96.9}, {200, 196, 193.8}, {100, 98, 96.9}}, 2U, 96.9},
                 std::tuple{speed_changed_midway, 0U, 200.0},
             }) {
            const auto verdict = backend::vk::verdict_on(rounds, 0.03);
            EXPECT_EQ(verdict.chosen, winner);
            EXPECT_DOUBLE_EQ(verdict.chosen_time, time);
        }
        const auto even_a_slower_one = backend::vk::verdict_on(times{{100, 130}, {200, 260}, {100, 130}}, -1);
        EXPECT_EQ(even_a_slower_one.chosen, 1U);
        EXPECT_DOUBLE_EQ(even_a_slower_one.chosen_time, 130);
    }

    TEST_F(ml_tuning, the_options_decide_where_both_kinds_run) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto dtype : built_matrices()) {
            SCOPED_TRACE(ml::to_string(dtype));
            auto results = std::vector<std::vector<std::vector<std::byte>>>{};
            for (const auto& options : {
                     engine_options{},
                     engine_options{.matrices = matrix_units::wherever_possible},
                     engine_options{.matrices = matrix_units::never},
                     engine_options{.prefer = preference::accuracy},
                 }) {
                make_engine({}, options);
                auto& given = results.emplace_back();
                for (const auto& [name, array, is_small] : operations_in(dtype)) {
                    SCOPED_TRACE(name);
                    const auto takes_matrices = options.matrices == matrix_units::wherever_possible ||
                                                (options.matrices == matrix_units::where_faster && !is_small);
                    EXPECT_EQ(path_of(array) == ml::path::hardware, takes_matrices);

                    const auto read = engine().read(array);
                    ASSERT_TRUE(read) << read.error();
                    given.push_back(std::ranges::to<std::vector>(read->bytes()));
                }
            }
            EXPECT_EQ(results[0], results[2]);
            EXPECT_EQ(results[1], results[2]);
            EXPECT_EQ(results[3], results[2]);
        }

        make_engine({}, {.matrices = matrix_units::wherever_possible});
        EXPECT_EQ(path_of(ml::matmul(ml::full({64, 64}, 1), ml::full({64, 64}, 1))), ml::path::generic);
        EXPECT_EQ(path_of(ml::convolve(whole_numbers(ml::dtype::float16, {1, 4, 9, 9}),
                                       whole_numbers(ml::dtype::float16, {4, 2, 3, 3}), std::nullopt,
                                       {.groups = 2})),
                  ml::path::generic);

        for (const auto& [prefer, matrices, kernel] : {
                 std::tuple{preference::speed, matrix_units::where_faster, "winograd"},
                 std::tuple{preference::speed, matrix_units::wherever_possible, "winograd"},
                 std::tuple{preference::speed, matrix_units::never, "winograd"},
                 std::tuple{preference::accuracy, matrix_units::where_faster, "convolve"},
                 std::tuple{preference::accuracy, matrix_units::never, "convolve"},
             }) {
            make_engine({}, {.prefer = prefer, .matrices = matrices});
            EXPECT_EQ(
                product_step_of(engine(), ml::convolve(zeros({1, 64, 9, 9}, ml::dtype::float32),
                                                       zeros({64, 64, 3, 3}, ml::dtype::float32), {}, {}))
                    .kernel,
                kernel);
        }
    }

    TEST_F(ml_tuning, a_wrong_candidate_is_refused_by_name_however_fast) {
        using plain = kernels::matmul::variant;
        constexpr auto more_than_it_takes = std::chrono::minutes{5};

        make_engine();
        if (!ready()) {
            return;
        }

        const auto in_float16 = ml::matmul(zeros({70, 64}), zeros({64, 90}));
        const auto wrong_type = backend::candidate{
            .choice =
                {
                    .kernel = "matmul",
                    .path = ml::path::generic,
                    .variant = std::to_underlying(plain::bfloat16),
                },
        };
        const auto last =
            tuned_with({&in_float16, 1}, more_than_it_takes,
                       [&](const backend::facts&, std::vector<backend::candidate>& given) -> void {
                           given.push_back(wrong_type);
                       });
        ASSERT_EQ(last.wrong.size(), 1U) << testing::PrintToString(last.wrong);
        EXPECT_TRUE(last.wrong[0].starts_with(backend::operation_of(in_float16))) << last.wrong[0];
        ASSERT_EQ(last.tuning.operations.size(), 1U);
        EXPECT_NE(last.tuning.operations[0].variant, std::to_underlying(plain::bfloat16));
        ASSERT_EQ(last.rows.size(), 1U);

        const auto in_float32 = [](const ml::shape& shape) -> ml::array {
            return zeros(shape, ml::dtype::float32);
        };
        const auto transformed = ml::convolve(in_float32({1, 48, 8, 8}), in_float32({48, 48, 3, 3}),
                                              std::nullopt, {.padding = {1, 1}});
        const auto by_tiles_of = [](std::uint32_t side) -> backend::candidate {
            return {
                .choice = {.kernel = "winograd", .path = ml::path::generic, .variant = side},
                .is_exact = false,
            };
        };
        const auto rounded =
            tuned_with({&transformed, 1}, more_than_it_takes,
                       [&](const backend::facts&, std::vector<backend::candidate>& given) -> void {
                           EXPECT_EQ(given.front().choice.kernel, "winograd");
                           given.push_back(by_tiles_of(1));
                       });
        ASSERT_EQ(rounded.wrong.size(), 1U) << testing::PrintToString(rounded.wrong);
        EXPECT_TRUE(rounded.wrong[0].contains("tiles of 1 by Winograd")) << rounded.wrong[0];
        ASSERT_EQ(rounded.rows.size(), 1U);
        EXPECT_EQ(rounded.rows[0].built_in, "tiles of 4 by Winograd");

        const auto listed = built_matrices();
        if (!std::ranges::contains(listed, ml::dtype::float16)) {
            return;
        }

        const auto weight = in_float32({1, 1, 3, 3});
        const auto long_sums = ml::convolve(in_float32({1, 1, 6, 802'822}), weight, std::nullopt,
                                            {.multiply_in = ml::dtype::float16});
        const auto slope = ml::gradients(ml::sum(long_sums), {weight})[0];
        const auto beside =
            tuned_with({&slope, 1}, more_than_it_takes,
                       [&](const backend::facts&, std::vector<backend::candidate>& given) -> void {
                           if (given.size() > 1) {
                               given = {given.front(), given.front(), by_tiles_of(4)};
                           }
                       });
        EXPECT_TRUE(beside.wrong.empty()) << testing::PrintToString(beside.wrong);
        ASSERT_EQ(beside.rows.size(), 1U);
        ASSERT_EQ(beside.not_reached.size(), 1U) << testing::PrintToString(beside.not_reached);
        EXPECT_TRUE(beside.not_reached[0].contains("tiles of 4 by Winograd")) << beside.not_reached[0];

        const auto square = ml::matmul(zeros({96, 96}), zeros({96, 96}));
        const auto slowest_first = tuned_with({&square, 1}, more_than_it_takes, &plain_first);
        EXPECT_TRUE(slowest_first.wrong.empty()) << testing::PrintToString(slowest_first.wrong);
        ASSERT_EQ(slowest_first.rows.size(), 1U);
        const auto& row = slowest_first.rows[0];
        EXPECT_EQ(row.built_in, "plain");
        EXPECT_EQ(row.chosen == "plain", slowest_first.tuning.operations[0].kernel == "matmul");
        EXPECT_EQ(row.chosen == "plain", row.chosen_time == row.built_in_time);
        EXPECT_LE(row.chosen_time, row.built_in_time);
        EXPECT_GT(row.chosen_time.count(), 0);

        if (!std::ranges::contains(listed, ml::dtype::int8) ||
            !std::ranges::contains(listed, ml::dtype::uint8)) {
            return;
        }

        const auto in_int8 = ml::matmul(zeros({64, 64}, ml::dtype::int8), zeros({64, 64}, ml::dtype::int8));
        const auto in_uint8 =
            ml::matmul(zeros({64, 64}, ml::dtype::uint8), zeros({64, 64}, ml::dtype::uint8));
        auto unsigned_variant = std::uint32_t{};
        const auto first =
            tuned_with({&in_int8, 1}, more_than_it_takes,
                       [&](const backend::facts& facts, std::vector<backend::candidate>& given) -> void {
                           given.insert(given.begin(), backend::candidates(facts, in_uint8).front());
                           unsigned_variant = given.front().choice.variant;
                       });
        ASSERT_EQ(first.wrong.size(), 1U) << testing::PrintToString(first.wrong);
        EXPECT_TRUE(first.wrong[0].starts_with(backend::operation_of(in_int8))) << first.wrong[0];
        ASSERT_EQ(first.tuning.operations.size(), 1U);
        EXPECT_NE(first.tuning.operations[0].variant, unsigned_variant);
        EXPECT_TRUE(first.rows.empty());
    }

    TEST_F(ml_tuning, tuning_ends_in_its_time) {
        constexpr auto enough_for_one_more = std::chrono::seconds{30};

        make_engine();
        if (!ready()) {
            return;
        }
        if (built_matrices().empty()) {
            GTEST_SKIP() << "the device lists no matrices in a shape that was built, so there is no choice";
        }

        const auto begun_with_many = std::chrono::steady_clock::now();
        const auto product = ml::matmul(zeros({64, 64}), zeros({64, 64}));
        const auto many =
            tuned_with({&product, 1}, std::chrono::seconds{1},
                       [](const backend::facts&, std::vector<backend::candidate>& given) -> void {
                           given.resize(2000, given.back());
                       });
        EXPECT_LT(std::chrono::steady_clock::now() - begun_with_many, enough_for_one_more);
        EXPECT_EQ(many.not_reached.size(), 1U);

        auto products = std::vector<ml::array>{};
        for (auto rows = 96U; rows < 3000; rows++) {
            products.push_back(ml::matmul(zeros({rows, 64}), zeros({64, 64})));
        }
        products.push_back(ml::matmul(zeros({96, 64}), zeros({64, 64})));
        auto measured = 0uz;
        for (const auto limit : {0, 1, 4, 16, 64}) {
            if (measured > 0) {
                break;
            }

            SCOPED_TRACE(std::format("{} seconds", limit));
            const auto begun = std::chrono::steady_clock::now();
            const auto report = tuned_with(products, std::chrono::seconds{limit}, &plain_first);
            const auto took = std::chrono::steady_clock::now() - begun;

            measured = report.rows.size();
            EXPECT_LT(took, std::chrono::seconds{limit} + enough_for_one_more);
            EXPECT_TRUE(report.wrong.empty()) << testing::PrintToString(report.wrong);
            EXPECT_EQ(measured + report.not_reached.size(), products.size() - 1);
            EXPECT_EQ(measured, report.tuning.operations.size());
            EXPECT_TRUE(measured == 0 || limit > 0);
            EXPECT_FALSE(products[0].evaluated());

            open_vulkan({}, {.tuning = report.tuning});
            EXPECT_TRUE(engine().unused_tuning().empty()) << testing::PrintToString(engine().unused_tuning());
        }
        EXPECT_GT(measured, 0U);

        const auto computed = ml::matmul(whole_numbers(ml::dtype::float16, {64, 64}),
                                         whole_numbers(ml::dtype::float16, {64, 64}));
        ASSERT_TRUE(engine().evaluate({computed}));
        const auto nothing = ml::vk::tune(device(), {computed}, {.limit = std::chrono::seconds{1}});
        ASSERT_TRUE(nothing) << nothing.error();
        EXPECT_TRUE(nothing->rows.empty() && nothing->not_reached.empty());
        EXPECT_FALSE(ml::vk::tune(device(), {ml::matmul(computed, zeros({3, 3}))}));

        const auto too_large = ml::convolve(zeros({1, 1, 65536, 33000}), zeros({1, 1, 3, 3}), std::nullopt,
                                            {.stride = {64, 64}});
        const auto beside = ml::vk::tune(device(), {too_large, product}, {.limit = std::chrono::minutes{2}});
        ASSERT_TRUE(beside) << beside.error();
        EXPECT_EQ(beside->rows.size(), 1U);
        ASSERT_EQ(beside->not_reached.size(), 1U);
        EXPECT_TRUE(beside->not_reached[0].starts_with(backend::operation_of(too_large)));
    }
} // namespace
