#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;

    constexpr auto mebibyte = std::uint64_t{1024 * 1024};
    constexpr auto limits = backend::limits{.bound = 64 * mebibyte, .allocated = 64 * mebibyte};

    struct in_place_case {
        std::string_view name;
        std::function<auto(const ml::array& value)->ml::array> make;
        std::function<auto(std::size_t index)->double> expected;
        bool in_place;
    };

    auto number_at(std::size_t index) -> double {
        return static_cast<double>(index % 200) - 100;
    }

    auto turned_at(std::size_t index) -> double {
        return number_at((index % 64 * 64) + (index / 64));
    }

    class ml_memory : public ml::tests::engines {
      protected:
        static inline const auto large = ml::shape{512, 512};

        static auto filled(float value) -> std::vector<float> { return std::vector<float>(512 * 512, value); }

        static auto leaf(const ml::shape& shape) -> ml::array {
            return ml::array{*ml::tensor::make(ml::dtype::float32, shape)};
        }

        static auto together(std::size_t count, float value) -> ml::array {
            const auto parts = std::views::iota(0uz, count) |
                               std::views::transform([&](std::size_t index) -> ml::array {
                                   return ml::full(large, static_cast<float>(index)) + value;
                               }) |
                               std::ranges::to<std::vector>();

            return std::ranges::fold_left(parts | std::views::drop(1), parts.front(), std::plus{});
        }

        static auto sum_of(std::size_t count, float value) -> std::vector<float> {
            const auto numbers = static_cast<float>(count);
            return filled((numbers * (numbers - 1.0F) / 2.0F) + (numbers * value));
        }

        [[nodiscard]] auto stored(float value) const -> ml::array {
            auto made = ml::full(large, value) + 0.0F;
            EXPECT_TRUE(engine().evaluate({made}));

            return made;
        }
    };

    TEST_F(ml_memory, arrays_that_share_the_workspace_keep_their_values) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto wanted = [] -> std::vector<ml::array> {
            const auto early = ml::absolute(ml::full(large, -0.5F));
            const auto after = early + 1.0F;
            const auto beside = ml::absolute(ml::full(large, -0.25F));
            const auto in_two_passes = ml::max(ml::full(large, 0.75F), {1});
            const auto reads_last = ml::reciprocal(early);
            const auto takes_its_place = beside + 1.0F;

            return {
                ml::max(after),           ml::max(in_two_passes), ml::max(reads_last),
                ml::max(takes_its_place), ml::max(beside),
            };
        }();
        ASSERT_TRUE(engine().evaluate(wanted));
        for (const auto& [array, expected] :
             std::views::zip(wanted, std::array{1.5F, 0.75F, 2.0F, 1.25F, 0.25F})) {
            EXPECT_EQ(values_of<float>(array), std::vector{expected});
        }

        const auto beside_a_step_with_a_tail = [] -> std::vector<ml::array> {
            const auto pictures = ml::shape{1, 16, 64, 64};
            const auto source = ml::absolute(ml::full(pictures, -2.0F));
            const auto addend = ml::absolute(ml::full(pictures, -1.0F));
            const auto other = ml::absolute(ml::full(pictures, -0.5F));
            const auto convolved = ml::convolve(source, ml::full({16, 16, 1, 1}, 0.0625F), std::nullopt);
            const auto scaled = (convolved * 0.5F) + addend;
            const auto between = ml::absolute(ml::transpose(other, {0, 1, 3, 2}));

            return {ml::relu(scaled), ml::max(between)};
        }();
        const auto steps = engine().explain(beside_a_step_with_a_tail);
        ASSERT_TRUE(steps) << steps.error();
        EXPECT_EQ(
            std::ranges::max(*steps | std::views::transform([](const ml::engine_step& step) -> std::size_t {
                return step.fused.size();
            })),
            3U);
        ASSERT_TRUE(engine().evaluate(beside_a_step_with_a_tail));
        EXPECT_EQ(values_of<float>(beside_a_step_with_a_tail.front()), std::vector<float>(65536, 2.0F));
        EXPECT_EQ(values_of<float>(beside_a_step_with_a_tail.back()), std::vector{0.5F});
    }

    TEST_F(ml_memory, a_value_somebody_holds_is_never_written_over) {
        make_engine({}, {.overwrite_freed = true});
        if (!ready()) {
            return;
        }

        const auto held = stored(1);
        const auto between = held + 2.0F;
        const auto last = between * 2.0F;
        EXPECT_EQ(values_of<float>(last), filled(6));
        EXPECT_EQ(values_of<float>(between), filled(3));
        EXPECT_EQ(values_of<float>(held), filled(1));

        const auto readers = std::array<std::function<auto(const ml::array& value)->ml::array>, 2>{
            [](const ml::array& value) -> ml::array { return value + 1.0F; },
            [](const ml::array& value) -> ml::array { return ml::max(value) + 1.0F; },
        };
        for (const auto& reader : readers) {
            auto source = std::optional{stored(4)};
            const auto view = ml::transpose(*source, {1, 0});
            ASSERT_TRUE(engine().evaluate({view}));
            const auto read = reader(*source);
            source.reset();
            EXPECT_EQ(values_of<float>(read).front(), 5.0F);
            EXPECT_EQ(values_of<float>(view), filled(4));

            source = held + 5.0F;
            const auto inner = ml::transpose(*source, {1, 0});
            const auto last = reader(*source);
            source.reset();
            ASSERT_TRUE(engine().evaluate({inner, last}));
            EXPECT_EQ(values_of<float>(last).front(), 7.0F);
            EXPECT_EQ(values_of<float>(inner), filled(6));

            source = stored(7);
            const auto later = *source * 2.0F;
            const auto now = reader(*source);
            source.reset();
            EXPECT_EQ(values_of<float>(now).front(), 8.0F);
            EXPECT_EQ(values_of<float>(later), filled(14));
        }
    }

    TEST_F(ml_memory, a_chain_writes_in_place) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto cases = std::vector<in_place_case>{
            {
                .name = "a function",
                .make = [](const ml::array& value) -> ml::array { return ml::absolute(value); },
                .expected = [](std::size_t index) -> double { return std::abs(number_at(index)); },
                .in_place = true,
            },
            {
                .name = "the left side",
                .make = [](const ml::array& value) -> ml::array { return value - 3; },
                .expected = [](std::size_t index) -> double { return number_at(index) - 3; },
                .in_place = true,
            },
            {
                .name = "the right side",
                .make = [](const ml::array& value) -> ml::array { return 3 - value; },
                .expected = [](std::size_t index) -> double { return 3 - number_at(index); },
                .in_place = true,
            },
            {
                .name = "both sides",
                .make = [](const ml::array& value) -> ml::array { return value + value; },
                .expected = [](std::size_t index) -> double { return 2 * number_at(index); },
                .in_place = false,
            },
            {
                .name = "what is chosen",
                .make = [](const ml::array& value) -> ml::array { return ml::select(value > 0, value, 7); },
                .expected = [](std::size_t index) -> double {
                    return number_at(index) > 0 ? number_at(index) : 7;
                },
                .in_place = true,
            },
            {
                .name = "what is not chosen",
                .make = [](const ml::array& value) -> ml::array { return ml::select(value > 0, 7, value); },
                .expected = [](std::size_t index) -> double {
                    return number_at(index) > 0 ? 7 : number_at(index);
                },
                .in_place = true,
            },
            {
                .name = "itself turned",
                .make = [](const ml::array& value) -> ml::array {
                    return value - ml::transpose(value, {1, 0});
                },
                .expected = [](std::size_t index) -> double { return number_at(index) - turned_at(index); },
                .in_place = false,
            },
            {
                .name = "a later reader",
                .make = [](const ml::array& value) -> ml::array { return (value + 1) - value; },
                .expected = [](std::size_t) -> double { return 1; },
                .in_place = false,
            },
            {
                .name = "a reader beside it",
                .make = [](const ml::array& value) -> ml::array {
                    const auto beside = value + 1;
                    const auto last = -value;
                    return last + beside;
                },
                .expected = [](std::size_t) -> double { return 1; },
                .in_place = false,
            },
            {
                .name = "its first half",
                .make = [](const ml::array& value) -> ml::array {
                    return ml::slice(value, 0, {.begin = 0, .end = 32}) + 1;
                },
                .expected = [](std::size_t index) -> double { return number_at(index) + 1; },
                .in_place = true,
            },
            {
                .name = "its second half",
                .make = [](const ml::array& value) -> ml::array {
                    return ml::slice(value, 0, {.begin = 32, .end = 64}) + 1;
                },
                .expected = [](std::size_t index) -> double { return number_at(index + 2048) + 1; },
                .in_place = false,
            },
            {
                .name = "a small part",
                .make = [](const ml::array& value) -> ml::array {
                    return ml::slice(value, 0, {.begin = 0, .end = 2}) + 1;
                },
                .expected = [](std::size_t index) -> double { return number_at(index) + 1; },
                .in_place = false,
            },
        };
        const auto given = std::views::iota(0uz, 4096uz) | std::views::transform(&number_at) |
                           std::ranges::to<std::vector>();
        for (const auto dtype : {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16}) {
            for (const auto& [name, make, expected, in_place] : cases) {
                SCOPED_TRACE(std::format("{} in {}", name, dtype));
                const auto result = make(numbers<double>(dtype, {64, 64}, given));
                const auto plan = backend::plan_of({&result, 1});
                const auto memory = backend::plan_memory(plan, limits);
                ASSERT_TRUE(memory) << memory.error();
                EXPECT_EQ(memory->places.back()->region == memory->places.front()->region, in_place);

                const auto values = std::views::iota(0uz, *result.shape().elements()) |
                                    std::views::transform(expected) | std::ranges::to<std::vector>();
                EXPECT_EQ(read<double>(result), rounded(dtype, values));
            }
        }

        for (const auto& [shape, in_place] :
             {std::pair{ml::shape{255, 256}, false}, std::pair{ml::shape{256, 256}, true}}) {
            auto value = std::optional{ml::full(shape, 1.0F) + 0.0F};
            ASSERT_TRUE(engine().evaluate({*value}));
            const auto result = *value + 1.0F;
            value.reset();
            const auto plan = backend::plan_of({&result, 1});
            const auto memory = backend::plan_memory(plan, limits);
            ASSERT_TRUE(memory) << memory.error();
            EXPECT_EQ(memory->places.back()->region == memory->places.front()->region, in_place)
                << std::format("{}", shape);
        }

        for (const auto broken :
             {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            const auto difference = [&] -> ml::array {
                const auto value = ml::full(large, broken) * 1.0F;
                return value - value;
            }();
            EXPECT_TRUE(std::ranges::all_of(values_of<float>(difference),
                                            [](float each) -> bool { return std::isnan(each); }));
        }

        const auto chosen = [] -> ml::array {
            const auto is_positive = leaf(large) > 0;
            return ml::select(is_positive, is_positive, is_positive);
        }();
        const auto plan = backend::plan_of({&chosen, 1});
        const auto memory = backend::plan_memory(plan, limits);
        ASSERT_TRUE(memory) << memory.error();
        EXPECT_NE(memory->places.back()->region, memory->places[plan.steps.back().reads.front()]->region);

        engine().trim();
        const auto start = stored(1);
        const auto before = engine().memory();
        auto chain = start;
        for (auto i = 0; i < 64; i++) {
            chain = chain + 1.0F;
        }
        ASSERT_TRUE(engine().evaluate({chain}));
        EXPECT_LT(engine().memory().used, before.used + mebibyte + 4096);
        auto read_before = std::vector<ml::array>{};
        for (auto i = 0; i < 5; i++) {
            read_before.push_back(ml::max(chain));
            ASSERT_TRUE(engine().evaluate({read_before.back()}));
            chain = (chain * 0.5F) + 1.0F;
            ASSERT_TRUE(engine().evaluate({chain}));
        }
        const auto in_turns = std::uint64_t{computes_at_once ? 2U : 1U};
        EXPECT_LT(engine().memory().used + engine().memory().spare,
                  before.used + (in_turns * mebibyte) + 65536);
        for (const auto& [largest, expected] :
             std::views::zip(read_before, std::array{65.0F, 33.5F, 17.75F, 9.875F, 5.9375F})) {
            EXPECT_EQ(values_of<float>(largest), std::vector{expected});
        }
        EXPECT_EQ(values_of<float>(chain), filled(2.0F + (63.0F / 32.0F)));
        EXPECT_EQ(values_of<float>(start), filled(1));
    }

    TEST_F(ml_memory, a_limit_is_named_and_spare_memory_goes_first) {
        make_engine({}, {.fuse = false, .memory_limit = 12 * mebibyte});
        if (!ready()) {
            return;
        }

        const auto held = together(2, 1);
        ASSERT_TRUE(engine().evaluate({held}));
        auto source = std::optional{stored(5)};
        const auto next = *source + 1.0F;
        source.reset();

        const auto over = together(16, 1);
        const auto refused = engine().evaluate({next, over});
        ASSERT_TRUE(has_error(refused, out_of_memory));
        for (const auto named : std::to_array<std::string_view>({
                 "15728640 bytes",
                 "holds 2097152, 0 of them spare",
                 "memory_limit is 12582912",
             })) {
            EXPECT_TRUE(refused.error().detail().contains(named)) << refused.error().detail();
        }
        const auto alone = ml::full({4096, 1024}, 1.0F) + 1.0F;
        const auto line = std::source_location::current().line() - 1;
        const auto too_much = engine().evaluate({next, alone});
        ASSERT_FALSE(too_much);
        EXPECT_EQ(too_much.error().location().line(), line);
        EXPECT_FALSE(over.evaluated() || alone.evaluated() || next.evaluated());
        EXPECT_EQ(values_of<float>(next), filled(6));

        for (const auto rows : {std::uint64_t{1024}, std::uint64_t{1700}, std::uint64_t{700}}) {
            const auto result = ml::full({rows, 1024}, 1.0F) + 1.0F;
            const auto evaluated = engine().evaluate({result, together(3, 1)});
            ASSERT_TRUE(evaluated) << evaluated.error();
            EXPECT_EQ(values_of<float>(ml::max(result)), std::vector{2.0F});
        }
        EXPECT_LE(engine().memory().peak, 12 * mebibyte);
        EXPECT_EQ(values_of<float>(held), sum_of(2, 1));
    }

    TEST_F(ml_memory, small_arrays_come_back_after_every_barrier) {
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        constexpr auto steps = 60;
        constexpr auto bytes_of_one = std::uint64_t{64 * 64 * sizeof(float)};
        auto value = floats({64, 64}, std::vector<float>(64 * 64, 1.0F));
        for (auto i = 0; i < steps; i++) {
            value = ml::transpose(value, {1, 0}) + 1.0F;
        }
        ASSERT_TRUE(engine().evaluate({value}));
        EXPECT_LT(engine().memory().peak, 8 * bytes_of_one);
        EXPECT_EQ(values_of<float>(value), std::vector<float>(64 * 64, 1.0F + steps));
    }

    TEST_F(ml_memory, one_workspace_serves_evaluation_after_evaluation) {
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        constexpr auto little = std::uint64_t{64 * 1024};
        const auto total = [&] -> std::uint64_t {
            const auto memory = engine().memory();
            return memory.used + memory.spare;
        };

        auto results = std::vector<ml::array>{};
        for (const auto value : {1.0F, 2.0F, 3.0F}) {
            results.push_back(together(5, value));
            ASSERT_TRUE(engine().evaluate({results.back()}));
        }
        EXPECT_LT(engine().memory().peak, ((4 + 3) * mebibyte) + little);
        EXPECT_GE(engine().memory().spare, 4 * mebibyte);
        EXPECT_LT(engine().memory().used, (3 * mebibyte) + little);
        for (const auto& [result, value] : std::views::zip(results, std::array{1.0F, 2.0F, 3.0F})) {
            EXPECT_EQ(values_of<float>(result), sum_of(5, value));
        }

        results = {together(2, 4)};
        ASSERT_TRUE(engine().evaluate(results));
        EXPECT_LT(total(), ((4 + 3) * mebibyte) + little);
        EXPECT_EQ(values_of<float>(results.front()), sum_of(2, 4));

        ASSERT_TRUE(engine().evaluate({together(9, 1)}));
        engine().trim();
        EXPECT_EQ(engine().memory().spare, 0U);
        ASSERT_TRUE(engine().evaluate({together(3, 5)}));
        EXPECT_GE(engine().memory().spare, mebibyte);
        results.push_back(together(9, 6));
        ASSERT_TRUE(engine().evaluate(results));
        EXPECT_LT(total(), ((1 + 8 + 1) * mebibyte) + little);
        EXPECT_EQ(values_of<float>(results.back()), sum_of(9, 6));

        for (auto i = 0; i < 4; i++) {
            ASSERT_TRUE(engine().evaluate({together(2, 7)}));
        }
        EXPECT_GE(engine().memory().spare, 8 * mebibyte);
        for (auto i = 0; i < 2; i++) {
            ASSERT_TRUE(engine().evaluate({together(2, 7)}));
        }
        EXPECT_LT(engine().memory().spare, 3 * mebibyte);
    }
} // namespace
