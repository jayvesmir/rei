#include <algorithm>
#include <any>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::detail::operation;
    using ml::tests::without;

    constexpr auto mebibyte = std::uint64_t{1024 * 1024};

    auto mapped(std::vector<float> values, const std::function<auto(float)->float>& change)
        -> std::vector<float> {
        std::ranges::transform(values, values.begin(), change);
        return values;
    }

    struct joined_part {
        std::uint64_t begin;
        std::uint64_t extent;
        std::uint64_t before;
        std::uint64_t after;
    };

    constexpr auto joined_parts = std::to_array<joined_part>({
        {.begin = 0, .extent = 8, .before = 8, .after = 8},
        {.begin = 1, .extent = 8, .before = 8, .after = 8},
        {.begin = 0, .extent = 8, .before = 1, .after = 7},
        {.begin = 4, .extent = 8, .before = 4, .after = 4},
        {.begin = 0, .extent = 8, .before = 8, .after = 1},
        {.begin = 0, .extent = 6, .before = 8, .after = 2},
    });

    class ml_engine : public ml::tests::engines {
      protected:
        template <typename WordType> auto check_joined(ml::dtype dtype) const -> void {
            const auto strides = std::array<std::uint64_t, 3>{408, 24, 1};
            auto words = std::vector<WordType>(16 * 408);
            std::ranges::iota(words, WordType{1});
            const auto whole = array_of<WordType>(dtype, {16, 17, 24}, words);

            auto order = ml::axes{0, 1, 2};
            do {
                const auto turned = ml::transpose(whole, order);
                for (const auto axis : {0, 1, 2}) {
                    for (const auto& [begin, extent, before, after] : joined_parts) {
                        SCOPED_TRACE(
                            std::format("{} in the order {}: {} from {} between {} and {} on axis {}", dtype,
                                        order, extent, begin, before, after, axis));
                        const auto zeros = [&](std::uint64_t width) -> ml::array {
                            auto extents = std::ranges::to<std::vector>(turned.shape().extents());
                            extents[axis] = width;
                            return ml::full(ml::shape{extents}, 0, dtype);
                        };
                        const auto part = ml::slice(turned, axis, {.begin = begin, .end = begin + extent});
                        const auto joined = ml::concatenate({zeros(before), part, zeros(after)}, axis);

                        auto expected = std::vector<WordType>(*joined.shape().elements());
                        for (auto i = 0uz; i < expected.size(); i++) {
                            auto rest = i;
                            auto from = 0uz;
                            auto inside = true;
                            for (const auto place : {2, 1, 0}) {
                                const auto length = joined.shape().extents()[place];
                                auto here = rest % length;
                                rest /= length;
                                if (place == axis) {
                                    inside = here >= before && here < before + extent;
                                    here += begin - before;
                                }
                                from += here * strides[order[place]];
                            }
                            expected[i] = inside ? words[from] : WordType{0};
                        }
                        EXPECT_EQ(values_of<WordType>(joined), expected);
                    }
                }
            } while (std::ranges::next_permutation(order).found);
        }
    };

    TEST_F(ml_engine, a_chain_over_16_mib_arrays_lives_in_two_buffers) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto start = floats({4 * mebibyte}, std::vector<float>(4 * mebibyte, 1.0F));
        const auto chained = [&](float step, std::size_t length) -> ml::array {
            auto chain = start;
            for (auto i = 0uz; i < length; i++) {
                chain = chain + step;
            }

            return chain;
        };

        auto chains = std::vector{chained(1.0F, 64)};
        ASSERT_TRUE(engine().evaluate(chains));
        EXPECT_LT(engine().memory().peak, 33 * mebibyte);
        EXPECT_LT(engine().memory().used, 33 * mebibyte);

        for (const auto step : {2.0F, 3.0F}) {
            chains.push_back(chained(step, 16));
            ASSERT_TRUE(engine().evaluate({chains.back()}));
        }

        for (const auto [chain, expected] : std::views::zip(chains, std::array{65.0F, 33.0F, 49.0F})) {
            const auto values = values_of<float>(chain);
            EXPECT_EQ(std::ranges::count(values, expected), std::ptrdiff_t{4 * mebibyte});
        }

        chains.clear();
        EXPECT_GT(engine().memory().spare, 48 * mebibyte);
        for (auto i = 0; i < 8; i++) {
            ASSERT_TRUE(engine().evaluate({floats({1}, {1.0F}) + 1.0F}));
        }
        EXPECT_LT(engine().memory().spare, mebibyte);

        const auto sized = [](std::uint64_t count) -> ml::array { return ml::full({count}, 1.0F) + 1.0F; };
        chains = {sized(6000), sized(4000), sized(6000)};
        const auto last = engine().evaluate(chains);
        ASSERT_TRUE(last) << last.error();
        EXPECT_TRUE(engine().wait(*last));
        const auto needed = engine().memory().used + engine().memory().spare;

        for (auto i = 0; i < 3; i++) {
            chains.erase(chains.begin());
        }
        chains.push_back(sized(4000));
        ASSERT_TRUE(engine().evaluate(chains));
        chains.append_range(std::array{sized(6000), sized(6000)});
        ASSERT_TRUE(engine().evaluate(chains));
        EXPECT_LT(engine().memory().used + engine().memory().spare, needed + 6000);
    }

    TEST_F(ml_engine, every_array_still_held_has_its_value_after_evaluate) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (auto round = 0; round < 2; round++) {
            const auto numbers = counted(1000, static_cast<float>(round));
            const auto start = floats({10, 100}, numbers);
            const auto held = start + 1.0F;
            const auto view = ml::transpose(held * 2.0F, {1, 0});

            auto result = ml::transpose(view, {1, 0});
            auto elsewhere = std::optional<ml::array>{};
            for (auto i = 0; i < 6; i++) {
                const auto step = result + held;
                elsewhere = step * 0.5F;
                result = step - 1.0F;
            }

            const auto first = engine().evaluate({result});
            ASSERT_TRUE(first) << first.error();

            EXPECT_TRUE(held.evaluated());
            EXPECT_TRUE(view.evaluated());
            EXPECT_FALSE(elsewhere->evaluated());
            EXPECT_TRUE(operation::of(*elsewhere).inputs().front().evaluated());
            EXPECT_TRUE(operation::of(result).inputs().empty());

            const auto aside = floats({3}, counted(3));
            ASSERT_TRUE(engine().evaluate({aside, held * 3.0F}));
            EXPECT_EQ(values_of<float>(aside), counted(3));

            const auto used = engine().memory().used;
            ASSERT_TRUE(engine().evaluate({result, held}));
            EXPECT_EQ(engine().memory().used, used);

            EXPECT_EQ(values_of<float>(start), numbers);
            EXPECT_EQ(values_of<float>(held),
                      mapped(numbers, [](float value) -> float { return value + 1.0F; }));
            EXPECT_EQ(values_of<float>(ml::transpose(view, {1, 0})),
                      mapped(numbers, [](float value) -> float { return 2.0F * (value + 1.0F); }));
            EXPECT_EQ(values_of<float>(result),
                      mapped(numbers, [](float value) -> float { return (8.0F * (value + 1.0F)) - 6.0F; }));
            EXPECT_EQ(values_of<float>(*elsewhere),
                      mapped(numbers, [](float value) -> float { return (4.0F * (value + 1.0F)) - 2.5F; }));
        }
    }

    TEST_F(ml_engine, views_are_free_and_a_reshape_copies_only_when_it_must) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto base = floats({4, 6}, counted(24)) + 0.0F;
        ASSERT_TRUE(engine().evaluate({base}));
        const auto one_buffer = engine().memory().used;

        const auto turned = ml::transpose(base, {1, 0});
        const auto split = ml::reshape(turned, {3, 2, 2, 2});
        const auto wide = ml::broadcast(ml::reshape(base, {4, 1, 6}), {2, 4, 3, 6});
        const auto apart = ml::detach(ml::reshape(base, {2, 12}));
        const auto rolled = ml::transpose(ml::reshape(base, {2, 3, 4}), {2, 0, 1});
        ASSERT_TRUE(engine().evaluate({turned, split, wide, apart, rolled}));

        EXPECT_EQ(engine().memory().used, one_buffer);
        EXPECT_EQ(engine().path(turned), std::nullopt);

        const auto flat = ml::reshape(turned, {24});
        const auto spread = ml::reshape(ml::broadcast(ml::reshape(base, {4, 1, 6}), {4, 2, 6}), {8, 6});
        ASSERT_TRUE(engine().evaluate({flat, spread}));

        EXPECT_GT(engine().memory().used, one_buffer);
        EXPECT_EQ(engine().path(flat), std::nullopt);

        auto by_column = std::vector<float>{};
        for (auto column = 0; column < 6; column++) {
            for (auto row = 0; row < 4; row++) {
                by_column.push_back(static_cast<float>((row * 6) + column));
            }
        }
        EXPECT_EQ(values_of<float>(turned), by_column);
        EXPECT_EQ(values_of<float>(split), by_column);
        EXPECT_EQ(values_of<float>(flat), by_column);
        EXPECT_EQ(values_of<float>(apart), counted(24));

        const auto repeated = values_of<float>(spread);
        const auto widened = values_of<float>(wide);
        const auto moved = values_of<float>(rolled);
        ASSERT_EQ(repeated.size(), 48U);
        ASSERT_EQ(widened.size(), 144U);
        ASSERT_EQ(moved.size(), 24U);
        for (auto i = 0uz; i < moved.size(); i++) {
            EXPECT_EQ(moved[i], static_cast<float>((i % 6 * 4) + (i / 6)));
        }
        for (auto i = 0uz; i < repeated.size(); i++) {
            EXPECT_EQ(repeated[i], static_cast<float>((i / 12 * 6) + (i % 6)));
        }
        for (auto i = 0uz; i < widened.size(); i++) {
            EXPECT_EQ(widened[i], static_cast<float>((i % 72 / 18 * 6) + (i % 6)));
        }
    }

    TEST_F(ml_engine, a_slice_is_free_and_a_concatenation_copies_once) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto base = floats({4, 6}, counted(24)) + 0.0F;
        ASSERT_TRUE(engine().evaluate({base}));
        engine().trim();
        const auto one_buffer = engine().memory().used;

        const auto rows = ml::slice(base, 0, {.begin = 1, .end = 4});
        const auto block = ml::slice(rows, 1, {.begin = 2, .end = 5});
        const auto turned = ml::slice(ml::transpose(block, {1, 0}), 0, {.begin = 1, .end = 3});
        const auto split = ml::slice(ml::reshape(rows, {3, 2, 3}), 1, {.begin = 1, .end = 2});
        ASSERT_TRUE(engine().evaluate({rows, block, turned, split}));
        EXPECT_EQ(engine().memory().used, one_buffer);
        EXPECT_EQ(engine().memory().spare, 0U);

        EXPECT_EQ(values_of<float>(rows), counted(18, 6.0F));
        EXPECT_EQ(values_of<float>(block),
                  (std::vector{8.0F, 9.0F, 10.0F, 14.0F, 15.0F, 16.0F, 20.0F, 21.0F, 22.0F}));
        EXPECT_EQ(values_of<float>(turned), (std::vector{9.0F, 15.0F, 21.0F, 10.0F, 16.0F, 22.0F}));
        EXPECT_EQ(values_of<float>(split),
                  (std::vector{9.0F, 10.0F, 11.0F, 15.0F, 16.0F, 17.0F, 21.0F, 22.0F, 23.0F}));

        const auto joined = ml::concatenate({rows, base}, 0);
        ASSERT_TRUE(engine().evaluate({joined}));
        EXPECT_EQ(engine().memory().used, 2 * one_buffer);
        EXPECT_EQ(engine().memory().spare, 0U);
        EXPECT_EQ(engine().path(joined), std::nullopt);

        check_joined<std::uint8_t>(ml::dtype::uint8);
        check_joined<std::uint16_t>(ml::dtype::uint16);
        check_joined<std::uint32_t>(ml::dtype::uint32);
        check_joined<std::uint64_t>(ml::dtype::uint64);
    }

    TEST_F(ml_engine, explain_lists_what_evaluate_would_compute) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto base = floats({2, 3}, counted(6)) + 1.0F;
        ASSERT_TRUE(engine().evaluate({base}));
        const auto used = engine().memory().used;

        const auto here = std::source_location::current();
        const auto product = ml::matmul(ml::transpose(base, {1, 0}), base, here);
        const auto joined = ml::concatenate({product, ml::full({1, 3}, 2)}, 0);
        const auto halves = ml::convert(joined, ml::dtype::float16);
        const auto total = ml::sum(ml::reshape(halves, {12}));
        const auto computed = std::vector{product, joined, halves, total};

        const auto steps = engine().explain({total});
        ASSERT_TRUE(steps) << steps.error();
        EXPECT_FALSE(total.evaluated());
        EXPECT_EQ(engine().memory().used, used);
        ASSERT_TRUE(engine().evaluate(computed));
        const auto names = std::vector<std::string>{"matmul", "concatenate", "convert", "sum"};
        ASSERT_EQ(steps->size(), names.size());
        for (const auto& [step, name, array] : std::views::zip(*steps, names, computed)) {
            EXPECT_EQ(step.operation, name);
            EXPECT_EQ(step.dtype, array.dtype());
            EXPECT_EQ(step.shape, array.shape());
            EXPECT_EQ(step.path, engine().path(array));
            EXPECT_EQ(step.kernel,
                      name == "matmul" ? std::optional{kernel_of_small_products()} : std::nullopt);
        }
        EXPECT_EQ(steps->front().location.line(), here.line());
        EXPECT_TRUE(engine().explain({total})->empty());
        static_assert(std::formattable<ml::path, char>);
        EXPECT_EQ(std::format("{} {} {}", ml::path::hardware, ml::path::generic, ml::path::converted),
                  "hardware generic converted");

        make_engine({without::float64});
        if (!ready()) {
            return;
        }

        const auto refused = ml::full({2}, 1, ml::dtype::float64) + 1;
        const auto explained = engine().explain({refused});
        const auto evaluated = engine().evaluate({refused});
        ASSERT_FALSE(explained);
        ASSERT_FALSE(evaluated);
        EXPECT_EQ(explained.error().code(), evaluated.error().code());
        EXPECT_EQ(explained.error().detail(), evaluated.error().detail());
    }

    TEST_F(ml_engine, a_failure_leaves_every_array_as_it_was) {
        make_engine({}, {.memory_limit = mebibyte});
        if (!ready()) {
            return;
        }

        const auto start = floats({1000}, counted(1000));
        const auto held = start * 2.0F;
        const auto result = (held + start) * held;

        const auto more_than_the_limit = ml::full({mebibyte}, 1.0F) + ml::max(result);
        const auto line_of_the_step = std::source_location::current().line() - 1;
        const auto failed = engine().evaluate({result, more_than_the_limit});
        ASSERT_TRUE(has_error(failed, out_of_memory));
        EXPECT_EQ(failed.error().location().line(), line_of_the_step);

        EXPECT_FALSE(held.evaluated());
        EXPECT_FALSE(result.evaluated());
        EXPECT_NE(std::any_cast<ml::detail::given_tensor>(&operation::output_of(start).value), nullptr);
        EXPECT_EQ(engine().memory().used, 0U);

        const auto larger = ml::broadcast(held, {1U << 30U, 1000}) + 1.0F;
        const auto line = std::source_location::current().line() - 1;
        const auto unbound = engine().evaluate({result, larger});
        ASSERT_TRUE(has_error(unbound, ml::error_code::too_large));
        EXPECT_EQ(unbound.error().location().line(), line);
        EXPECT_FALSE(result.evaluated());

        const auto unread = engine().read(ml::broadcast(held, {1U << 30U, 1000}));
        EXPECT_TRUE(has_error(unread, ml::error_code::too_large));

        const auto wrong = (held + floats({3}, counted(3))) * 2.0F;
        ASSERT_TRUE(wrong.error());
        const auto refused = engine().evaluate({result, wrong});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().detail(), wrong.error()->detail());
        EXPECT_EQ(refused.error().location().line(), wrong.error()->location().line());
        EXPECT_FALSE(engine().read(wrong));
        EXPECT_FALSE(result.evaluated());

        const auto done = engine().evaluate({result});
        ASSERT_TRUE(done) << done.error();
        EXPECT_EQ(values_of<float>(start), counted(1000));
        EXPECT_EQ(values_of<float>(result),
                  mapped(counted(1000), [](float value) -> float { return 6.0F * value * value; }));
    }

    TEST_F(ml_engine, a_failure_after_a_part_leaves_every_array_as_it_was) {
        constexpr auto size = std::uint64_t{128 * 1024};
        constexpr auto most_before = 24;
        constexpr auto steps_after = 20;
        using reader = std::function<auto(const ml::array& given)->ml::array>;
        const auto writes_over = reader{[](const ml::array& given) -> ml::array { return given * 2.0F; }};
        const auto reads_last = reader{[](const ml::array& given) -> ml::array { return ml::max(given); }};
        const auto numbers = counted(size);

        for (const auto& [overwrites_freed, read, stride] : {
                 std::tuple{false, writes_over, 1},
                 std::tuple{true, writes_over, 8},
                 std::tuple{true, reads_last, 8},
             }) {
            make_engine({}, {
                                .fuse = false,
                                .memory_limit = 8 * mebibyte,
                                .overwrite_freed = overwrites_freed,
                            });
            if (!ready()) {
                return;
            }

            for (auto before = 0; before <= most_before; before += stride) {
                SCOPED_TRACE(std::format("{} steps before it, freed memory is {}written over", before,
                                         overwrites_freed ? "" : "not "));
                auto given = std::optional{floats({size}, numbers) + 0.0F};
                ASSERT_TRUE(engine().evaluate({*given}));

                auto count = floats({1}, {0.0F});
                const auto count_on = [&](std::int32_t steps) -> void {
                    for (auto i = 0; i < steps; i++) {
                        count = count + 1.0F;
                    }
                };
                count_on(before);
                const auto taken = read(*given);
                given.reset();
                count_on(steps_after);
                const auto result = taken + count;
                const auto more_than_the_limit = ml::full({4 * mebibyte}, 1.0F) + count;

                const auto failed = engine().evaluate({result, more_than_the_limit});
                ASSERT_TRUE(has_error(failed, out_of_memory));
                EXPECT_FALSE(result.evaluated());

                const auto added = static_cast<float>(before + steps_after);
                const auto expected = mapped(counted(*result.shape().elements()), [&](float value) -> float {
                    return added +
                           (result.shape() == ml::shape{size} ? value * 2.0F : static_cast<float>(size - 1));
                });
                EXPECT_EQ(values_of<float>(result), expected);
            }
        }
    }

    TEST_F(ml_engine, a_value_of_another_engine_is_refused) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto other = another_engine();
        const auto theirs = floats({4}, counted(4)) * 2.0F;
        ASSERT_TRUE(other.evaluate({theirs}));

        const auto ours = floats({4}, counted(4, 1.0F));
        for (const auto& mixed : {ours + theirs, theirs}) {
            EXPECT_TRUE(has_error(engine().evaluate({mixed}), ml::error_code::invalid_argument));
            EXPECT_FALSE(engine().read(mixed));
        }

        EXPECT_EQ(values_of<float>(ours), counted(4, 1.0F));
        EXPECT_EQ(engine().memory().peak, 0U);
        EXPECT_EQ(std::ranges::to<std::vector>(*other.read(theirs)->values<float>()),
                  (std::vector{0.0F, 2.0F, 4.0F, 6.0F}));
    }

    TEST_F(ml_engine, an_array_changed_in_place_is_evaluated_alone_or_among_parameters) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto weight = floats({3}, {2, 4, 8});
        const auto before = weight;
        weight += 2;
        weight *= before;
        weight -= 4;
        weight /= 2;

        const auto alone = engine().evaluate(weight);
        ASSERT_TRUE(alone) << alone.error();
        EXPECT_TRUE(weight.evaluated());
        EXPECT_EQ(values_of<float>(weight), (std::vector{2.0F, 10.0F, 38.0F}));
        EXPECT_EQ(values_of<float>(before), (std::vector{2.0F, 4.0F, 8.0F}));

        auto bias = before + weight;
        auto scale = before * weight;
        const auto among = engine().evaluate({{"bias", bias}, {"scale", scale}});
        ASSERT_TRUE(among) << among.error();
        EXPECT_TRUE(bias.evaluated() && scale.evaluated());

        auto counts = ml::full({3}, 1, ml::dtype::uint8);
        const auto line = std::source_location::current().line() + 1;
        counts += weight;
        ASSERT_TRUE(has_error(counts, ml::error_code::shape_mismatch));
        EXPECT_EQ(counts.error()->location().line(), line);
        EXPECT_STREQ(counts.error()->location().file_name(), std::source_location::current().file_name());
    }

    TEST_F(ml_engine, two_threads_evaluate_on_one_engine) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto rounds = 100uz;
        const auto numbers = counted(64);
        const auto evaluated = floats({64}, numbers) + 0.0F;
        ASSERT_TRUE(engine().evaluate({evaluated}));

        auto fresh = std::vector<ml::array>{};
        for (auto i = 0uz; i < rounds; i++) {
            fresh.push_back(floats({64}, numbers));
        }

        auto gate = std::barrier{2};
        const auto work = [&](float factor, bool evaluates, std::size_t& right) -> void {
            const auto expected = mapped(
                numbers, [&](float value) -> float { return ((factor + 1.0F) * value) + (4.0F * factor); });

            for (const auto& leaf : fresh) {
                auto value = (evaluated * factor) + leaf;
                for (auto i = 0; i < 4; i++) {
                    value = value + factor;
                }

                gate.arrive_and_wait();
                const auto done = !evaluates || engine().evaluate({value});
                const auto read = engine().read(value);
                if (done && read && std::ranges::equal(*read->values<float>(), expected)) {
                    right++;
                }
            }
        };

        auto right = std::array<std::size_t, 2>{};
        {
            const auto first = std::jthread{[&] -> void { work(2.0F, true, right[0]); }};
            const auto second = std::jthread{[&] -> void { work(5.0F, false, right[1]); }};
        }

        EXPECT_EQ(right[0], rounds);
        EXPECT_EQ(right[1], rounds);
        EXPECT_EQ(values_of<float>(fresh.back()), numbers);
        EXPECT_EQ(engine().memory().used, (computes_at_once ? 1 : rounds + 1) * 64 * sizeof(float));
    }
} // namespace
