#include <algorithm>
#include <any>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/engine.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using ml::detail::operation;

    constexpr auto mebibyte = std::uint64_t{1024 * 1024};
    constexpr auto never_issued = gpu::vk::ticket{.queue = 0, .value = 1'000'000};

    auto counted(std::size_t count, float first = 0.0F) -> std::vector<float> {
        return std::views::iota(0uz, count) | std::views::transform([&](std::size_t index) -> float {
                   return first + static_cast<float>(index);
               }) |
               std::ranges::to<std::vector>();
    }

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
        static auto floats(ml::shape shape, const std::vector<float>& values) -> ml::array {
            return array_of<float>(ml::dtype::float32, std::move(shape), values);
        }

        template <typename WordType> auto check_joined(ml::dtype dtype) const -> void {
            const auto strides = std::array<std::uint64_t, 3>{408, 24, 1};
            auto words = std::vector<WordType>(16 * 408);
            std::iota(words.begin(), words.end(), WordType{1});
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

    TEST_F(ml_engine, a_chain_over_16_mib_arrays_lives_in_three_buffers) {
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
        const auto first = engine().evaluate(chains);
        ASSERT_TRUE(first) << first.error();
        EXPECT_LT(engine().memory().peak, 50 * mebibyte);
        EXPECT_LT(engine().memory().used, 33 * mebibyte);

        for (const auto step : {2.0F, 3.0F}) {
            chains.push_back(chained(step, 16));
            ASSERT_TRUE(engine().evaluate({chains.back()}));
        }
        EXPECT_TRUE(device().done(*first));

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
        ASSERT_TRUE(engine().evaluate(chains));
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

            const auto done = engine().evaluate({});
            const auto again = engine().evaluate({result, held});
            ASSERT_TRUE(again) << again.error();
            EXPECT_EQ(again->value, done->value);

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
        make_engine({gpu::vk::feature::shader_float64});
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
        }
        EXPECT_EQ(steps->front().location.line(), here.line());
        EXPECT_TRUE(engine().explain({total})->empty());

        const auto refused = ml::full({2}, 1, ml::dtype::float64) + 1;
        const auto explained = engine().explain({refused});
        const auto evaluated = engine().evaluate({refused});
        ASSERT_FALSE(explained);
        ASSERT_FALSE(evaluated);
        EXPECT_EQ(explained.error().code(), evaluated.error().code());
        EXPECT_EQ(explained.error().detail(), evaluated.error().detail());
    }

    TEST_F(ml_engine, a_failure_leaves_every_array_as_it_was) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto start = floats({1000}, counted(1000));
        const auto held = start * 2.0F;
        const auto result = (held + start) * held;

        const auto failed = engine().evaluate({result}, {never_issued});
        ASSERT_FALSE(failed);
        EXPECT_EQ(failed.error().code(), gpu::vk::error_code::invalid_argument);

        EXPECT_FALSE(held.evaluated());
        EXPECT_FALSE(result.evaluated());
        EXPECT_NE(std::any_cast<ml::tensor>(&operation::output_of(start).value), nullptr);
        EXPECT_EQ(engine().memory().used, 0U);

        const auto larger = ml::broadcast(held, {1U << 24U, 1000}) + 1.0F;
        const auto line = std::source_location::current().line() - 1;
        const auto unbound = engine().evaluate({result, larger});
        ASSERT_FALSE(unbound);
        EXPECT_EQ(unbound.error().code(), ml::error_code::too_large);
        EXPECT_EQ(unbound.error().location().line(), line);
        EXPECT_FALSE(result.evaluated());

        const auto unread = engine().read(ml::broadcast(held, {1U << 24U, 1000}));
        ASSERT_FALSE(unread);
        EXPECT_EQ(unread.error().code(), ml::error_code::too_large);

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

    TEST_F(ml_engine, a_value_of_another_engine_is_refused) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto other = ml::vk::engine::make(device());
        ASSERT_TRUE(other) << other.error();

        const auto theirs = floats({4}, counted(4)) * 2.0F;
        ASSERT_TRUE(other->evaluate({theirs}));

        const auto ours = floats({4}, counted(4, 1.0F));
        for (const auto& mixed : {ours + theirs, theirs}) {
            const auto refused = engine().evaluate({mixed});
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), ml::error_code::invalid_argument);
            EXPECT_FALSE(engine().read(mixed));
        }

        EXPECT_EQ(values_of<float>(ours), counted(4, 1.0F));
        EXPECT_EQ(engine().memory().peak, 0U);
        EXPECT_EQ(std::ranges::to<std::vector>(*other->read(theirs)->values<float>()),
                  (std::vector{0.0F, 2.0F, 4.0F, 6.0F}));
    }

    TEST_F(ml_engine, a_buffer_that_cannot_be_read_is_refused_at_the_callers_line) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto elsewhere = gpu::vk::device::make(device().instance());
        ASSERT_TRUE(elsewhere) << elsewhere.error();
        const auto buffer_of = [](const gpu::vk::device& owner,
                                  gpu::vk::buffer_usage usage) -> std::shared_ptr<const gpu::vk::buffer> {
            auto made = gpu::vk::buffer::make(owner, {.size = 16, .usage = usage});
            EXPECT_TRUE(made) << made.error();
            return made ? std::make_shared<const gpu::vk::buffer>(std::move(*made)) : nullptr;
        };

        for (const auto& [buffer, reason] : {
                 std::pair{buffer_of(device(), gpu::vk::buffer_usage::transfer_dst), "storage_buffer"},
                 std::pair{buffer_of(*elsewhere, gpu::vk::buffer_usage::storage_buffer), "another device"},
             }) {
            const auto refused = engine().wrap(buffer, ml::dtype::float32, {4});
            const auto line = std::source_location::current().line() - 1;
            ASSERT_TRUE(refused.error());
            EXPECT_EQ(refused.error()->code(), ml::error_code::invalid_argument);
            EXPECT_TRUE(refused.error()->detail().contains(reason)) << refused.error()->detail();
            EXPECT_EQ(refused.error()->location().line(), line);
            EXPECT_FALSE(engine().evaluate({refused + 1.0F}));
        }
        EXPECT_FALSE(
            engine()
                .wrap(buffer_of(device(), gpu::vk::buffer_usage::storage_buffer), ml::dtype::float32, {4})
                .error());
        EXPECT_EQ(std::format("{} {} {}", ml::path::hardware, ml::path::generic, ml::path::converted),
                  "hardware generic converted");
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
        EXPECT_EQ(engine().memory().used, (rounds + 1) * 64 * sizeof(float));
    }

    TEST_F(ml_engine, a_wrapped_buffer_is_read_after_the_work_that_fills_it) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto numbers = counted(256);
        auto made = gpu::vk::buffer::make(device(), {
                                                        .size = 1024,
                                                        .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                 gpu::vk::buffer_usage::transfer_dst,
                                                    });
        ASSERT_TRUE(made) << made.error();
        const auto buffer = std::make_shared<const gpu::vk::buffer>(std::move(*made));

        const auto wrapped = engine().wrap(buffer, ml::dtype::float32, {4, 50}, 20);
        ASSERT_FALSE(wrapped.error());

        auto commands = device().queue().record("fill");
        commands.upload(*buffer, std::as_bytes(std::span{numbers}));
        const auto filled = device().queue().submit(std::move(commands));
        ASSERT_TRUE(filled) << filled.error();

        const auto doubled = ml::transpose(wrapped, {1, 0}) * 2.0F;
        EXPECT_FALSE(engine().evaluate({doubled}, {never_issued}));
        EXPECT_FALSE(engine().evaluate({wrapped}, {never_issued}));
        const auto done = engine().evaluate({doubled}, {*filled});
        ASSERT_TRUE(done) << done.error();

        const auto read = values_of<float>(doubled);
        ASSERT_EQ(read.size(), 200U);
        for (auto i = 0uz; i < read.size(); i++) {
            EXPECT_EQ(read[i], 2.0F * static_cast<float>(5 + (i % 4 * 50) + (i / 4)));
        }
        EXPECT_EQ(values_of<float>(wrapped), counted(200, 5.0F));
        EXPECT_EQ(values_of<float>(ml::reshape(wrapped, {200})), counted(200, 5.0F));

        for (const auto& wrong : {
                 engine().wrap(buffer, ml::dtype::float32, {4, 50}, 22),
                 engine().wrap(buffer, ml::dtype::float32, {4, 50}, 228),
                 engine().wrap(nullptr, ml::dtype::float32, {4, 50}),
             }) {
            EXPECT_TRUE(wrong.error());
        }

        if (const auto most = device().limits().maxStorageBufferRange; most <= 128 * mebibyte) {
            auto large = gpu::vk::buffer::make(
                device(), {.size = most + 64, .usage = gpu::vk::buffer_usage::storage_buffer});
            ASSERT_TRUE(large) << large.error();

            const auto over = engine().wrap(std::make_shared<const gpu::vk::buffer>(std::move(*large)),
                                            ml::dtype::float32, {most / 4}, 4);
            ASSERT_TRUE(over.error());
            EXPECT_EQ(over.error()->code(), ml::error_code::too_large);
        }
    }

    TEST_F(ml_engine, works_on_the_compute_queue_where_there_is_one) {
        make_engine();
        if (!ready()) {
            return;
        }
        if (!device().compute_queue()) {
            GTEST_SKIP() << "the device has no queue of its own for compute";
        }

        const auto start = floats({64, 64}, counted(4096));
        const auto result = ml::reshape(ml::transpose(start, {1, 0}), {4096}) + 1.0F;

        const auto done = engine().evaluate({result});
        ASSERT_TRUE(done) << done.error();
        EXPECT_NE(done->queue, 0U);

        const auto read = values_of<float>(result);
        ASSERT_EQ(read.size(), 4096U);
        for (auto i = 0uz; i < read.size(); i++) {
            EXPECT_EQ(read[i], static_cast<float>((i % 64 * 64) + (i / 64) + 1));
        }
    }
} // namespace
