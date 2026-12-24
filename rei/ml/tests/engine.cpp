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
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"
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

        [[nodiscard]] auto image_of(gpu::vk::format format, gpu::vk::extent extent,
                                    std::span<const std::byte> texels) const -> gpu::vk::image {
            auto image = gpu::vk::image::make(device(), {
                                                            .format = format,
                                                            .extent = extent,
                                                            .usage = gpu::vk::image_usage::sampled |
                                                                     gpu::vk::image_usage::transfer_src |
                                                                     gpu::vk::image_usage::transfer_dst,
                                                        });
            EXPECT_TRUE(image) << image.error();

            auto commands = device().queue().record("texels");
            commands.upload(*image, texels);
            const auto uploaded = device().queue().submit(std::move(commands));
            EXPECT_TRUE(uploaded) << uploaded.error();

            return std::move(*image);
        }

        [[nodiscard]] auto keep_graphics_busy(std::uint32_t copies = 32) const -> gpu::vk::ticket {
            const auto block =
                gpu::vk::buffer::make(device(), {
                                                    .size = 128 * mebibyte,
                                                    .usage = gpu::vk::buffer_usage::transfer_src |
                                                             gpu::vk::buffer_usage::transfer_dst,
                                                });
            EXPECT_TRUE(block) << block.error();

            auto commands = device().queue().record("busy");
            for (auto i = 0U; i < copies; i++) {
                commands.copy(*block, *block, {.destination_offset = 64 * mebibyte, .size = 64 * mebibyte});
            }
            const auto busy = device().queue().submit(std::move(commands));
            EXPECT_TRUE(busy) << busy.error();

            return *busy;
        }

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
        const auto first = engine().evaluate(chains);
        ASSERT_TRUE(first) << first.error();
        EXPECT_LT(engine().memory().peak, 33 * mebibyte);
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
            EXPECT_EQ(step.kernel, name == "matmul" ? std::optional{std::string_view{name}} : std::nullopt);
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
            make_engine({}, {.fuse = false, .overwrite_freed = overwrites_freed});
            if (!ready()) {
                return;
            }

            for (auto before = 0; before <= most_before; before += stride) {
                SCOPED_TRACE(std::format("{} steps before it, freed memory is {}written over", before,
                                         overwrites_freed ? "" : "not "));
                auto given = std::optional{floats({size}, numbers) + 0.0F};
                const auto begun = engine().evaluate({*given});
                ASSERT_TRUE(begun) << begun.error();

                auto count = floats({1}, {0.0F});
                const auto count_on = [&](int steps) -> void {
                    for (auto i = 0; i < steps; i++) {
                        count = count + 1.0F;
                    }
                };
                count_on(before);
                const auto taken = read(*given);
                given.reset();
                count_on(steps_after);
                const auto result = taken + count;
                const auto broken = ml::run({.source = std::vector<std::uint32_t>{1, 2, 3}, .name = "broken"},
                                            {count}, {{.dtype = ml::dtype::float32, .shape = {1}}});

                const auto failed = engine().evaluate({result, broken.front()});
                ASSERT_FALSE(failed);
                EXPECT_TRUE(failed.error().detail().starts_with("broken of ")) << failed.error();
                EXPECT_FALSE(result.evaluated());
                const auto sent = engine().evaluate({floats({1}, {0.0F})});
                ASSERT_TRUE(sent) << sent.error();
                EXPECT_TRUE(before < most_before || sent->value > begun->value + 1);

                const auto added = static_cast<float>(before + steps_after);
                const auto expected = mapped(counted(*result.shape().elements()), [&](float value) -> float {
                    return added +
                           (result.shape() == ml::shape{size} ? value * 2.0F : static_cast<float>(size - 1));
                });
                EXPECT_EQ(values_of<float>(result), expected);
            }
        }
    }

    TEST_F(ml_engine, evaluations_that_failed_after_a_part_are_waited_for_too) {
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        auto count = floats({1}, {0.0F});
        for (auto i = 0; i < 12; i++) {
            count = count + 1.0F;
        }
        const auto broken = ml::run({.source = std::vector<std::uint32_t>{1, 2, 3}, .name = "broken"},
                                    {count}, {{.dtype = ml::dtype::float32, .shape = {1}}});
        ASSERT_FALSE(engine().evaluate({broken.front()}));

        const auto busy = keep_graphics_busy(128);
        EXPECT_FALSE(engine().evaluate({broken.front()}, {busy}));
        EXPECT_FALSE(engine().evaluate({broken.front()}, {busy}));
        ASSERT_TRUE(engine().evaluate({count}));
        EXPECT_TRUE(device().done(busy));
        EXPECT_EQ(values_of<float>(count), std::vector{12.0F});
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

    TEST_F(ml_engine, an_image_becomes_an_array_and_goes_back_to_one) {
        make_engine();
        if (!ready()) {
            return;
        }

        struct layout {
            gpu::vk::format format;
            ml::dtype dtype;
            std::uint64_t channels;
        };
        const auto extent = gpu::vk::extent{.width = 5, .height = 3};
        auto numbers = std::vector<std::uint8_t>(240);
        std::ranges::iota(numbers, std::uint8_t{1});
        const auto bytes = std::as_bytes(std::span{numbers});
        for (const auto& [format, dtype, channels] : std::vector<layout>{
                 {.format = gpu::vk::format::r8_unorm, .dtype = ml::dtype::uint8, .channels = 1},
                 {.format = gpu::vk::format::b8g8r8a8_srgb, .dtype = ml::dtype::uint8, .channels = 4},
                 {.format = gpu::vk::format::r16g16_uint, .dtype = ml::dtype::uint16, .channels = 2},
                 {.format = gpu::vk::format::r16g16b16a16_sfloat, .dtype = ml::dtype::float16, .channels = 4},
                 {.format = gpu::vk::format::r32g32b32a32_sfloat, .dtype = ml::dtype::float32, .channels = 4},
             }) {
            const auto texels = bytes.first(15 * channels * ml::bits(dtype) / 8);
            const auto array = engine().from_image(image_of(format, extent, texels));
            EXPECT_EQ(array.dtype(), dtype);
            EXPECT_EQ(array.shape(), (ml::shape{3, 5, channels}));
            const auto read = engine().read(array);
            ASSERT_TRUE(read) << read.error();
            EXPECT_TRUE(std::ranges::equal(read->bytes(), texels));
        }

        numbers.resize(60);
        const auto host = array_of<std::uint8_t>(ml::dtype::uint8, {3, 5, 4}, numbers);
        const auto values = ml::convert(host, ml::dtype::float32);
        const auto turned = ml::convert(ml::transpose(values, {1, 0, 2}), ml::dtype::uint8);
        const auto padded = ml::concatenate(
            {
                ml::full({22}, 0, ml::dtype::uint8),
                ml::reshape(host, {60}),
                ml::full({2}, 0, ml::dtype::uint8),
                ml::reshape(host, {60}),
            },
            0);
        const auto part = [&](std::uint64_t begin) -> ml::array {
            return ml::reshape(ml::slice(padded, 0, {.begin = begin, .end = begin + 60}), {3, 5, 4});
        };
        auto buffer = gpu::vk::buffer::make(device(), {
                                                          .size = 60,
                                                          .usage = gpu::vk::buffer_usage::storage_buffer,
                                                          .host = gpu::vk::host_access::write,
                                                      });
        ASSERT_TRUE(buffer) << buffer.error();
        ASSERT_TRUE(buffer->write(std::as_bytes(std::span{numbers})));
        const auto wrapped = engine().wrap(std::make_shared<const gpu::vk::buffer>(std::move(*buffer)),
                                           ml::dtype::uint8, {3, 5, 4});

        const auto nothing = std::vector<std::uint8_t>(60);
        for (const auto& texels : {
                 host,
                 ml::convert(values, ml::dtype::uint8),
                 ml::transpose(turned, {1, 0, 2}),
                 part(22),
                 part(84),
                 wrapped,
             }) {
            const auto image =
                image_of(gpu::vk::format::r8g8b8a8_unorm, extent, std::as_bytes(std::span{nothing}));
            const auto copied = engine().to_image(texels, image);
            ASSERT_TRUE(copied) << copied.error();
            EXPECT_EQ(values_of<std::uint8_t>(engine().from_image(image)), numbers);
        }

        const auto image =
            image_of(gpu::vk::format::r8g8b8a8_unorm, extent, std::as_bytes(std::span{nothing}));
        EXPECT_FALSE(engine().to_image(values, image));
        EXPECT_FALSE(engine().to_image(turned, image));
        for (const auto& options : std::vector<gpu::vk::image_options>{
                 {
                     .format = gpu::vk::format::d16_unorm,
                     .extent = extent,
                     .usage = gpu::vk::image_usage::transfer_src | gpu::vk::image_usage::sampled,
                 },
                 {
                     .format = gpu::vk::format::r8_unorm,
                     .extent = extent,
                     .usage = gpu::vk::image_usage::transfer_src | gpu::vk::image_usage::sampled,
                     .array_layers = 2,
                 },
                 {
                     .format = gpu::vk::format::r8_unorm,
                     .extent = extent,
                     .usage = gpu::vk::image_usage::sampled,
                 },
             }) {
            const auto unreadable = gpu::vk::image::make(device(), options);
            ASSERT_TRUE(unreadable) << unreadable.error();
            const auto refused = engine().from_image(*unreadable);
            const auto line = std::source_location::current().line() - 1;
            ASSERT_TRUE(refused.error());
            EXPECT_EQ(refused.error()->location().line(), line);
        }
    }

    TEST_F(ml_engine, a_buffer_is_lent_again_only_after_its_image_copy) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto side = 512U;
        constexpr auto count = side * side;
        const auto sevens = std::vector<std::uint8_t>(4 * count, 7);
        const auto image = image_of(gpu::vk::format::r8g8b8a8_unorm, {.width = side, .height = side},
                                    std::as_bytes(std::span{sevens}));
        const auto plus = [](float value) -> ml::array { return ml::full({side, side}, 1.0F) + value; };
        ASSERT_TRUE(engine().evaluate({plus(1.0F), ml::convert(plus(1.0F), ml::dtype::uint8)}));

        const auto make_graphics_late = [&] -> void {
            engine().trim();
            static_cast<void>(keep_graphics_busy());
        };

        make_graphics_late();
        EXPECT_FALSE(engine().from_image(image).error());
        const auto after_dead_array = plus(2.0F);
        ASSERT_TRUE(engine().evaluate({after_dead_array}));
        ASSERT_TRUE(device().wait_idle());
        EXPECT_EQ(values_of<float>(after_dead_array), std::vector<float>(count, 3.0F));

        make_graphics_late();
        ASSERT_TRUE(engine().to_image(ml::convert(ml::full({side, side, 4}, 5.0F), ml::dtype::uint8), image));
        ASSERT_TRUE(engine().evaluate({plus(4.0F)}));
        EXPECT_EQ(values_of<std::uint8_t>(engine().from_image(image)),
                  std::vector<std::uint8_t>(4 * count, 5));

        make_graphics_late();
        EXPECT_EQ(values_of<float>(ml::convert(engine().from_image(image), ml::dtype::float32)),
                  std::vector<float>(4 * count, 5.0F));

        const auto other = image_of(gpu::vk::format::r8g8b8a8_unorm, {.width = side, .height = side},
                                    std::as_bytes(std::span{sevens}));
        const auto early = engine().from_image(image);
        make_graphics_late();
        const auto late = engine().from_image(other);
        EXPECT_EQ(values_of<std::uint8_t>((early * 10) + late), std::vector<std::uint8_t>(4 * count, 57));

        engine().trim();
        auto read_late = std::optional{plus(8.0F)};
        ASSERT_TRUE(engine().evaluate({*read_late}));
        auto slow = ml::full({4 * mebibyte}, 0.0F);
        for (auto i = 0; i < 64; i++) {
            slow = slow + 1.0F;
        }
        const auto result = *read_late + ml::max(slow);
        ASSERT_TRUE(engine().evaluate({result}));
        read_late.reset();
        ASSERT_TRUE(engine().evaluate({ml::full({2}, 1.0F) + 1.0F}));
        const auto texels = engine().from_image(image);
        EXPECT_EQ(values_of<float>(result), std::vector<float>(count, 73.0F));
        EXPECT_EQ(values_of<std::uint8_t>(texels), std::vector<std::uint8_t>(4 * count, 5));
    }

    TEST_F(ml_engine, the_first_part_of_an_evaluation_waits_for_what_fills_its_buffers) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto side = 512U;
        const auto fives = std::vector<float>(side * side, 5.0F);
        const auto expected = std::vector<float>(side * side, 25.0F);
        const auto count_on = [](ml::array value) -> ml::array {
            for (auto i = 0; i < 20; i++) {
                value = ml::transpose(value, {1, 0}) + 1.0F;
            }
            return value;
        };

        const auto image = image_of(gpu::vk::format::r32_sfloat, {.width = side, .height = side},
                                    std::as_bytes(std::span{fives}));
        static_cast<void>(keep_graphics_busy());
        const auto of_image = count_on(ml::reshape(engine().from_image(image), {side, side}));
        EXPECT_EQ(values_of<float>(of_image), expected);

        auto made = gpu::vk::buffer::make(device(), {
                                                        .size = std::span{fives}.size_bytes(),
                                                        .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                 gpu::vk::buffer_usage::transfer_dst,
                                                    });
        ASSERT_TRUE(made) << made.error();
        const auto buffer = std::make_shared<const gpu::vk::buffer>(std::move(*made));
        static_cast<void>(keep_graphics_busy());
        auto commands = device().queue().record("fill");
        commands.upload(*buffer, std::as_bytes(std::span{fives}));
        const auto filled = device().queue().submit(std::move(commands));
        ASSERT_TRUE(filled) << filled.error();
        const auto of_buffer = count_on(engine().wrap(buffer, ml::dtype::float32, {side, side}));
        ASSERT_TRUE(engine().evaluate({of_buffer}, {*filled}));
        EXPECT_EQ(values_of<float>(of_buffer), expected);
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
