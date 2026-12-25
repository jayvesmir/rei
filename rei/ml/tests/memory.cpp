#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <source_location>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/shaders/divide.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/engine.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace backend = ml::backend;

    constexpr auto mebibyte = std::uint64_t{1024 * 1024};
    constexpr auto never_issued = gpu::vk::ticket{.queue = 0, .value = 1'000'000};
    constexpr auto limits = backend::buffer_limits{.bound = 64 * mebibyte, .allocated = 64 * mebibyte};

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

        static auto turned_often(ml::array value, std::size_t count) -> ml::array {
            for (auto i = 0uz; i < count; i++) {
                value = ml::tanh(ml::transpose(value, {1, 0}));
            }

            return value;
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

        static auto mixed(std::mt19937& random, const std::vector<ml::array>& arrays) -> ml::array {
            const auto& left = arrays[random() % arrays.size()];
            const auto& right = arrays[random() % arrays.size()];
            switch (random() % 7) {
            case 0:
                return left + right;
            case 1:
                return left * ml::transpose(right, {1, 0});
            case 2:
                return ml::tanh(left);
            case 3:
                return ml::transpose(left, {1, 0});
            case 4:
                return ml::concatenate(
                    {
                        ml::slice(left, 0, {.begin = 0, .end = 128}),
                        ml::slice(right, 0, {.begin = 128, .end = 512}),
                    },
                    0);
            case 5:
                return ml::reshape(ml::reshape(ml::transpose(left, {1, 0}), {1024, 256}), large);
            default:
                return ml::select(left < right, right, left);
            }
        }

        static auto left_in_memory(std::uint64_t count) -> ml::array {
            const auto freed = ml::reshape(ml::full({count}, 3.0F) + 1.0F, {1, count});
            const auto numbers = ml::convert(ml::broadcast(ml::sum(freed), {1, 4}), ml::dtype::uint32);
            const auto constants = shaders::divide::constants{.count = 4, .divisor = 1};
            const auto results = ml::run(
                {
                    .source = std::ranges::to<std::vector>(shaders::divide::spirv),
                    .constants = std::ranges::to<std::vector>(std::as_bytes(std::span{&constants, 1})),
                },
                {numbers},
                {
                    {.dtype = ml::dtype::uint32, .shape = {count}},
                    {.dtype = ml::dtype::uint32, .shape = {count}},
                    {.dtype = ml::dtype::uint32, .shape = {1}, .zeroed = true},
                });

            return ml::slice(results.front(), 0, {.begin = 100, .end = 110}) + 0;
        }

        static auto check_every_read(const backend::plan& plan, const backend::memory_plan& memory) -> void {
            auto held = std::vector<std::optional<std::size_t>>(memory.regions.size());
            auto written = std::vector<std::size_t>(plan.order.size());
            const auto expect_there = [&](std::size_t index) -> void {
                EXPECT_EQ(held[memory.places[index]->region], written[index]) << "array " << index;
            };
            const auto meet = [](const backend::region& left, const backend::region& right) -> bool {
                return left.planned_at && right.planned_at &&
                       *left.planned_at < *right.planned_at + right.size &&
                       *right.planned_at < *left.planned_at + left.size;
            };

            for (auto index = 0uz; index < plan.order.size(); index++) {
                if (!memory.places[index]) {
                    continue;
                }

                const auto& reads = plan.steps[index].reads;
                std::ranges::for_each(reads, expect_there);
                if (!reads.empty() && !std::ranges::contains(memory.computed, index)) {
                    written[index] = written[reads.front()];
                    continue;
                }

                const auto region = memory.places[index]->region;
                for (auto other = 0uz; other < held.size(); other++) {
                    if (meet(memory.regions[other], memory.regions[region])) {
                        held[other].reset();
                    }
                }
                held[region] = written[index] = index;
                for (const auto& [freed, content] : std::views::zip(memory.regions, held)) {
                    if (freed.freed_after == index) {
                        content.reset();
                    }
                }
            }
            for (auto index = 0uz; index < plan.order.size(); index++) {
                if (plan.steps[index].held && memory.places[index]) {
                    expect_there(index);
                }
            }
        }
    };

    TEST_F(ml_memory, places_never_meet_while_both_are_alive) {
        auto random = std::mt19937{1};
        for (auto round = 0; round < 50; round++) {
            auto claims = std::vector<backend::claim>{};
            for (auto i = 0; i < 60; i++) {
                const auto first = static_cast<std::uint32_t>(random() % 40);
                claims.push_back({
                    .size = 1 + (random() % 700),
                    .first = first,
                    .last = first + static_cast<std::uint32_t>(random() % 12),
                });
            }

            const auto [offsets, size] = backend::placed(claims, 2048);
            for (auto i = 0uz; i < claims.size(); i++) {
                EXPECT_LE(offsets[i] + claims[i].size, size);
                for (auto j = 0uz; j < i; j++) {
                    const auto one_ends_first =
                        claims[i].last < claims[j].first || claims[j].last < claims[i].first;
                    const auto one_ends_below = offsets[i] + claims[i].size <= offsets[j] ||
                                                offsets[j] + claims[j].size <= offsets[i];
                    EXPECT_TRUE(one_ends_first || one_ends_below) << i << " and " << j;
                }
            }
        }

        for (auto round = 0; round < 30; round++) {
            SCOPED_TRACE(round);
            auto arrays = std::vector{leaf(large), leaf(large), leaf(large)};
            for (auto i = 0; i < 50; i++) {
                auto made = mixed(random, arrays);
                if (arrays.size() < 5) {
                    arrays.push_back(std::move(made));
                } else {
                    arrays[random() % arrays.size()] = std::move(made);
                }
            }

            const auto plan = backend::plan_of(arrays);
            const auto memory = backend::plan_memory(plan, limits);
            ASSERT_TRUE(memory) << memory.error();
            check_every_read(plan, *memory);
        }

        const auto chain = turned_often(leaf(large), 10);
        const auto taking_turns = backend::plan_memory(backend::plan_of({&chain, 1}), limits);
        ASSERT_TRUE(taking_turns) << taking_turns.error();
        EXPECT_EQ(taking_turns->workspace, 2 * mebibyte);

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

    TEST_F(ml_memory, the_largest_lie_lowest_and_never_across_a_block) {
        const auto [offsets, size] = backend::placed(std::to_array<backend::claim>({
                                                         {.size = 80, .first = 2, .last = 9},
                                                         {.size = 81, .first = 2, .last = 9},
                                                         {.size = 120, .first = 2, .last = 9},
                                                         {.size = 150, .first = 1, .last = 9},
                                                         {.size = 200, .first = 1, .last = 1},
                                                         {.size = 300, .first = 1, .last = 9},
                                                     }),
                                                     1000);
        EXPECT_EQ(offsets, (std::vector<std::uint64_t>{420, 650, 300, 500, 300, 0}));
        EXPECT_EQ(size, 731U);

        const auto apart = backend::placed(std::to_array<backend::claim>({
                                               {.size = 600, .first = 1, .last = 1},
                                               {.size = 500, .first = 1, .last = 1},
                                               {.size = 400, .first = 1, .last = 1},
                                               {.size = 1000, .first = 2, .last = 2},
                                           }),
                                           1000);
        EXPECT_EQ(apart.offsets, (std::vector<std::uint64_t>{0, 1000, 600, 0}));
        EXPECT_EQ(apart.size, 1500U);

        const auto many = std::array{
            turned_often(leaf({256, 256}), 601),
            turned_often(leaf({257, 513}), 4001),
        };
        const auto memory = backend::plan_memory(backend::plan_of(many), limits);
        ASSERT_TRUE(memory) << memory.error();
        const auto planned = [&](std::uint64_t bytes) -> std::ptrdiff_t {
            return std::ranges::count_if(memory->regions, [&](const backend::region& region) -> bool {
                return region.planned_at && region.size == bytes;
            });
        };
        EXPECT_EQ(planned(527616), 4000);
        EXPECT_EQ(planned(262144), 96);

        constexpr auto largest_alignment_of_a_binding = std::uint64_t{256};
        static_assert(backend::memory_unit % largest_alignment_of_a_binding == 0);
        EXPECT_TRUE(std::ranges::all_of(memory->regions, [](const backend::region& region) -> bool {
            return region.planned_at.value_or(0) % backend::memory_unit == 0;
        }));
    }

    TEST_F(ml_memory, extents_grow_past_their_own_room) {
        auto extents = backend::extents{2, 3, 4, 5, 6};
        extents.insert(extents.begin(), 1);
        extents.append_range(std::array<std::uint64_t, 2>{7, 8});
        const auto full = extents;
        EXPECT_EQ(full, (backend::extents{1, 2, 3, 4, 5, 6, 7, 8}));

        extents.insert(extents.begin() + 4, 2, 0);
        extents.push_back(9);
        const auto grown = backend::extents{1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 9};
        EXPECT_EQ(extents, grown);
        EXPECT_NE(extents, full);
        EXPECT_EQ(backend::extents(9), (backend::extents{0, 0, 0, 0, 0, 0, 0, 0, 0}));

        auto moved = std::move(extents);
        EXPECT_EQ(moved, grown);
        extents = full;
        EXPECT_EQ(extents, full);

        const auto assign = [](backend::extents& onto, const backend::extents& from) -> void { onto = from; };
        assign(moved, moved);
        EXPECT_EQ(moved, grown);
        assign(extents, extents);
        EXPECT_EQ(extents, full);

        moved.erase(moved.begin() + 4, moved.begin() + 6);
        moved.pop_back();
        EXPECT_EQ(moved, full);
        moved.assign(2, 7);
        EXPECT_EQ(moved, (backend::extents{7, 7}));
        moved.resize(0);
        EXPECT_TRUE(moved.empty());
        moved = full;
        EXPECT_EQ(moved, full);
    }

    TEST_F(ml_memory, ranges_join_and_meet) {
        auto random = std::mt19937{1};
        for (auto round = 0; round < 40; round++) {
            auto ranges = backend::byte_ranges{};
            auto bytes = std::array<bool, 48>{};
            for (auto i = 0; i < 8; i++) {
                const auto begin = random() % 40;
                const auto end = begin + 1 + (random() % 8);
                ranges.add({.begin = begin, .end = end});
                std::ranges::fill(std::span{bytes}.subspan(begin, end - begin), true);
            }

            for (auto begin = 0uz; begin < bytes.size(); begin++) {
                for (auto end = begin + 1; end <= bytes.size(); end++) {
                    EXPECT_EQ(ranges.meets({.begin = begin, .end = end}),
                              std::ranges::contains(std::span{bytes}.subspan(begin, end - begin), true))
                        << begin << " to " << end;
                }
            }
        }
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

        const auto image = gpu::vk::image::make(device(), {
                                                              .format = gpu::vk::format::r32_sfloat,
                                                              .extent = {.width = 512, .height = 512},
                                                              .usage = gpu::vk::image_usage::sampled |
                                                                       gpu::vk::image_usage::transfer_src |
                                                                       gpu::vk::image_usage::transfer_dst,
                                                          });
        ASSERT_TRUE(image) << image.error();
        const auto block = gpu::vk::buffer::make(
            device(), {
                          .size = 128 * mebibyte,
                          .usage = gpu::vk::buffer_usage::transfer_src | gpu::vk::buffer_usage::transfer_dst,
                      });
        ASSERT_TRUE(block) << block.error();
        auto given = gpu::vk::buffer::make(device(), {
                                                         .size = mebibyte,
                                                         .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                  gpu::vk::buffer_usage::transfer_src,
                                                         .host = gpu::vk::host_access::write,
                                                     });
        ASSERT_TRUE(given) << given.error();
        ASSERT_TRUE(given->write(std::as_bytes(std::span<const float>{filled(9)})));
        auto drawn = gpu::vk::buffer::make(device(), {
                                                         .size = mebibyte,
                                                         .usage = gpu::vk::buffer_usage::transfer_dst,
                                                         .host = gpu::vk::host_access::read_write,
                                                     });
        ASSERT_TRUE(drawn) << drawn.error();
        auto shown = std::optional{ml::reshape(stored(11), {512, 512, 1})};
        ASSERT_TRUE(engine().evaluate({*shown}));

        auto busy = device().queue().record("busy");
        for (auto i = 0; i < 32; i++) {
            busy.copy(*block, *block, {.destination_offset = 64 * mebibyte, .size = 64 * mebibyte});
        }
        busy.copy(*given, *drawn);
        const auto drawing = device().queue().submit(std::move(busy));
        ASSERT_TRUE(drawing) << drawing.error();
        ASSERT_TRUE(engine().to_image(*shown, *image));

        const auto added = engine().wrap(std::make_shared<const gpu::vk::buffer>(std::move(*given)),
                                         ml::dtype::float32, large) +
                           1.0F;
        const auto changed = *shown + 1.0F;
        shown.reset();
        ASSERT_TRUE(engine().evaluate({added, changed}));
        EXPECT_EQ(values_of<float>(added), filled(10));
        EXPECT_EQ(values_of<float>(changed), filled(12));
        EXPECT_EQ(values_of<float>(engine().from_image(*image)), filled(11));
        ASSERT_TRUE(device().wait(*drawing));
        auto copied = filled(0);
        ASSERT_TRUE(drawn->read(std::as_writable_bytes(std::span{copied})));
        EXPECT_EQ(copied, filled(9));

        for (const auto count : {std::uint64_t{128}, *large.elements()}) {
            EXPECT_EQ(values_of<std::uint32_t>(left_in_memory(count)),
                      std::vector<std::uint32_t>(10, 0x7FFF7FFF));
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
        EXPECT_LT(engine().memory().used + engine().memory().spare, before.used + mebibyte + 65536);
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
        ASSERT_TRUE(has_error(refused, gpu::vk::error_code::out_of_memory));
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
        EXPECT_FALSE(engine().evaluate({next}, {never_issued}));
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

    TEST_F(ml_memory, a_kernels_own_memory_lies_in_a_hole_of_the_workspace) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto side = std::uint64_t{508};
        constexpr auto divisor = std::uint32_t{3};
        auto given = *ml::tensor::make(ml::dtype::uint32, {side, side});
        std::ranges::iota(*given.values<std::uint32_t>(), 0U);

        const auto constants = shaders::divide::constants{.count = side * side, .divisor = divisor};
        const auto joined = [&](const ml::array& numbers) -> ml::array {
            const auto moved = numbers + 5;
            const auto results = ml::run(
                {
                    .source = std::ranges::to<std::vector>(shaders::divide::spirv),
                    .groups = {side * side / 4, 1, 1},
                    .constants = std::ranges::to<std::vector>(std::as_bytes(std::span{&constants, 1})),
                },
                {ml::transpose(numbers, {1, 0})},
                {
                    {.dtype = ml::dtype::uint32, .shape = {side, side}},
                    {.dtype = ml::dtype::uint32, .shape = {side, side}},
                    {.dtype = ml::dtype::uint32, .shape = {divisor}, .zeroed = true},
                });

            const auto total = ml::sum(results[0], {0}) + ml::sum(results[1], {0}) + ml::sum(moved, {0});
            const auto large = ml::broadcast(total, {5 * side, side}) + 1;
            return ml::max(large, {0});
        }(ml::array{given} * 1);

        auto expected = std::vector<std::uint32_t>(side, 1);
        for (auto column = std::uint32_t{}; column < side; column++) {
            for (auto row = std::uint32_t{}; row < side; row++) {
                const auto turned = (column * std::uint32_t{side}) + row;
                expected[column] +=
                    (turned / divisor) + (turned % divisor) + (row * std::uint32_t{side}) + column + 5;
            }
        }

        const auto found = engine().read(joined);
        ASSERT_TRUE(found) << found.error();
        EXPECT_TRUE(std::ranges::equal(*found->values<std::uint32_t>(), expected));
        EXPECT_LT(engine().memory().peak, (6 * mebibyte) + (mebibyte / 2));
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
