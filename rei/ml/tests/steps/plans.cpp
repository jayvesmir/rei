#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace nodes = ml::detail::nodes;

    constexpr auto mebibyte = std::uint64_t{1024 * 1024};
    constexpr auto limits = backend::limits{.bound = 64 * mebibyte, .allocated = 64 * mebibyte};

    class ml_plans : public ml::tests::checks {
      protected:
        static inline const auto large = ml::shape{512, 512};

        static auto leaf(const ml::shape& shape) -> ml::array {
            return ml::array{*ml::tensor::make(ml::dtype::float32, shape)};
        }

        static auto turned_often(ml::array value, std::size_t count) -> ml::array {
            for (auto i = 0uz; i < count; i++) {
                value = ml::tanh(ml::transpose(value, {1, 0}));
            }

            return value;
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

        static auto chains_of(const ml::array& result, const backend::chain_limits& given)
            -> std::vector<std::size_t> {
            auto plan = backend::plan_of({&result, 1});
            backend::join_chains(plan, given);

            auto found = std::vector<std::size_t>{};
            for (const auto& step : plan.steps) {
                if (step.chain) {
                    found.push_back(step.chain->size());
                }
            }

            return found;
        }
    };

    TEST_F(ml_plans, places_never_meet_while_both_are_alive) {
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
    }

    TEST_F(ml_plans, the_largest_lie_lowest_and_never_across_a_block) {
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

    TEST_F(ml_plans, extents_grow_past_their_own_room) {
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

    TEST_F(ml_plans, nothing_given_is_written_over_where_a_device_computes_at_once) {
        const auto lies_in_place = [](const ml::array& result, bool computes_at_once) -> bool {
            auto given = limits;
            given.computes_at_once = computes_at_once;
            const auto memory = backend::plan_memory(backend::plan_of({&result, 1}), given);
            EXPECT_TRUE(memory) << memory.error();

            return memory && memory->places.back()->region == memory->places.front()->region;
        };
        const auto of_a_tensor = [] -> ml::array { return ml::tanh(leaf(large)); };
        const auto of_a_stored_value = [] -> ml::array {
            const auto value = leaf(large);
            ml::detail::operation::output_of(value).value = backend::storage{
                .engine = 1,
                .memory = {.owner = std::make_shared<std::uint64_t>(), .handle = 1, .size = mebibyte},
                .strides = backend::dense_strides(large.extents()),
            };

            return ml::tanh(value);
        };
        for (const auto& result : {of_a_tensor(), of_a_stored_value()}) {
            EXPECT_TRUE(lies_in_place(result, false));
            EXPECT_FALSE(lies_in_place(result, true));
        }
    }

    TEST_F(ml_plans, a_group_has_memory_of_its_own_with_rows_at_64_bytes) {
        constexpr auto sum = 1uz;
        constexpr auto joined = 2uz;
        constexpr auto turned = 3uz;
        constexpr auto after = 4uz;
        const auto given = leaf({510, 500});
        const auto result =
            ml::tanh(ml::transpose(ml::tanh(ml::transpose(ml::exp(given + given), {1, 0})), {1, 0}));
        auto plan = backend::plan_of({&result, 1});

        const auto without = backend::plan_memory(plan, limits);
        ASSERT_TRUE(without) << without.error();
        EXPECT_EQ(without->places[joined]->region, without->places[sum]->region);
        EXPECT_TRUE(without->regions[without->places[sum]->region].planned_at);

        plan.groups.push_back({.steps = {joined}, .inputs = {sum}});
        plan.steps[joined].group = 0;
        const auto memory = backend::plan_memory(plan, limits);
        ASSERT_TRUE(memory) << memory.error();
        const auto region_of = [&](std::size_t index) -> const backend::region& {
            return memory->regions[memory->places[index]->region];
        };
        EXPECT_NE(memory->places[joined]->region, memory->places[sum]->region);
        EXPECT_FALSE(region_of(sum).planned_at);
        EXPECT_FALSE(region_of(joined).planned_at);
        EXPECT_TRUE(region_of(after).planned_at);
        EXPECT_EQ(memory->places[joined]->strides, (backend::extents{512, 1}));
        EXPECT_EQ(memory->places[turned]->strides, (backend::extents{1, 512}));
        EXPECT_EQ(region_of(joined).size, mebibyte);
        EXPECT_EQ(region_of(sum).size, backend::rounded_up(510 * 500 * sizeof(float), backend::memory_unit));
    }

    TEST_F(ml_plans, chains_keep_to_the_limits_they_are_given) {
        using sizes = std::vector<std::size_t>;
        constexpr auto wide = backend::chain_limits{.axes = 4, .inputs = 8, .steps = 16};

        const auto six_steps = std::ranges::fold_left(
            std::views::iota(0, 6), leaf({4, 5}),
            [](const ml::array& value, std::int32_t) -> ml::array { return ml::tanh(value); });
        EXPECT_EQ(chains_of(six_steps, wide), sizes{6});
        EXPECT_EQ(chains_of(six_steps, {.axes = 4, .inputs = 8, .steps = 4}), (sizes{2, 4}));
        EXPECT_EQ(chains_of(six_steps, {.axes = 4, .inputs = 8, .steps = 1}), sizes{});

        const auto four_inputs = leaf({4, 5}) + leaf({4, 5}) + leaf({4, 5}) + leaf({4, 5});
        EXPECT_EQ(chains_of(four_inputs, {.axes = 4, .inputs = 4, .steps = 16}), sizes{3});
        EXPECT_EQ(chains_of(four_inputs, {.axes = 4, .inputs = 3, .steps = 16}), sizes{2});

        const auto three_axes = ml::tanh(leaf({3, 1, 5}) + leaf({3, 4, 5}));
        EXPECT_EQ(chains_of(three_axes, {.axes = 3, .inputs = 8, .steps = 16}), sizes{2});
        EXPECT_EQ(chains_of(three_axes, {.axes = 2, .inputs = 8, .steps = 16}), sizes{});
    }

    TEST_F(ml_plans, a_convolution_takes_a_tail_where_its_kernel_does) {
        const auto replaced_in = [](const ml::array& last, bool takes_it) -> std::size_t {
            auto plan = backend::plan_of({&last, 1});
            backend::join_tails(plan,
                                [&](const nodes::convolve&, const backend::choice&,
                                    const ml::array&) -> bool { return takes_it; });
            const auto& tail = plan.steps.back().tail;
            EXPECT_TRUE(!tail || (tail->factor && tail->addend && tail->function));

            return tail ? tail->replaced.size() : 0;
        };
        const auto convolved = [] -> ml::array {
            return ml::convolve(leaf({1, 2, 5, 5}), leaf({3, 2, 1, 1}), std::nullopt);
        };
        const auto with_a_tail = [](const ml::array& value) -> ml::array {
            return ml::relu((value * leaf({1, 3, 1, 1})) + leaf({1, 3, 5, 5}));
        };
        const auto unheld = [&] -> ml::array { return with_a_tail(convolved()); };
        EXPECT_EQ(replaced_in(unheld(), true), 3U);
        EXPECT_EQ(replaced_in(unheld(), false), 0U);
        const auto held = convolved();
        EXPECT_EQ(replaced_in(with_a_tail(held), true), 0U);
    }
} // namespace
