#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <csignal>
#endif

#include "gtest/gtest.h"

#include "rei/ml/backend/cpu/chains.hpp"
#include "rei/ml/backend/cpu/convolutions.hpp"
#include "rei/ml/backend/cpu/loops.hpp"
#include "rei/ml/backend/cpu/pictures.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/cpu/reductions.hpp"
#include "rei/ml/backend/cpu/rows.hpp"
#include "rei/ml/backend/cpu/tests/support.hpp"
#include "rei/ml/backend/cpu/threads.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace ml = rei::ml;
namespace cpu = rei::ml::backend::cpu;
namespace nodes = rei::ml::detail::nodes;

namespace {
    class tally {
      private:
        std::vector<std::atomic<std::uint32_t>> m_runs;

      public:
        explicit tally(std::size_t parts) : m_runs(parts) {}

        auto count(std::uint64_t part) -> void { m_runs[part].fetch_add(1, std::memory_order_relaxed); }

        [[nodiscard]] auto each_ran(std::uint32_t times) const -> bool {
            return std::ranges::all_of(m_runs, [=](const std::atomic<std::uint32_t>& runs) -> bool {
                return runs.load(std::memory_order_relaxed) == times;
            });
        }
    };

    TEST(ml_cpu_threads, every_part_runs_once_however_a_pool_is_shared_and_ended) {
        constexpr auto parts = 97uz;

        for (const auto threads : {1uz, 2uz, 7uz}) {
            auto pool = cpu::thread_pool{threads};
            EXPECT_EQ(pool.threads(), threads);
            for (const auto spins : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << threads << " threads, " << (spins ? "spinning" : "asleep"));
                auto guard = std::optional<cpu::spinning>{};
                if (spins) {
                    guard.emplace(pool);
                }

                auto alone = tally{parts};
                for (auto turn = 0; turn < 200; turn++) {
                    pool.run(parts, [&](std::uint64_t part) -> void { alone.count(part); });
                }
                EXPECT_TRUE(alone.each_ran(200));

                auto nested = tally{parts};
                pool.run(5, [&](std::uint64_t /*part*/) -> void {
                    pool.run(parts, [&](std::uint64_t part) -> void { nested.count(part); });
                });
                EXPECT_TRUE(nested.each_ran(5));

                auto shared = tally{parts};
                auto callers = std::vector<std::thread>{};
                for (auto caller = 0; caller < 4; caller++) {
                    callers.emplace_back([&] -> void {
                        for (auto turn = 0; turn < 50; turn++) {
                            pool.run(parts, [&](std::uint64_t part) -> void { shared.count(part); });
                        }
                    });
                }
                std::ranges::for_each(callers, &std::thread::join);
                EXPECT_TRUE(shared.each_ran(200));
            }
        }

        for (auto turn = 0; turn < 300; turn++) {
            auto counted = tally{parts};
            {
                auto pool = cpu::thread_pool{4};
                auto guard = std::optional<cpu::spinning>{};
                if (turn % 2 == 1) {
                    guard.emplace(pool);
                }
                for (auto run = 0; run < turn % 3; run++) {
                    pool.run(parts, [&](std::uint64_t part) -> void { counted.count(part); });
                }
            }
            ASSERT_TRUE(counted.each_ran(turn % 3)) << turn;
        }

        EXPECT_GE(cpu::fast_cores(), 1U);
        EXPECT_LE(cpu::fast_cores(), std::thread::hardware_concurrency());
    }

    TEST(ml_cpu_threads, the_caller_computes_a_part_of_every_run) {
        auto pool = cpu::thread_pool{8};
        const auto guard = cpu::spinning{pool};
        const auto caller = std::this_thread::get_id();

        auto runs_without_the_caller = 0;
        for (auto turn = 0; turn < 1000; turn++) {
            auto by_the_caller = std::atomic<std::uint32_t>{};
            pool.run(2, [&](std::uint64_t /*part*/) -> void {
                by_the_caller += std::this_thread::get_id() == caller ? 1 : 0;
            });
            runs_without_the_caller += by_the_caller == 0 ? 1 : 0;
        }
        EXPECT_EQ(runs_without_the_caller, 0);
    }

#if !defined(_WIN32)
    TEST(ml_cpu_threads, helpers_that_nobody_needs_sleep) {
        using std::chrono::milliseconds;

        auto pool = cpu::thread_pool{4};
        const auto evaluate = [&](milliseconds alone) -> void {
            const auto guard = cpu::spinning{pool};
            pool.run(64, [](std::uint64_t /*part*/) -> void {});
            std::this_thread::sleep_for(alone);
        };
        const auto milliseconds_in = [](const auto& work) -> double {
            const auto before = std::clock();
            work();
            return static_cast<double>(std::clock() - before) * 1000 / CLOCKS_PER_SEC;
        };

        EXPECT_LT(milliseconds_in([&] -> void { evaluate(milliseconds{200}); }), 50);

        auto quietest = std::numeric_limits<double>::max();
        for (auto round = 0; round < 5; round++) {
            auto after_evaluations = 0.0;
            for (auto turn = 0; turn < 20; turn++) {
                evaluate(milliseconds{0});
                after_evaluations +=
                    milliseconds_in([] -> void { std::this_thread::sleep_for(milliseconds{2}); });
            }
            quietest = std::min(quietest, after_evaluations);
        }
        EXPECT_LT(quietest, 20);
    }
#endif

    class watched_pool {
      private:
        using clock = std::chrono::steady_clock;

        std::thread::id m_caller{std::this_thread::get_id()};
        cpu::thread_pool m_pool{4};

      public:
        [[nodiscard]] auto pool() -> cpu::thread_pool& { return m_pool; }

        auto helped_with(std::uint64_t parts, clock::duration delay) -> bool {
            auto is_helped = std::atomic<bool>{false};
            m_pool.run(parts, [&](std::uint64_t /*part*/) -> void {
                const auto begun = clock::now();
                auto length = clock::duration{std::chrono::microseconds{20}};
                if (std::this_thread::get_id() != m_caller) {
                    is_helped.store(true, std::memory_order_relaxed);
                    length += delay;
                }
                while (clock::now() - begun < length) {
                }
            });
            return is_helped.load(std::memory_order_relaxed);
        }

        auto helps_within(clock::duration span) -> bool {
            const auto begun = clock::now();
            while (clock::now() - begun < span) {
                if (helped_with(64, clock::duration{})) {
                    return true;
                }
            }
            return false;
        }

        auto is_held_up_for(clock::duration delay) -> bool {
            for (auto turn = 0; turn < 100; turn++) {
                if (helps_within(std::chrono::seconds{10}) && helped_with(64, delay)) {
                    return true;
                }
            }
            return false;
        }
    };

    TEST(ml_cpu_threads, a_helper_that_costs_more_than_it_brings_is_left_out_for_a_while) {
        using std::chrono::microseconds;
        using std::chrono::milliseconds;
        using std::chrono::seconds;

        auto watched = watched_pool{};
        std::this_thread::sleep_for(milliseconds{50});
        EXPECT_TRUE(watched.helps_within(seconds{10}));
        const auto guard = cpu::spinning{watched.pool()};
        auto is_left_out = false;
        for (auto round = 0; round < 10 && !is_left_out; round++) {
            ASSERT_TRUE(watched.is_held_up_for(milliseconds{10}));
            std::this_thread::sleep_for(milliseconds{500});
            is_left_out = !watched.helps_within(milliseconds{100});
        }
        EXPECT_TRUE(is_left_out);
        EXPECT_TRUE(watched.helps_within(seconds{10}));

        for (auto turn = 0; turn < 50; turn++) {
            watched.helped_with(64, microseconds{0});
        }
        auto helped = 0;
        for (auto turn = 0; turn < 200; turn++) {
            helped += watched.helped_with(2, microseconds{30}) ? 1 : 0;
        }
        EXPECT_LT(helped, 100);
        EXPECT_TRUE(watched.helps_within(seconds{10}));
    }

    TEST(ml_cpu_threads, a_pause_of_the_whole_program_does_not_leave_the_helpers_out_for_long) {
        constexpr auto runs_of_a_second = 800;

        auto watched = watched_pool{};
        const auto guard = cpu::spinning{watched.pool()};
        ASSERT_TRUE(watched.is_held_up_for(std::chrono::milliseconds{200}));
        auto runs_alone = 0;
        while (runs_alone < runs_of_a_second && !watched.helped_with(64, std::chrono::microseconds{0})) {
            runs_alone++;
        }
        EXPECT_LT(runs_alone, runs_of_a_second);
    }

#if defined(__APPLE__) && defined(__aarch64__)
    TEST(ml_cpu_threads, helpers_and_products_take_only_the_signals_that_they_raise_themselves) {
        const auto blocks = [](std::int32_t signal) -> bool {
            auto blocked = sigset_t{};
            pthread_sigmask(SIG_SETMASK, nullptr, &blocked);
            return sigismember(&blocked, signal) == 1;
        };
        const auto blocks_those_from_outside = [&] -> bool {
            constexpr auto own =
                std::array{SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP, SIGABRT, SIGSYS, SIGEMT};
            return blocks(SIGINT) && blocks(SIGPROF) && std::ranges::none_of(own, blocks);
        };

        auto watched = watched_pool{};
        EXPECT_FALSE(blocks(SIGINT) || blocks(SIGPROF));
        ASSERT_TRUE(watched.helps_within(std::chrono::seconds{10}));
        const auto caller = std::this_thread::get_id();
        auto by_helpers = std::atomic<std::int32_t>{};
        auto protected_ones = std::atomic<std::int32_t>{};
        for (auto turn = 0; turn < 1000 && by_helpers == 0; turn++) {
            watched.pool().run(64, [&](std::uint64_t /*part*/) -> void {
                std::this_thread::sleep_for(std::chrono::microseconds{20});
                if (std::this_thread::get_id() != caller) {
                    by_helpers++;
                    protected_ones += blocks_those_from_outside() ? 1 : 0;
                }
            });
        }
        EXPECT_GT(by_helpers, 0);
        EXPECT_EQ(protected_ones, by_helpers);

        {
            const auto outer = cpu::blocking_signals{};
            {
                const auto inner = cpu::blocking_signals{};
            }
            EXPECT_TRUE(blocks_those_from_outside());
        }
        EXPECT_FALSE(blocks(SIGINT) || blocks(SIGPROF));
    }
#endif

    using cpu::tests::order;
    using cpu::tests::placed;
    using nodes::role;

    struct kernel {
        std::string_view name;
        std::function<auto(cpu::thread_pool& pool)->ml::tensor> run;
    };

    template <typename NodeType>
    auto computed_by(cpu::thread_pool& pool, const NodeType& node, const std::vector<ml::tensor>& inputs,
                     const ml::shape& shape, ml::dtype dtype = ml::dtype::float32) -> ml::tensor {
        const auto given =
            inputs | std::views::transform([](const ml::tensor& input) -> placed { return placed{input}; }) |
            std::ranges::to<std::vector>();
        const auto views = given | std::views::transform(&placed::view) | std::ranges::to<std::vector>();
        auto result = placed{dtype, shape, order::dense};
        if constexpr (std::same_as<NodeType, nodes::convolve>) {
            cpu::compute(node, views, result.writable(), {}, pool);
        } else {
            cpu::compute(node, views, result.writable(), pool);
        }
        return result.values();
    }

    auto normal_numbers(const ml::shape& shape, std::uint32_t key) -> ml::tensor {
        auto pool = cpu::thread_pool{1};
        const auto node = nodes::random{.distribution = nodes::distribution::normal, .key = {key, 7}};
        return computed_by(pool, node, {}, shape);
    }

    auto kernels() -> std::vector<kernel> {
        const auto one = normal_numbers({300, 400}, 1);
        const auto other = normal_numbers({300, 400}, 2);
        const auto left = normal_numbers({100, 200}, 3);
        const auto right = normal_numbers({200, 300}, 4);
        const auto small = normal_numbers({4, 32, 38, 38}, 5);
        const auto large = normal_numbers({4, 16, 40, 40}, 6);
        const auto weight = normal_numbers({32, 16, 3, 3}, 7);
        const auto positions = normal_numbers({4, 2, 38, 38}, 8);
        const auto pooled = normal_numbers({4, 16, 38, 38}, 9);
        const auto few = normal_numbers({60, 100}, 10);
        const auto tall = normal_numbers({3000, 40}, 11);
        const auto short_rows = normal_numbers({400, 200}, 12);
        const auto one_row = normal_numbers({1, 200}, 13);
        const auto deep = normal_numbers({2, 64, 5, 6}, 14);
        const auto deep_weight = normal_numbers({128, 64, 3, 3}, 15);
        const auto deep_slope = normal_numbers({2, 128, 5, 6}, 16);
        const auto under_wide_windows = std::pair{
            normal_numbers({1, 3, 29, 31}, 17),
            normal_numbers({1, 3, 40, 40}, 20),
        };
        const auto small_stack = std::pair{
            normal_numbers({60, 20, 16}, 18),
            normal_numbers({60, 16, 30}, 19),
        };
        auto rows = std::vector<std::uint32_t>(300);
        std::ranges::generate(rows, [row = 0U] mutable -> std::uint32_t { return (row += 17) % 90; });
        const auto places = cpu::tests::tensor_of(ml::dtype::uint32, {300}, rows);

        const auto computing = [](const auto& node, const std::vector<ml::tensor>& inputs,
                                  const ml::shape& shape)
                                   ->std::function<auto(cpu::thread_pool&) -> ml::tensor> {
                                       return [=](cpu::thread_pool& pool) -> ml::tensor {
                                           return computed_by(pool, node, inputs, shape);
                                       };
                                   };
        const auto large_ones = std::pair{
            placed{normal_numbers({1030, 300}, 21)},
            placed{normal_numbers({300, 900}, 22)},
        };
        const auto shared_product = [=](cpu::thread_pool& pool) -> ml::tensor {
            constexpr auto extents = std::array{std::uint64_t{1030}, std::uint64_t{900}};
            constexpr auto steps = std::array{std::uint64_t{900}, std::uint64_t{1}};
            auto result = *ml::tensor::make(ml::dtype::float32, {1030, 900});
            cpu::multiply(
                std::array{cpu::factors{.left = large_ones.first.view(), .right = large_ones.second.view()}},
                {
                    .dtype = ml::dtype::float32,
                    .extents = extents,
                    .strides = steps,
                    .bytes = result.bytes(),
                },
                {}, pool);
            return result;
        };
        const auto product_in =
            [=](const cpu::matrix_units& units)->std::function<auto(cpu::thread_pool&) -> ml::tensor> {
                return [=](cpu::thread_pool& pool) -> ml::tensor {
                    const auto given = std::pair{placed{left}, placed{right}};
                    auto result = placed{ml::dtype::float32, {100, 300}, order::dense};
                    cpu::multiply(
                        std::array{cpu::factors{.left = given.first.view(), .right = given.second.view()}},
                        result.writable(), {.units = units}, pool);
                    return result.values();
                };
            };
        static constexpr auto chain = std::array{
            cpu::link{.node = nodes::binary::multiply, .reads = {0, 1}},
            cpu::link{.node = nodes::unary{.function = nodes::function::tanh}, .reads = {2}},
            cpu::link{.node = nodes::binary::add, .reads = {3, 0}},
        };
        const auto of_doubles = [=](cpu::thread_pool& pool) -> ml::tensor {
            const auto wide = std::vector{
                *ml::convert(tall.view(), ml::dtype::float64),
                *ml::convert(tall.view(), ml::dtype::float64),
            };
            const auto products =
                computed_by(pool, nodes::binary::multiply, wide, {3000, 40}, ml::dtype::float64);
            return computed_by(pool, nodes::reduce{.kind = nodes::reduction::sum, .axes = {0}}, {products},
                               {1, 40}, ml::dtype::float64);
        };
        const auto over_short_rows = [=](cpu::thread_pool& pool) -> ml::tensor {
            const auto rows = placed{short_rows};
            const auto same = placed{one_row}.spread(0, 400);
            auto result = placed{ml::dtype::float32, {400, 200}, order::dense};
            cpu::compute(chain, std::array{rows.view(), same.view()}, result.writable(), pool);
            return result.values();
        };
        const auto of_a_stack = [=](cpu::thread_pool& pool) -> ml::tensor {
            const auto given = std::pair{placed{small_stack.first}, placed{small_stack.second}};
            auto result = placed{ml::dtype::float32, {60, 20, 30}, order::dense};
            cpu::multiply(std::array{cpu::factors{.left = given.first.view(), .right = given.second.view()}},
                          result.writable(), {.units = {}}, pool);
            return result.values();
        };
        const auto padded = [](role target) -> nodes::convolve {
            return {.target = target, .options = {.padding = {1, 1}}};
        };
        const auto window =
            nodes::max_pool{.target = role::first, .window = {3, 3}, .stride = {1, 1}, .padding = {0, 0}};
        const auto wide_window =
            nodes::max_pool{.target = role::first, .window = {30, 28}, .stride = {1, 1}, .padding = {9, 9}};
        auto all = std::vector<kernel>{
            {
                .name = "random",
                .run = computing(nodes::random{.distribution = nodes::distribution::normal, .key = {5, 6}},
                                 {}, {300, 400}),
            },
            {
                .name = "chain",
                .run = computing(std::span<const cpu::link>{chain}, {one, other}, {300, 400}),
            },
            {
                .name = "chain of few elements",
                .run = computing(std::span<const cpu::link>{chain}, {few, few}, {60, 100}),
            },
            {.name = "chain over short rows", .run = over_short_rows},
            {
                .name = "sum over rows",
                .run = computing(nodes::reduce{.kind = nodes::reduction::sum, .axes = {0}}, {one}, {1, 400}),
            },
            {
                .name = "sum of all",
                .run = computing(nodes::reduce{.kind = nodes::reduction::sum, .axes = {0, 1}}, {one}, {1, 1}),
            },
            {.name = "sum over many rows in float64", .run = of_doubles},
            {
                .name = "slope of a table",
                .run = computing(nodes::take{.target = role::first}, {one, places}, {90, 400}),
            },
            {.name = "product", .run = product_in(cpu::matrix_units_here())},
            {.name = "product in vectors", .run = product_in({})},
            {.name = "stack of small products", .run = of_a_stack},
            {
                .name = "convolution",
                .run = computing(nodes::convolve{.target = role::result, .options = {}}, {large, weight},
                                 {4, 32, 38, 38}),
            },
            {
                .name = "slope of a picture",
                .run = computing(nodes::convolve{.target = role::first, .options = {}}, {small, weight},
                                 {4, 16, 40, 40}),
            },
            {
                .name = "slope of a weight",
                .run = computing(nodes::convolve{.target = role::second, .options = {}}, {small, large},
                                 {32, 16, 3, 3}),
            },
            {
                .name = "convolution of few pixels",
                .run = computing(padded(role::result), {deep, deep_weight}, {2, 128, 5, 6}),
            },
            {
                .name = "slope of a weight with few pixels",
                .run = computing(padded(role::second), {deep_slope, deep}, {128, 64, 3, 3}),
            },
            {
                .name = "slope of a pool",
                .run = computing(window, {pooled, large}, {4, 16, 40, 40}),
            },
            {
                .name = "slope of a pool with wide windows",
                .run = computing(wide_window, {under_wide_windows.first, under_wide_windows.second},
                                 {1, 3, 40, 40}),
            },
            {
                .name = "slope of a resize",
                .run = computing(nodes::resize{.target = role::first}, {small}, {4, 32, 20, 30}),
            },
            {
                .name = "slope of a sample",
                .run = computing(nodes::sample{.target = role::first}, {small, positions}, {4, 32, 5, 6}),
            },
        };
        if (cpu::matrix_units_here().accelerate) {
            all.push_back({.name = "product that Accelerate computes in parts", .run = shared_product});
        }
        return all;
    }

    TEST(ml_cpu_threads, every_kernel_gives_the_same_bits_with_any_number_of_threads) {
        auto alone = cpu::thread_pool{1};
        for (const auto& [name, run] : kernels()) {
            SCOPED_TRACE(name);
            const auto expected = run(alone);
            for (const auto threads : {2uz, 7uz}) {
                auto pool = cpu::thread_pool{threads};
                EXPECT_TRUE(std::ranges::equal(run(pool).bytes(), expected.bytes())) << threads << " threads";
            }
        }
    }
} // namespace
