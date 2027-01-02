#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <initializer_list>
#include <latch>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <malloc/malloc.h>
#include <sys/mman.h>
#include <unistd.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/gpu/metal/detail/outside_work.hpp"
#include "rei/gpu/tests/failing_device.hpp"
#include "rei/gpu/tests/frugal_device.hpp"

namespace rei::gpu::tests {
    namespace {
        using namespace std::chrono_literals;

        constexpr auto product_text = std::string_view{R"(
            #include <metal_stdlib>
            using namespace metal;

            kernel void product(constant uint& columns [[buffer(0)]], device const int* left [[buffer(1)]],
                                device const int* right [[buffer(2)]], device int* result [[buffer(3)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint column [[thread_index_in_threadgroup]]) {
                threadgroup int line[INNER];
                if (column < INNER) {
                    line[column] = left[(row * INNER) + column];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                int sum = 0;
                for (uint inner = 0; inner < INNER; inner++) {
                    sum += line[inner] * right[(inner * columns) + column];
                }
                result[(row * columns) + column] = sum;
            }
        )"};

        constexpr auto steps_text = std::string_view{R"(
            #include <metal_stdlib>
            using namespace metal;

            kernel void stir(constant uint& round [[buffer(0)]], device const uint* before [[buffer(1)]],
                             device uint* after [[buffer(2)]], uint at [[thread_position_in_grid]]) {
                after[at] = (before[((at * 5) + round) % COUNT] * 3) + at;
            }

            kernel void count(device atomic_uint* total [[buffer(0)]]) {
                atomic_fetch_add_explicit(total, 1u, memory_order_relaxed);
            }

            kernel void fill_slowly(device uint* values [[buffer(0)]], uint at [[thread_position_in_grid]]) {
                uint value = at;
                for (uint i = 0; i < 20000; i++) {
                    value = (value * 1664525u) + 1013904223u;
                }
                values[at] = value | 1u;
            }

            kernel void copy(device const uint* from [[buffer(0)]], device uint* into [[buffer(1)]],
                             uint at [[thread_position_in_grid]]) {
                into[at] = from[at];
            }
        )"};

        constexpr auto maths_text = std::string_view{R"(
            #include <metal_stdlib>
            using namespace metal;

            kernel void maths(device const float* given [[buffer(0)]], device float* result [[buffer(1)]],
                              device float* unused [[buffer(2)]]) {
                result[0] = (given[0] + given[1]) - given[1];
                result[1] = isnan(given[2]) ? 1.0f : 0.0f;
                result[2] = tanh(given[3]);
                result[3] = tanh(given[4]);
                result[4] = exp(given[5]);
            }
        )"};

        constexpr auto count = std::uint32_t{16384};
        constexpr auto group = std::uint32_t{64};

        template <typename ValueType>
        auto has_error(const std::expected<ValueType, rei::error>& result, metal::error_code expected,
                       std::string_view mentioned) -> testing::AssertionResult {
            if (result) {
                return testing::AssertionFailure() << "operation succeeded";
            }
            if (result.error().code() != expected || !result.error().detail().contains(mentioned)) {
                return testing::AssertionFailure() << "unexpected error " << result.error();
            }

            return testing::AssertionSuccess();
        }

        template <typename ValueType> auto view(const metal::buffer& buffer) -> std::span<ValueType> {
            return {reinterpret_cast<ValueType*>(buffer.bytes().data()), buffer.size() / sizeof(ValueType)};
        }

        class metal_device : public testing::Test {
          private:
            std::optional<metal::device> m_device;

          protected:
            auto SetUp() -> void override {
                auto device = metal::device::make();
                ASSERT_TRUE(device) << device.error();
                m_device = std::move(*device);
            }

            [[nodiscard]] auto device() const -> const metal::device& { return *m_device; }

            [[nodiscard]] auto buffer(std::uint64_t size, std::string name = {}) const -> metal::buffer {
                return metal::buffer::make(device(), {.size = size, .name = std::move(name)}).value();
            }

            [[nodiscard]] auto step(const std::string& function) const -> metal::compute_pipeline {
                return metal::compute_pipeline::make(
                           device(),
                           {
                               .text = std::string{steps_text},
                               .function = function,
                               .macros = {{.name = "COUNT", .value = std::to_string(count)}},
                               .threads = {group, 1, 1},
                               .name = function,
                           })
                    .value();
            }
        };
    } // namespace

    TEST_F(metal_device, a_product_of_whole_numbers_takes_its_constants_as_macros) {
        constexpr auto rows = 5uz;
        constexpr auto columns = std::uint32_t{40};
        for (const auto inner : {3uz, 7uz}) {
            const auto pipeline = metal::compute_pipeline::make(
                device(), {
                              .text = std::string{product_text},
                              .macros = {{.name = "INNER", .value = std::to_string(inner)}},
                              .threads = {columns, 1, 1},
                              .name = "product",
                          });
            ASSERT_TRUE(pipeline) << pipeline.error();
            EXPECT_EQ(pipeline->lanes(), device().limits().lanes);
            EXPECT_GE(pipeline->shared_memory(), inner * sizeof(std::int32_t));

            const auto bindings = pipeline->bindings();
            ASSERT_EQ(bindings.size(), 4U);
            for (const auto& [index, name] :
                 std::views::zip(std::views::iota(0U), std::array{"columns", "left", "right", "result"})) {
                EXPECT_EQ(bindings[index].index, index);
                EXPECT_EQ(bindings[index].name, name);
                EXPECT_EQ(bindings[index].writable, index == 3);
            }

            const auto left = buffer(rows * inner * sizeof(std::int32_t));
            const auto right = buffer(inner * columns * sizeof(std::int32_t));
            const auto result = buffer(rows * columns * sizeof(std::int32_t));
            for (const auto& [index, value] :
                 std::views::zip(std::views::iota(0), view<std::int32_t>(left))) {
                value = (index * 3 % 11) - 5;
            }
            for (const auto& [index, value] :
                 std::views::zip(std::views::iota(0), view<std::int32_t>(right))) {
                value = (index * 7 % 13) - 6;
            }

            auto commands = device().record({.name = "product"});
            commands.bind(*pipeline);
            commands.push(0, std::as_bytes(std::span{&columns, 1}));
            commands.bind(1, left);
            commands.bind(2, right);
            commands.bind(3, result);
            commands.dispatch(rows);
            const auto ticket = device().submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            const auto waited = device().wait(*ticket);
            ASSERT_TRUE(waited) << waited.error();

            for (auto row = 0uz; row < rows; row++) {
                for (auto column = 0uz; column < columns; column++) {
                    auto sum = std::int32_t{};
                    for (auto i = 0uz; i < inner; i++) {
                        sum += view<std::int32_t>(left)[(row * inner) + i] *
                               view<std::int32_t>(right)[(i * columns) + column];
                    }
                    EXPECT_EQ(view<std::int32_t>(result)[(row * columns) + column], sum);
                }
            }
        }
    }

    TEST_F(metal_device, dispatches_that_depend_on_each_other_are_ordered_unless_a_recording_is_concurrent) {
        auto expected = std::views::iota(0U, count) | std::ranges::to<std::vector>();
        for (auto round = 0U; round < 100; round++) {
            expected = std::views::iota(0U, count) |
                       std::views::transform([&](std::uint32_t index) -> std::uint32_t {
                           return (expected[((index * 5) + round) % count] * 3) + index;
                       }) |
                       std::ranges::to<std::vector>();
        }

        const auto stir = step("stir");
        for (const auto concurrent : {false, true}) {
            const auto buffers = std::array{buffer(count * 4), buffer(count * 4)};
            const auto first = view<std::uint32_t>(buffers[0]);
            std::ranges::copy(std::views::iota(0U, count), first.begin());

            auto commands = device().record({.concurrent = concurrent, .name = "steps"});
            commands.bind(stir);
            for (auto round = 0U; round < 100; round++) {
                commands.push(0, std::as_bytes(std::span{&round, 1}));
                commands.bind(1, buffers[round % 2]);
                commands.bind(2, buffers[(round + 1) % 2]);
                commands.dispatch(count / group);
                if (concurrent) {
                    commands.barrier();
                }
            }
            const auto ticket = device().submit(std::move(commands));
            ASSERT_TRUE(ticket) << ticket.error();
            const auto waited = device().wait(*ticket);
            ASSERT_TRUE(waited) << waited.error();
            EXPECT_TRUE(std::ranges::equal(first, expected)) << (concurrent ? "with barriers" : "in order");
        }
    }

    TEST_F(metal_device, adopted_pages_are_shared_and_live_until_metal_is_done_with_them) {
        const auto page = static_cast<std::size_t>(getpagesize());
        const auto size = std::size_t{count} * 4;
        const auto pages = std::shared_ptr<std::byte>{
            static_cast<std::byte*>(std::aligned_alloc(page, size)),
            [](std::byte* memory) -> void { std::free(memory); },
        };
        std::ranges::fill(std::span{pages.get(), size}, std::byte{});
        const auto copied = buffer(size);

        auto filling = device().record({.name = "fill"});
        auto copying = device().record({.name = "copy"});
        {
            const auto written = metal::buffer::adopt(device(), {pages.get(), size}, pages);
            const auto read = metal::buffer::adopt(device(), {pages.get(), size}, pages);
            ASSERT_TRUE(written) << written.error();
            ASSERT_TRUE(read) << read.error();
            EXPECT_EQ(written->bytes().data(), pages.get());

            filling.bind(step("fill_slowly"));
            filling.bind(0, *written);
            filling.dispatch(count / group);
            copying.bind(step("copy"));
            copying.bind(0, *read);
            copying.bind(1, copied);
            copying.dispatch(count / group);
        }
        EXPECT_EQ(pages.use_count(), 3);

        const auto filled = device().submit(std::move(filling));
        ASSERT_TRUE(filled) << filled.error();
        const auto ticket = device().submit(std::move(copying), {*filled});
        ASSERT_TRUE(ticket) << ticket.error();
        const auto waited = device().wait(*ticket);
        ASSERT_TRUE(waited) << waited.error();
        EXPECT_TRUE(std::ranges::all_of(view<std::uint32_t>(copied),
                                        [](std::uint32_t value) -> bool { return value % 2 == 1; }));
        EXPECT_TRUE(std::ranges::equal(copied.bytes(), std::span{pages.get(), size}));

        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (pages.use_count() > 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        EXPECT_EQ(pages.use_count(), 1);

        EXPECT_TRUE(has_error(metal::buffer::adopt(device(), {pages.get() + 16, page}, pages),
                              metal::error_code::invalid_argument, "it takes whole pages"));
        auto* const unreadable = mmap(nullptr, page, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0);
        EXPECT_TRUE(
            has_error(metal::buffer::adopt(device(), {static_cast<std::byte*>(unreadable), page}, nullptr),
                      metal::error_code::invalid_argument, "Metal can't map these pages"));
        munmap(unreadable, page);
    }

    TEST_F(metal_device, tickets_count_the_submissions_of_every_thread) {
        constexpr auto submissions = 50uz;
        const auto pipeline = step("count");
        const auto total = buffer(4);
        auto tickets = std::array<std::vector<metal::ticket>, 2>{};
        {
            auto threads = std::vector<std::jthread>{};
            for (auto& own : tickets) {
                threads.emplace_back([&, target = device()] -> void {
                    for (auto i = 0uz; i < submissions; i++) {
                        auto commands = target.record();
                        commands.bind(pipeline);
                        commands.bind(0, total);
                        commands.dispatch(1);
                        own.push_back(target.submit(std::move(commands)).value_or(0));
                    }
                });
            }
        }

        EXPECT_TRUE(std::ranges::all_of(tickets, [](const std::vector<metal::ticket>& own) -> bool {
            return std::ranges::is_sorted(own, std::ranges::less_equal{});
        }));
        auto all = tickets | std::views::join | std::ranges::to<std::vector>();
        std::ranges::sort(all);
        EXPECT_TRUE(std::ranges::equal(all, std::views::iota(1uz, (submissions * 2) + 1)));

        const auto last = all.back();
        const auto waited = device().wait(last);
        ASSERT_TRUE(waited) << waited.error();
        EXPECT_TRUE(device().done(last));
        EXPECT_FALSE(device().done(last + 1));
        EXPECT_EQ(view<std::uint32_t>(total)[0], submissions * 2 * group);

        EXPECT_TRUE(has_error(device().wait(last + 1), metal::error_code::invalid_argument,
                              "ticket 101, which was never issued"));
        EXPECT_TRUE(has_error(device().submit(device().record({.name = "early"}), {last + 1}),
                              metal::error_code::invalid_argument,
                              "submission 'early' waits for ticket 101, which was never issued"));
    }

    TEST_F(metal_device, work_outside_takes_its_turn) {
        const auto unchanged = buffer(count * 4);
        const auto changed = buffer(count * 4);
        const auto copied = buffer(count * 4);
        const auto fill = [&](const metal::buffer& values) -> metal::ticket {
            auto commands = device().record({.name = "fill"});
            commands.bind(step("fill_slowly"));
            commands.bind(0, values);
            commands.dispatch(count / group);
            return device().submit(std::move(commands)).value_or(0);
        };
        ASSERT_TRUE(device().wait(fill(unchanged)));
        const auto filled = fill(changed);

        auto may_begin = std::latch{1};
        auto workers = std::vector<std::jthread>{};
        const auto change = [&](auto function) -> metal::ticket {
            const auto ticket =
                metal::detail::submit(device(), [&](const metal::detail::outside_work& work) -> void {
                    EXPECT_EQ(work.waits_for, filled + workers.size());
                    EXPECT_EQ(work.signals, work.waits_for + 1);
                    workers.emplace_back([&, work, function] -> void {
                        may_begin.wait();
                        EXPECT_TRUE(device().wait(work.waits_for, 10s));
                        std::ranges::transform(view<std::uint32_t>(changed),
                                               view<std::uint32_t>(changed).begin(), function);
                        work.ended({});
                        work.ended(rei::error{metal::error_code::device_lost, "a second report"});
                    });
                });
            EXPECT_TRUE(ticket) << ticket.error();

            return ticket.value_or(0);
        };
        const auto increased = change([](std::uint32_t value) -> std::uint32_t { return value + 1; });
        const auto tripled = change([](std::uint32_t value) -> std::uint32_t { return value * 3; });
        auto copying = device().record({.name = "copy"});
        copying.bind(step("copy"));
        copying.bind(0, changed);
        copying.bind(1, copied);
        copying.dispatch(count / group);
        const auto last = device().submit(std::move(copying)).value_or(0);
        EXPECT_EQ(increased, filled + 1);
        EXPECT_EQ(tripled, filled + 2);
        EXPECT_EQ(last, filled + 3);

        std::this_thread::sleep_for(20ms);
        EXPECT_FALSE(device().done(increased));
        EXPECT_FALSE(device().done(last));
        may_begin.count_down();
        const auto waited = device().wait(last, 10s);
        ASSERT_TRUE(waited) << waited.error();
        EXPECT_TRUE(std::ranges::equal(view<std::uint32_t>(copied), view<std::uint32_t>(unchanged), {}, {},
                                       [](std::uint32_t value) -> std::uint32_t { return (value + 1) * 3; }));
        EXPECT_TRUE(device().submit(device().record({.name = "after it"})));
    }

    TEST_F(metal_device, pipelines_buffers_and_submissions_leave_nothing_behind) {
#if __has_feature(address_sanitizer)
        GTEST_SKIP() << "the address sanitizer reports every block ever allocated as in use";
#endif

        constexpr auto rounds_under_way = 20;
        const auto submit = [&](std::int32_t rounds) -> void {
            for (auto i = 1; i <= rounds; i++) {
                const auto total = buffer(4, "total");
                auto commands = device().record({.name = "count"});
                commands.bind(step("count"));
                commands.bind(0, total);
                commands.dispatch(1);
                const auto ticket = device().submit(std::move(commands));
                EXPECT_TRUE(ticket && (i % rounds_under_way != 0 || device().wait(*ticket)));
            }
        };
        const auto blocks_in_use = [] -> std::int64_t {
            auto statistics = malloc_statistics_t{};
            malloc_zone_statistics(nullptr, &statistics);

            return statistics.blocks_in_use;
        };

        submit(1000);
        auto grows = true;
        for (auto rounds = 4000; grows && rounds <= 16'000; rounds *= 2) {
            const auto before = blocks_in_use();
            submit(rounds);
            grows = blocks_in_use() - before >= rounds / 2;
        }
        EXPECT_FALSE(grows);
    }

    TEST_F(metal_device, maths_are_safe_and_functions_precise) {
        const auto pipeline =
            metal::compute_pipeline::make(device(), {.text = std::string{maths_text}, .name = "maths"});
        ASSERT_TRUE(pipeline) << pipeline.error();
        const auto given = buffer(6 * sizeof(float));
        const auto result = buffer(5 * sizeof(float));
        std::ranges::copy(
            std::array{1.0F, 1e8F, std::numeric_limits<float>::quiet_NaN(), 1e-3F, 1000.0F, 80.0F},
            view<float>(given).begin());

        auto commands = device().record({.name = "maths"});
        commands.bind(*pipeline);
        commands.bind(0, given);
        commands.bind(1, result);
        commands.dispatch(1);
        const auto ticket = device().submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        const auto waited = device().wait(*ticket);
        ASSERT_TRUE(waited) << waited.error();

        const auto values = view<float>(result);
        EXPECT_EQ(values[0], 0.0F);
        EXPECT_EQ(values[1], 1.0F);
        EXPECT_NEAR(values[2] / std::tanh(1e-3F), 1.0F, 1e-6F);
        EXPECT_EQ(values[3], 1.0F);
        EXPECT_NEAR(values[4] / std::exp(80.0F), 1.0F, 1e-6F);
    }

    TEST_F(metal_device, a_text_that_makes_no_pipeline_is_refused_by_name) {
        const auto made = [&](std::string_view text, std::string_view function = {},
                              std::uint32_t threads =
                                  1) -> std::expected<metal::compute_pipeline, rei::error> {
            return metal::compute_pipeline::make(device(), {
                                                               .text = std::string{text},
                                                               .function = std::string{function},
                                                               .macros = {{.name = "COUNT", .value = "8"}},
                                                               .threads = {threads, 1, 1},
                                                               .name = "own",
                                                           });
        };

        EXPECT_TRUE(has_error(made("kernel void broken() { missing = 1; }"),
                              metal::error_code::compile_failed, "compute pipeline 'own': "));
        EXPECT_TRUE(has_error(made("kernel void broken() { missing = 1; }"),
                              metal::error_code::compile_failed, "undeclared identifier 'missing'"));
        EXPECT_TRUE(has_error(made("// \xFF\nkernel void run() {}"), metal::error_code::compile_failed,
                              "is not UTF-8"));
        EXPECT_TRUE(has_error(made("int helper() { return 1; }"), metal::error_code::invalid_argument,
                              "compute pipeline 'own': the text has no kernel function"));
        EXPECT_TRUE(has_error(made(steps_text), metal::error_code::invalid_argument,
                              "the text has 4 functions (copy, count, fill_slowly, stir), name one"));
        EXPECT_TRUE(has_error(made(steps_text, "stirred"), metal::error_code::invalid_argument,
                              "the text has no function 'stirred', it has copy, count, fill_slowly, stir"));
        EXPECT_TRUE(has_error(made("constant int number [[function_constant(0)]];\n"
                                   "kernel void run(device int* result) { *result = number; }"),
                              metal::error_code::invalid_argument,
                              "'run' has to be a kernel, without function constants"));
        EXPECT_TRUE(has_error(made("vertex float4 corner() { return float4(0); }"),
                              metal::error_code::invalid_argument, "'corner' has to be a kernel"));
        EXPECT_TRUE(has_error(made(steps_text, "copy", 4096), metal::error_code::invalid_argument,
                              "a group has 4096 x 1 x 1 threads, and it runs 1 to "));
        EXPECT_TRUE(
            has_error(made("kernel void run(threadgroup int* local [[threadgroup(0)]]) { *local = 1; }"),
                      metal::error_code::invalid_argument, "its argument 'local' is not a buffer"));
    }

    TEST_F(metal_device, a_misuse_comes_out_of_submit_and_names_what_is_wrong) {
        const auto stir = step("stir");
        const auto values = buffer(count * 4, "values");
        const auto round = std::array<std::byte, 8>{};
        const auto oversized = std::vector<std::byte>(5000);

        const auto misuse = [&](const std::function<auto(metal::commands&)->void>& record,
                                std::string_view mentioned) -> testing::AssertionResult {
            auto commands = device().record({.name = "wrong"});
            commands.bind(stir);
            commands.push(0, round);
            commands.bind(1, values);
            commands.bind(2, values);
            record(commands);
            commands.dispatch(1);

            return has_error(device().submit(std::move(commands)), metal::error_code::invalid_argument,
                             mentioned);
        };

        EXPECT_TRUE(misuse(
            [&](metal::commands& commands) -> void { commands.push(0, std::span{round}.first(2)); },
            "dispatch of compute pipeline 'stir': buffer 0 ('round') has 2 bytes from offset 0, and the "
            "shader reads 4 at a multiple of 4"));
        EXPECT_TRUE(misuse([&](metal::commands& commands) -> void { commands.bind(1, values, 6); },
                           "buffer 1 ('before') has 65530 bytes from offset 6"));
        EXPECT_TRUE(
            misuse([&](metal::commands& commands) -> void { commands.bind(1, values, values.size()); },
                   "bind in submission 'wrong': offset 65536 is past the end of buffer 'values' at 65536"));
        EXPECT_TRUE(misuse([&](metal::commands& commands) -> void { commands.bind(31, values); },
                           "bind in submission 'wrong': index 31, and Metal binds buffers at 0 to 30"));
        EXPECT_TRUE(misuse([&](metal::commands& commands) -> void { commands.push(0, oversized); },
                           "push in submission 'wrong': 5000 bytes for buffer 0, and Metal takes 1 to 4096"));

        auto unbound = std::vector<metal::commands>{};
        unbound.push_back(device().record({.name = "unbound"}));
        unbound.front().bind(stir);
        unbound.front().bind(1, values);
        unbound.front().dispatch(1);
        for (const auto mentioned : std::to_array<std::string_view>({
                 "dispatch of compute pipeline 'stir': nothing is bound to buffer 0 ('round')",
                 "submit of commands that were already submitted or moved from",
             })) {
            EXPECT_TRUE(has_error(device().submit(std::move(unbound.front())),
                                  metal::error_code::invalid_argument, mentioned));
        }

        auto bare = device().record({.name = "bare"});
        bare.dispatch(1);
        EXPECT_TRUE(has_error(device().submit(std::move(bare)), metal::error_code::invalid_argument,
                              "dispatch in submission 'bare': no compute pipeline is bound"));

        auto opened = std::packaged_task<auto()->std::pair<std::size_t, rei::error>>{
            [target = device()] -> std::pair<std::size_t, rei::error> {
                auto open = std::vector<metal::commands>{};
                while (true) {
                    const auto more = target.submit(target.record({.name = "one more"}));
                    if (!more) {
                        return {open.size(), more.error()};
                    }
                    open.push_back(target.record({.name = "open"}));
                }
            },
        };
        auto refusal = opened.get_future();
        std::thread{std::move(opened)}.detach();
        ASSERT_EQ(refusal.wait_for(std::chrono::seconds{30}), std::future_status::ready);
        const auto [open, refused] = refusal.get();
        EXPECT_EQ(refused.code(), metal::error_code::invalid_argument);
        EXPECT_TRUE(refused.detail().starts_with(
            std::format("record of submission 'one more': {} recordings are open", open)))
            << refused;
        EXPECT_TRUE(device().submit(device().record({.name = "in their place"})));

        constexpr auto at_once = 100;
        auto all_are_open = std::barrier{at_once};
        auto accepted = std::atomic<std::int32_t>{};
        {
            auto threads = std::vector<std::jthread>{};
            for (auto i = 0; i < at_once; i++) {
                threads.emplace_back([&, target = device()] -> void {
                    auto commands = target.record();
                    all_are_open.arrive_and_wait();
                    accepted += target.submit(std::move(commands)) ? 1 : 0;
                });
            }
        }
        EXPECT_EQ(accepted, at_once);

        auto empty = device().record({.name = "empty"});
        empty.bind(stir);
        empty.push(0, round);
        empty.bind(1, values);
        empty.bind(2, values);
        empty.dispatch(4, 0);
        const auto ticket = device().submit(std::move(empty));
        ASSERT_TRUE(ticket) << ticket.error();
        EXPECT_TRUE(device().wait(*ticket));
    }

    TEST(metal_groups, a_pipeline_is_made_for_the_threads_its_groups_have) {
        constexpr auto fewer_than_the_group_has = std::uint32_t{512};
        const auto frugal = tests::frugal_device{fewer_than_the_group_has, 0};
        const auto device = metal::device::adopt(frugal.handle());
        ASSERT_TRUE(device) << device.error();

        const auto most = device->limits().threads_of_a_group;
        ASSERT_GT(most, fewer_than_the_group_has);
        const auto made = metal::compute_pipeline::make(
            *device, {.text = std::string{maths_text}, .threads = {most, 1, 1}});
        EXPECT_TRUE(made) << made.error();
    }

    TEST(metal_limits, a_working_set_is_the_one_that_the_device_names) {
        constexpr auto threads = std::uint32_t{1024};
        for (const auto& [named, expected] : {
                 std::pair{std::uint64_t{1} << 30U, std::optional{std::uint64_t{1} << 30U}},
                 std::pair{std::uint64_t{0}, std::optional<std::uint64_t>{}},
             }) {
            const auto frugal = tests::frugal_device{threads, named};
            const auto device = metal::device::adopt(frugal.handle());
            ASSERT_TRUE(device) << device.error();
            EXPECT_EQ(device->limits().working_set, expected);
        }
    }

    TEST(metal_failure, a_failed_submission_ends_every_wait_from_its_ticket_on) {
        struct ending {
            tests::last_signal signal;
            bool followed;
        };

        for (const auto& [signal, followed] : std::array{
                 ending{.signal = tests::last_signal::missing, .followed = false},
                 ending{.signal = tests::last_signal::missing, .followed = true},
                 ending{.signal = tests::last_signal::early, .followed = false},
             }) {
            const auto failing = tests::failing_device{2, signal};
            const auto device = metal::device::adopt(failing.handle());
            ASSERT_TRUE(device) << device.error();

            const auto first = device->submit(device->record({.name = "first"}));
            const auto second = device->submit(device->record({.name = "second"}));
            ASSERT_TRUE(first && second);
            EXPECT_TRUE(device->wait(*first));
            if (signal == tests::last_signal::missing && !followed) {
                EXPECT_TRUE(has_error(device->wait(*second, 1ms), metal::error_code::timed_out,
                                      "ticket 2 is not done after 1 ms"));
            }
            const auto last = followed ? device->submit(device->record({.name = "third"})) : second;
            ASSERT_TRUE(last) << last.error();

            const auto later = std::jthread{[&] -> void {
                std::this_thread::sleep_for(20ms);
                failing.fail();
            }};
            EXPECT_TRUE(has_error(device->wait(*second), metal::error_code::out_of_memory,
                                  "submission 'second', ticket 2, failed: Insufficient Memory"));
            EXPECT_TRUE(has_error(device->wait(*last), metal::error_code::out_of_memory,
                                  "submission 'second', ticket 2"));
            EXPECT_TRUE(device->done(*second));
            EXPECT_TRUE(device->wait(*first));
            EXPECT_TRUE(has_error(device->submit(device->record({.name = "fourth"})),
                                  metal::error_code::out_of_memory, "submission 'second', ticket 2"));
        }
    }

    TEST(metal_failure, work_outside_that_fails_ends_what_waits_for_it) {
        const auto is_lost = [](const auto& result) -> testing::AssertionResult {
            return has_error(result, metal::error_code::device_lost, "the work was lost");
        };

        auto held = std::vector<metal::detail::outside_work>{};
        const auto hold = [&](const metal::detail::outside_work& work) -> void { held.push_back(work); };
        const auto fail = [](const metal::detail::outside_work& work) -> void {
            work.ended(rei::error{metal::error_code::device_lost, "the work was lost"});
            work.ended(rei::error{metal::error_code::driver_error, "a second report"});
        };

        for (const auto fails_at_once : {true, false}) {
            const auto device = metal::device::make();
            ASSERT_TRUE(device) << device.error();
            held.clear();

            const auto first = device->submit(device->record({.name = "first"}));
            const auto second = metal::detail::submit(*device, hold);
            const auto third =
                fails_at_once ? metal::detail::submit(*device, fail) : metal::detail::submit(*device, hold);
            ASSERT_TRUE(first && second && third);
            const auto fourth = device->submit(device->record({.name = "fourth"}));
            if (fails_at_once) {
                EXPECT_TRUE(is_lost(fourth));
            } else {
                ASSERT_TRUE(fourth) << fourth.error();
                fail(held.back());
            }
            EXPECT_TRUE(is_lost(device->submit(device->record({.name = "fifth"}))));
            EXPECT_TRUE(is_lost(metal::detail::submit(*device, hold)));
            EXPECT_TRUE(device->wait(*first));

            std::this_thread::sleep_for(20ms);
            EXPECT_FALSE(device->done(*second));
            held.front().ended({});
            ASSERT_TRUE(device->wait(*second, 10s));
            EXPECT_TRUE(is_lost(device->wait(*third, 10s)));
            EXPECT_TRUE(is_lost(device->wait(fourth.value_or(*third), 10s)));
        }

        constexpr auto the_gate = 2U;
        const auto impatient = tests::failing_device{the_gate, tests::last_signal::missing};
        const auto device = metal::device::adopt(impatient.handle());
        ASSERT_TRUE(device) << device.error();
        held.clear();
        const auto slow = metal::detail::submit(*device, hold);
        const auto behind = device->submit(device->record({.name = "behind it"}));
        ASSERT_TRUE(slow && behind);
        held.front().ended({});
        EXPECT_TRUE(has_error(device->wait(*behind, 10s), metal::error_code::out_of_memory,
                              "submission 'behind it', ticket 2, failed: the GPU gave up after some 5 s of "
                              "waiting for ticket 1, work outside Metal such as the neural engine's: "));
        EXPECT_TRUE(device->wait(*slow, 10s));
    }
} // namespace rei::gpu::tests
