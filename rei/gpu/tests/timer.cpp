#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/tests/gate.hpp"
#include "rei/gpu/tests/shaders/doubling.hpp"
#include "rei/gpu/tests/support.hpp"
#include "rei/gpu/vk.hpp"

namespace rei::gpu::tests {
    TEST_F(vulkan, a_timer_measures_between_marks_and_can_be_used_again) {
        const auto queue = device().queue();
        auto numbers = vk::buffer::make(device(), {
                                                      .size = 256 * sizeof(float),
                                                      .usage = vk::buffer_usage::storage_buffer,
                                                      .host = vk::host_access::read_write,
                                                      .name = "numbers",
                                                  });
        ASSERT_TRUE(numbers) << numbers.error();
        const auto ones = std::vector<float>(256, 1.0f);
        ASSERT_TRUE(numbers->write(std::as_bytes(std::span{ones})));

        const auto shader = shaders::doubling::compute();
        ASSERT_TRUE(shader) << shader.error();
        const auto layout = vk::set_layout::make(
            device(), {.bindings = shaders::doubling::set_0::bindings(), .pushed = true});
        ASSERT_TRUE(layout) << layout.error();
        const auto pipeline = vk::compute_pipeline::make(device(), {.shader = *shader, .sets = {*layout}});
        ASSERT_TRUE(pipeline) << pipeline.error();
        auto timer = vk::timer::make(device(), {.marks = 2, .name = "doubling"});
        ASSERT_TRUE(timer) << timer.error();

        for (const auto pause : {std::chrono::milliseconds{8}, std::chrono::milliseconds{2}}) {
            const auto begun = std::chrono::steady_clock::now();
            auto before = queue.record("before");
            before.mark(*timer, 0);
            const auto marked = queue.submit(std::move(before));
            ASSERT_TRUE(marked) << marked.error();
            ASSERT_TRUE(device().wait(*marked));
            std::this_thread::sleep_for(pause);

            auto work = queue.record("work");
            {
                auto pass = work.compute();
                pass.bind(*pipeline);
                pass.push_descriptors(shaders::doubling::set_0{.numbers = *numbers});
                pass.dispatch(256 / shaders::doubling::local_size.width);
            }
            ASSERT_TRUE(queue.submit(std::move(work)));
            auto after = queue.record("after");
            after.mark(*timer, 1);
            const auto done = queue.submit(std::move(after));
            ASSERT_TRUE(done) << done.error();
            ASSERT_TRUE(device().wait(*done));
            const auto elapsed = std::chrono::steady_clock::now() - begun;

            const auto times = timer->read();
            ASSERT_TRUE(times) << times.error();
            ASSERT_EQ(times->size(), 2U);
            EXPECT_EQ(times->front(), std::chrono::nanoseconds{});
            EXPECT_GE(times->back(), pause);
            EXPECT_LE(times->back(), elapsed);
        }

        EXPECT_EQ(read<float>(*numbers), std::vector<float>(256, 4.0f));
    }

    TEST_F(vulkan, what_a_timer_refuses_is_named) {
        const auto queue = device().queue();
        auto timer = vk::timer::make(device(), {.marks = 2, .name = "pair"});
        ASSERT_TRUE(timer) << timer.error();
        const auto other = vk::device::make(instance(), {.video_decode = true, .name = "other"});
        ASSERT_TRUE(other) << other.error();
        const auto foreign = vk::timer::make(*other, {.marks = 1, .name = "foreign"});
        ASSERT_TRUE(foreign) << foreign.error();

        EXPECT_TRUE(has_error(vk::timer::make(device(), {.marks = 0, .name = "empty"}),
                              vk::error_code::invalid_argument, "timer 'empty': marks is 0"));
        EXPECT_TRUE(misuse([&](vk::commands& commands) -> void { commands.mark(*timer, 2); },
                           "mark 2 of timer 'pair', which has 2"));
        EXPECT_TRUE(misuse([&](vk::commands& commands) -> void { commands.mark(*foreign, 0); },
                           "mark: timer 'foreign' belongs to another device"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                const auto pass = commands.compute({.name = "open"});
                commands.mark(*timer, 0);
            },
            "mark: compute pass 'open' is still open"));
        EXPECT_TRUE(misuse(
            [&](vk::commands& commands) -> void {
                commands.mark(*timer, 0);
                commands.mark(*timer, 0);
            },
            "mark 0 of timer 'pair': these commands mark it already"));
        if (const auto decoding = other->video_decode_queue();
            decoding && decoding->family() != other->queue().family()) {
            auto decode = decoding->record("decode");
            decode.mark(*foreign, 0);
            EXPECT_TRUE(has_error(decoding->submit(std::move(decode)), vk::error_code::invalid_argument,
                                  "mark 0 of timer 'foreign': the video decode queue takes no marks"));
        }

        EXPECT_TRUE(has_error(timer->read(), vk::error_code::invalid_argument,
                              "read of timer 'pair': mark 0 has not been written"));

        auto blocked = gate{device(), queue};
        auto first = queue.record("first");
        first.mark(*timer, 0);
        {
            const auto dropped = vk::timer::make(device(), {.marks = 1, .name = "dropped"});
            ASSERT_TRUE(dropped) << dropped.error();
            first.mark(*dropped, 0);
        }
        const auto marked = queue.submit(std::move(first));
        ASSERT_TRUE(marked) << marked.error();
        EXPECT_TRUE(has_error(timer->read(), vk::error_code::invalid_argument,
                              "read of timer 'pair': commands that mark it are not done"));
        blocked.open();
        ASSERT_TRUE(device().wait(*marked));
        EXPECT_TRUE(has_error(timer->read(), vk::error_code::invalid_argument,
                              "read of timer 'pair': mark 1 has not been written"));

        const auto mark = [&](std::uint32_t index) -> std::expected<void, rei::error> {
            auto commands = queue.record();
            commands.mark(*timer, index);

            return queue.submit(std::move(commands)).and_then([&](vk::ticket ticket) -> auto {
                return device().wait(ticket);
            });
        };
        EXPECT_TRUE(has_error(mark(0), vk::error_code::invalid_argument,
                              "mark 0 of timer 'pair' is written already and has not been read"));
        ASSERT_TRUE(mark(1));
        const auto forwards = timer->read();
        ASSERT_TRUE(forwards) << forwards.error();
        EXPECT_GT(forwards->back(), forwards->front());

        ASSERT_TRUE(mark(1));
        ASSERT_TRUE(mark(0));
        const auto backwards = timer->read();
        ASSERT_TRUE(backwards) << backwards.error();
        EXPECT_EQ(backwards->front(), std::chrono::nanoseconds{});
        EXPECT_LT(backwards->back(), backwards->front());
        ASSERT_TRUE(device().wait_idle());
    }
} // namespace rei::gpu::tests
