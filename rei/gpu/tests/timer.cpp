#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <future>
#include <initializer_list>
#include <latch>
#include <span>
#include <string>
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

    TEST_F(vulkan, a_mark_stands_between_the_work_before_it_and_the_work_after_it) {
        const auto queue = device().queue();
        const auto source = vk::buffer::make(
            device(), {.size = 1024, .usage = vk::buffer_usage::transfer_src, .name = "source"});
        const auto copied = vk::buffer::make(
            device(), {.size = 1024, .usage = vk::buffer_usage::transfer_dst, .name = "copied"});
        ASSERT_TRUE(source) << source.error();
        ASSERT_TRUE(copied) << copied.error();
        const auto timer = vk::timer::make(device(), {.marks = 2, .name = "pair"});
        ASSERT_TRUE(timer) << timer.error();

        auto commands = queue.record("timed");
        commands.mark(*timer, 0);
        commands.copy(*source, *copied);
        commands.mark(*timer, 1);
        const auto ticket = queue.submit(std::move(commands));
        ASSERT_TRUE(ticket) << ticket.error();
        ASSERT_TRUE(device().wait(*ticket));

        EXPECT_EQ(take_trace(),
                  (std::vector<std::string>{
                      "timed: mark 0 of timer 'pair': barrier memory: earlier work → later work",
                      "timed: copy source → copied: barrier copied: home → transfer_dst",
                      "timed: mark 1 of timer 'pair': barrier copied: transfer_dst → home; memory: earlier "
                      "work → later work",
                      "submit timed: ticket 1",
                  }));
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

        const auto image = vk::image::make(device(), {
                                                         .format = vk::format::r8g8b8a8_unorm,
                                                         .extent = {.width = 4, .height = 4},
                                                         .usage = vk::image_usage::sampled,
                                                         .name = "texture",
                                                     });
        ASSERT_TRUE(image) << image.error();
        auto refused = queue.record("refused");
        refused.mark(*timer, 1);
        refused.acquire(*image);
        EXPECT_TRUE(has_error(queue.submit(std::move(refused)), vk::error_code::invalid_argument,
                              "it acquires image 'texture'"));
        EXPECT_TRUE(has_error(timer->read(), vk::error_code::invalid_argument,
                              "read of timer 'pair': mark 1 has not been written"));

        const auto mark =
            [&](std::initializer_list<std::uint32_t> indices) -> std::expected<void, rei::error> {
            auto commands = queue.record();
            for (const auto index : indices) {
                commands.mark(*timer, index);
            }

            return queue.submit(std::move(commands)).and_then([&](vk::ticket ticket) -> auto {
                return device().wait(ticket);
            });
        };
        EXPECT_TRUE(has_error(mark({0}), vk::error_code::invalid_argument,
                              "mark 0 of timer 'pair' is written already and has not been read"));
        ASSERT_TRUE(mark({1}));
        const auto forwards = timer->read();
        ASSERT_TRUE(forwards) << forwards.error();
        EXPECT_GT(forwards->back(), forwards->front());

        ASSERT_TRUE(mark({1}));
        ASSERT_TRUE(mark({0}));
        const auto backwards = timer->read();
        ASSERT_TRUE(backwards) << backwards.error();
        EXPECT_EQ(backwards->front(), std::chrono::nanoseconds{});
        EXPECT_LT(backwards->back(), backwards->front());

        ASSERT_TRUE(mark({0, 1}));
        const auto together = timer->read();
        ASSERT_TRUE(together) << together.error();
        EXPECT_GE(together->back(), together->front());

        ASSERT_TRUE(mark({1}));
        EXPECT_TRUE(has_error(mark({0, 1}), vk::error_code::invalid_argument,
                              "mark 1 of timer 'pair' is written already and has not been read"));
        EXPECT_TRUE(has_error(timer->read(), vk::error_code::invalid_argument,
                              "read of timer 'pair': mark 0 has not been written"));
        ASSERT_TRUE(device().wait_idle());
    }

    TEST_F(vulkan, two_queues_that_submit_one_mark_at_a_time_write_it_once) {
        const auto made = vk::device::make(instance(), {.compute = true, .name = "computing"});
        ASSERT_TRUE(made) << made.error();
        const auto computing = made->compute_queue();
        if (!computing) {
            GTEST_SKIP() << "the device has no compute queue without graphics";
        }
        auto timer = vk::timer::make(*made, {.marks = 1, .name = "shared"});
        ASSERT_TRUE(timer) << timer.error();

        for (auto round = 0; round < 50; round++) {
            auto ready = std::latch{2};
            const auto submit = [&](const vk::queue& queue) -> bool {
                auto commands = queue.record("racing");
                commands.mark(*timer, 0);
                ready.arrive_and_wait();

                return queue.submit(std::move(commands)).has_value();
            };

            auto beside = std::async(std::launch::async, submit, *computing);
            const auto drawn = submit(made->queue());
            EXPECT_NE(drawn, beside.get());
            ASSERT_TRUE(made->wait_idle());
            const auto read = timer->read();
            ASSERT_TRUE(read) << read.error();
        }
    }
} // namespace rei::gpu::tests
