#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/engine.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    constexpr auto mebibyte = std::uint64_t{1024 * 1024};
    constexpr auto never_issued = gpu::vk::ticket{.queue = 0, .value = 1'000'000};

    class ml_vk_engine : public ml::tests::engines {
      protected:
        [[nodiscard]] auto buffer_to_fill(std::uint64_t size) const
            -> std::shared_ptr<const gpu::vk::buffer> {
            auto buffer = gpu::vk::buffer::make(device(), {
                                                              .size = size,
                                                              .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                       gpu::vk::buffer_usage::transfer_dst,
                                                          });
            EXPECT_TRUE(buffer) << buffer.error();

            return std::make_shared<const gpu::vk::buffer>(std::move(*buffer));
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
    };

    TEST_F(ml_vk_engine, an_evaluation_is_sent_in_parts_and_two_are_under_way_at_most) {
        make_engine({}, {.fuse = false});
        if (!ready()) {
            return;
        }

        const auto chained = [](std::size_t length) -> ml::array {
            auto chain = floats({8}, counted(8));
            for (auto i = 0uz; i < length; i++) {
                chain = chain + 1.0F;
            }

            return chain;
        };
        const auto small = engine().evaluate({floats({1}, {0.0F}) + 1.0F});
        ASSERT_TRUE(small) << small.error();
        const auto large = chained(64);
        const auto first = engine().evaluate({large}, {keep_graphics_busy(128)});
        ASSERT_TRUE(first) << first.error();
        EXPECT_GT(first->value, small->value + 1);

        ASSERT_TRUE(engine().evaluate({chained(16)}));
        const auto third = engine().evaluate({chained(16)});
        ASSERT_TRUE(third) << third.error();
        EXPECT_TRUE(device().done(*first));

        ASSERT_TRUE(engine().wait(*third));
        EXPECT_TRUE(device().done(*third));
        const auto again = engine().evaluate({large});
        ASSERT_TRUE(again) << again.error();
        EXPECT_EQ(again->value, third->value);
        EXPECT_EQ(engine().device_name(), device().physical().name);
    }

    TEST_F(ml_vk_engine, sums_by_atomics_follow_from_the_features_and_the_memory_model) {
        using gpu::vk::feature;
        constexpr auto whole = feature::shader_buffer_int64_atomics;
        constexpr auto floating = feature::shader_buffer_float32_atomic_add_ext;
        constexpr auto model = feature::vulkan_memory_model;
        constexpr auto scope = feature::vulkan_memory_model_device_scope;
        EXPECT_TRUE(std::ranges::contains(ml::vk::engine::features(), whole));
        for (const auto& [features, adds_int64, adds_float32] : {
                 std::tuple{std::vector{whole, floating, feature::shader_int64}, true, true},
                 std::tuple{std::vector{whole, floating}, false, true},
                 std::tuple{std::vector{whole, floating, feature::shader_int64, model}, false, false},
                 std::tuple{std::vector{whole, feature::shader_int64, model, scope}, true, false},
             }) {
            const auto offered = ml::backend::vk::facts_of(features, {});
            EXPECT_EQ(offered.adds_int64, adds_int64);
            EXPECT_EQ(offered.adds_float32, adds_float32);
        }

        open_vulkan({scope}, {});
        if (!ready()) {
            return;
        }
        const auto table = floats({2}, {3.0F, 4.0F});
        const auto rows = ml::take(table, ml::array::make({2}, {1, 1}, ml::dtype::int32));
        const auto slope = ml::gradients(ml::sum(rows), {table}).front();
        EXPECT_TRUE(has_error(engine().evaluate({slope}), ml::error_code::no_kernel));
        EXPECT_EQ(values_of<float>(rows), (std::vector{4.0F, 4.0F}));
    }

    TEST_F(ml_vk_engine, a_ticket_that_is_never_issued_changes_nothing) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto numbers = counted(1000);
        const auto start = floats({1000}, numbers);
        const auto result = start * 2.0F;
        const auto failed = engine().evaluate({result}, {never_issued});
        EXPECT_TRUE(has_error(failed, gpu::vk::error_code::invalid_argument));
        EXPECT_FALSE(result.evaluated());
        EXPECT_EQ(engine().memory().used, 0U);

        ASSERT_TRUE(engine().evaluate({result}));
        EXPECT_EQ(values_of<float>(start), numbers);
        EXPECT_EQ(values_of<float>(result), values_of<float>(floats({1000}, numbers) + start));
    }

    TEST_F(ml_vk_engine, evaluations_that_failed_after_a_part_are_waited_for_too) {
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

    TEST_F(ml_vk_engine, a_buffer_that_cannot_be_read_is_refused_at_the_callers_line) {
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
            ASSERT_TRUE(has_error(refused, ml::error_code::invalid_argument));
            EXPECT_TRUE(refused.error()->detail().contains(reason)) << refused.error()->detail();
            EXPECT_EQ(refused.error()->location().line(), line);
            EXPECT_FALSE(engine().evaluate({refused + 1.0F}));
        }
        EXPECT_FALSE(
            engine()
                .wrap(buffer_of(device(), gpu::vk::buffer_usage::storage_buffer), ml::dtype::float32, {4})
                .error());
    }

    TEST_F(ml_vk_engine, an_image_becomes_an_array_and_goes_back_to_one) {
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
        const auto tensor = *ml::tensor::make(
            ml::dtype::uint8, {3, 5, 4}, std::ranges::to<std::vector>(std::as_bytes(std::span{numbers})));
        const auto host = ml::array{tensor};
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
        const auto nothing = std::vector<std::uint8_t>(60);
        for (const auto& texels : {
                 host,
                 ml::convert(values, ml::dtype::uint8),
                 ml::transpose(turned, {1, 0, 2}),
                 part(22),
                 part(84),
                 wrapped(tensor),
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

    TEST_F(ml_vk_engine, a_buffer_is_lent_again_only_after_its_image_copy) {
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

    TEST_F(ml_vk_engine, graphics_after_an_image_copy_do_not_wait_for_a_running_evaluation) {
        make_engine();
        if (!ready()) {
            return;
        }
        if (!device().compute_queue()) {
            GTEST_SKIP() << "the device has no queue of its own for compute";
        }

        constexpr auto side = 64U;
        constexpr auto width = std::uint64_t{2048};
        const auto numbers = counted(side * side);
        const auto image = image_of(gpu::vk::format::r32_sfloat, {.width = side, .height = side},
                                    std::as_bytes(std::span{numbers}));
        const auto weight = ml::full({width, width}, 1.0F / static_cast<float>(width));
        auto slow = ml::full({width, width}, 1.0F);
        for (auto i = 0; i < 100; i++) {
            slow = ml::matmul(slow, weight);
        }

        const auto evaluating = engine().evaluate({slow});
        ASSERT_TRUE(evaluating) << evaluating.error();
        const auto texels = engine().from_image(image);
        const auto drawn = device().queue().submit(device().queue().record("frame"));
        ASSERT_TRUE(drawn) << drawn.error();
        ASSERT_TRUE(device().wait(*drawn));
        EXPECT_FALSE(device().done(*evaluating));
        EXPECT_EQ(values_of<float>(texels), numbers);
    }

    TEST_F(ml_vk_engine, the_first_part_of_an_evaluation_waits_for_what_fills_its_buffers) {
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

        const auto buffer = buffer_to_fill(std::span{fives}.size_bytes());
        static_cast<void>(keep_graphics_busy());
        auto commands = device().queue().record("fill");
        commands.upload(*buffer, std::as_bytes(std::span{fives}));
        const auto filled = device().queue().submit(std::move(commands));
        ASSERT_TRUE(filled) << filled.error();
        const auto of_buffer = count_on(engine().wrap(buffer, ml::dtype::float32, {side, side}));
        ASSERT_TRUE(engine().evaluate({of_buffer}, {*filled}));
        EXPECT_EQ(values_of<float>(of_buffer), expected);
    }

    TEST_F(ml_vk_engine, a_wrapped_buffer_is_read_after_the_work_that_fills_it) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto numbers = counted(256);
        const auto buffer = buffer_to_fill(1024);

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
            EXPECT_TRUE(has_error(over, ml::error_code::too_large));
        }
    }

    TEST_F(ml_vk_engine, works_on_the_compute_queue_where_there_is_one) {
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
