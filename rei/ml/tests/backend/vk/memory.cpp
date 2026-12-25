#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/shaders/divide.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    constexpr auto mebibyte = std::uint64_t{1024 * 1024};

    class ml_vk_memory : public ml::tests::engines {
      protected:
        static inline const auto large = ml::shape{512, 512};

        static auto filled(float value) -> std::vector<float> { return std::vector<float>(512 * 512, value); }

        [[nodiscard]] auto stored(float value) const -> ml::array {
            auto made = ml::full(large, value) + 0.0F;
            EXPECT_TRUE(engine().evaluate({made}));

            return made;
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
    };

    TEST_F(ml_vk_memory, what_an_image_or_a_program_reads_is_never_written_over) {
        make_engine({}, {.overwrite_freed = true});
        if (!ready()) {
            return;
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

    TEST_F(ml_vk_memory, a_kernels_own_memory_lies_in_a_hole_of_the_workspace) {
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
} // namespace
