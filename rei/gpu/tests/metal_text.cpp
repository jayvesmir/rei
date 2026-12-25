#include "rei/gpu/tests/metal_text.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/gpu/tests/metal_modules.hpp"
#include "rei/gpu/tests/shaders/metal_texts.hpp"

namespace rei::gpu::tests {
    namespace {
        constexpr const auto& weigh = shaders::texts[0];
        constexpr const auto& sample = shaders::texts[1];

        struct weights {
            std::uint32_t count{4};
            std::uint32_t lanes{8};
            float scale{0.5F};
            std::int32_t shift{-3};
            bool skips{false};
        };

        auto weighed(const weights& given, std::span<const float> numbers, std::uint32_t rounds)
            -> std::vector<float> {
            auto results = std::vector<float>{};
            for (const auto group : std::views::iota(0uz, numbers.size() / given.lanes)) {
                const auto held = numbers.subspan(group * given.lanes, given.count);
                auto total = 0.0F;
                for (auto round = 0U; round < rounds; round++) {
                    const auto place = round % given.count;
                    const auto weight = static_cast<float>((3 * place) + 3);
                    if (!given.skips || round % 2 == 0) {
                        total += (held[place] * weight * given.scale) + static_cast<float>(given.shift);
                    }
                }
                results.insert(results.end(), given.lanes, total);
            }

            return results;
        }

        class metal_text : public testing::Test {
          private:
            std::optional<metal::device> m_device;

          protected:
            auto SetUp() -> void override {
                auto device = metal::device::make();
                ASSERT_TRUE(device) << device.error();
                m_device = std::move(*device);
            }

            [[nodiscard]] auto device() const -> const metal::device& { return *m_device; }

            template <typename ValueType>
            [[nodiscard]] auto buffer(std::span<const ValueType> values) const -> metal::buffer {
                auto made = metal::buffer::make(device(), {.size = values.size_bytes()}).value();
                std::ranges::copy(std::as_bytes(values), made.bytes().begin());

                return made;
            }

            auto run(const metal::compute_pipeline& pipeline, std::span<const std::byte> pushed,
                     std::initializer_list<std::reference_wrapper<const metal::buffer>> buffers,
                     std::uint32_t groups) const -> void {
                auto commands = device().record();
                commands.bind(pipeline);
                commands.push(0, pushed);
                for (const auto& [index, buffer] : std::views::zip(std::views::iota(1U), buffers)) {
                    commands.bind(index, buffer);
                }
                commands.dispatch(groups);
                const auto ticket = device().submit(std::move(commands));
                ASSERT_TRUE(ticket) << ticket.error();
                const auto waited = device().wait(*ticket);
                ASSERT_TRUE(waited) << waited.error();
            }
        };
    } // namespace

    TEST_F(metal_text, loops_to_unroll_keep_their_hint_and_none_ends_in_continue) {
        const auto spirv = tests::modules_of("weigh").front();
        EXPECT_EQ(tests::loops_to_unroll(spirv), 2U);
        EXPECT_TRUE(tests::stays_right(device(), weigh, spirv));
    }

    TEST_F(metal_text, constants_of_every_type_stay_open_and_size_arrays_and_groups) {
        constexpr auto rounds = std::uint32_t{9};
        const auto numbers = std::views::iota(1, 97) |
                             std::views::transform([](int number) -> float { return 0.25F * number; }) |
                             std::ranges::to<std::vector>();
        const auto given = buffer(std::span<const float>{numbers});
        const auto results = buffer(std::span<const float>{numbers});

        const auto changed = weights{.count = 7, .lanes = 32, .scale = 0.125F, .shift = 5, .skips = true};
        const auto constants = std::to_array<metal::specialization>({
            {.id = 0, .bits = changed.count},
            {.id = 1, .bits = changed.lanes},
            {.id = 2, .bits = std::bit_cast<std::uint32_t>(changed.scale)},
            {.id = 3, .bits = std::bit_cast<std::uint32_t>(changed.shift)},
            {.id = 4, .bits = changed.skips ? 1U : 0U},
        });
        for (const auto& [chosen, specialized] : {
                 std::pair{weights{}, std::span<const metal::specialization>{}},
                 std::pair{changed, std::span<const metal::specialization>{constants}},
             }) {
            const auto pipeline =
                metal::compute_pipeline::make(device(), metal::specialized(weigh, specialized));
            ASSERT_TRUE(pipeline) << pipeline.error();
            run(*pipeline, std::as_bytes(std::span{&rounds, 1}), {given, results},
                static_cast<std::uint32_t>(numbers.size()) / chosen.lanes);

            const auto got =
                std::span{reinterpret_cast<const float*>(results.bytes().data()), numbers.size()};
            EXPECT_TRUE(std::ranges::equal(got, weighed(chosen, numbers, rounds)));
        }
    }

    TEST_F(metal_text, names_that_metal_has_taken_or_does_not_know_are_replaced) {
        EXPECT_EQ(sample.function, "_sample");

        const auto asked = metal::compute_pipeline::make(
            device(),
            {.text = "kernel void ask(device bfloat* number [[buffer(0)]]) { *number = bfloat(1.5f); }"});
        if (!asked) {
            GTEST_SKIP() << "the device has no bfloat: " << asked.error();
        }
        const auto pipeline = metal::compute_pipeline::make(device(), metal::specialized(sample, {}));
        ASSERT_TRUE(pipeline) << pipeline.error();

        const auto numbers = buffer(std::span<const std::uint16_t>{std::array<std::uint16_t, 4>{
            0x3F80,
            0xC040,
            0x0000,
            0x4700,
        }});
        const auto widened = buffer(std::span<const float>{std::array<float, 4>{}});
        run(*pipeline, std::array{std::byte{}}, {numbers, widened}, 1);

        const auto wide = std::span{reinterpret_cast<const float*>(widened.bytes().data()), 4};
        EXPECT_TRUE(std::ranges::equal(wide, std::array{1.0F, -3.0F, 0.0F, 32768.0F}));
        const auto narrow = std::span{reinterpret_cast<const std::uint16_t*>(numbers.bytes().data()), 4};
        EXPECT_TRUE(std::ranges::all_of(narrow, [](std::uint16_t bits) -> bool { return bits == 0x3FC0; }));
    }
} // namespace rei::gpu::tests
