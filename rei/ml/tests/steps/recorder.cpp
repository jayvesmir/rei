#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <random>
#include <span>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/dtype.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;

    struct waiting_target {
        std::size_t waits{};

        static auto lend(std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error> {
            return backend::lent_memory{.memory = {.handle = 100, .size = bytes}};
        }
        static auto run([[maybe_unused]] const backend::dispatch& dispatch) -> backend::recorded {
            return {};
        }
        auto wait_for_writes() -> void { waits++; }
    };

    TEST(ml_recorder, ranges_join_and_meet) {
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

    TEST(ml_recorder, a_step_waits_for_those_it_meets_and_for_no_other) {
        const auto facts = backend::facts{.largest_buffer = 1U << 20U, .offset_alignment = 256};
        auto target = waiting_target{};
        auto recorder = backend::recorder{facts, target};
        const auto floats = [](std::uintptr_t handle, std::uint64_t first,
                               std::uint64_t count) -> backend::tensor {
            return {
                .dtype = ml::dtype::float32,
                .extents = {count},
                .storage = {.memory = {.handle = handle, .size = 4096}, .offset = first, .strides = {1}},
            };
        };
        const auto waits_for = [&](const backend::tensor& read, const backend::tensor& written) -> bool {
            const auto before = target.waits;
            recorder.touch({&read, 1}, {&written, 1});
            return target.waits > before;
        };

        EXPECT_FALSE(waits_for(floats(1, 0, 64), floats(2, 0, 64)));
        EXPECT_FALSE(waits_for(floats(1, 0, 64), floats(2, 64, 64))) << "read again, written beside";
        EXPECT_TRUE(waits_for(floats(2, 0, 64), floats(3, 0, 64))) << "reads what was written";
        EXPECT_FALSE(waits_for(floats(2, 0, 64), floats(4, 0, 64))) << "the wait has settled that";
        EXPECT_TRUE(waits_for(floats(5, 0, 64), floats(2, 0, 64))) << "writes what is read";
        EXPECT_TRUE(waits_for(floats(5, 0, 64), floats(2, 63, 64))) << "writes what was written";
        EXPECT_FALSE(waits_for(floats(6, 0, 32), floats(7, 32, 32)));
        EXPECT_TRUE(waits_for(floats(7, 0, 32), floats(8, 0, 32))) << "bound from the same 256 bytes";

        const auto before = target.waits;
        const auto elsewhere = floats(9, 0, 64);
        const auto written = floats(8, 0, 32);
        recorder.ready({&elsewhere, 1});
        EXPECT_EQ(target.waits, before);
        recorder.ready({&written, 1});
        EXPECT_EQ(target.waits, before + 1);
        recorder.wait_for_writes();
        EXPECT_EQ(target.waits, before + 1) << "nothing was recorded since";
    }
} // namespace
