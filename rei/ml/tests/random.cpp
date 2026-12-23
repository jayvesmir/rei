#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/threefry.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/random.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;
    using ml::detail::threefry;

    static_assert(threefry({0, 0}, {0, 0}) == std::array{0x6B200159U, 0x99BA4EFEU});
    static_assert(threefry({0xFFFFFFFF, 0xFFFFFFFF}, {0xFFFFFFFF, 0xFFFFFFFF}) ==
                  std::array{0x1CB996FCU, 0xBB002BE7U});
    static_assert(threefry({0x243F6A88, 0x85A308D3}, {0x13198A2E, 0x03707344}) ==
                  std::array{0xC4923A9CU, 0x483DF7A0U});

    class ml_random : public ml::tests::engines {
      protected:
        struct reference_numbers {
            ml::random_key key;
            std::vector<std::uint32_t> words;
            std::vector<double> normals;
        };

        static auto reference_of(std::uint32_t index) -> reference_numbers {
            const auto stored = [&](std::string_view name) -> const ml::tensor_view& {
                return reference().find(std::format("random.{}.{}", index, name))->get();
            };
            const auto key = *stored("key").values<std::uint32_t>();

            return {
                .key = {key[0], key[1]},
                .words = std::ranges::to<std::vector>(*stored("words").values<std::uint32_t>()),
                .normals = std::ranges::to<std::vector<double>>(*stored("normal").values<float>()),
            };
        }

        static auto shares_of(std::span<const std::uint32_t> words, std::uint32_t digits)
            -> std::vector<double> {
            return words | std::views::transform([=](std::uint32_t word) -> double {
                       return std::ldexp(word >> (32 - digits), -static_cast<std::int32_t>(digits));
                   }) |
                   std::ranges::to<std::vector>();
        }
    };

    TEST_F(ml_random, numbers_equal_the_published_known_answers) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto index : {0U, 1U, 2U}) {
            SCOPED_TRACE(std::format("key {}", index));
            const auto [key, words, normals] = reference_of(index);
            for (auto i = 0U; i < words.size(); i++) {
                ASSERT_EQ(threefry({i / 2, 0}, key)[i % 2], words[i]) << i;
            }

            EXPECT_EQ(read<double>(ml::uniform(key, {words.size()})), shares_of(words, 24));
            EXPECT_EQ(read<double>(ml::normal(key, {words.size()})), normals);
            EXPECT_EQ(ml::child_key(key, index), threefry({index, 1}, key));
        }
    }

    TEST_F(ml_random, a_key_gives_the_same_numbers_in_every_dtype_and_evaluation) {
        struct kind {
            ml::dtype dtype;
            std::uint32_t digits;
            ml::path path;
        };

        constexpr auto one_more_than_seven_groups = std::uint64_t{(7 * 128) + 1};
        const auto [key, words, normals] = reference_of(1);
        for (const auto withheld : {false, true}) {
            withheld ? make_engine({feature::shader_float16, feature::shader_float64}) : make_engine();
            if (!ready()) {
                return;
            }

            for (const auto& [dtype, digits, path] : {
                     kind{.dtype = ml::dtype::float32, .digits = 24, .path = ml::path::hardware},
                     kind{.dtype = ml::dtype::float16, .digits = 11, .path = ml::path::generic},
                     kind{.dtype = ml::dtype::bfloat16, .digits = 8, .path = ml::path::generic},
                     kind{.dtype = ml::dtype::float64, .digits = 24, .path = ml::path::converted},
                 }) {
                SCOPED_TRACE(std::format("{} {} the arithmetic of 16 and 64 bits", dtype,
                                         withheld ? "without" : "with"));
                const auto shares = ml::uniform(key, {25, 40}, dtype);
                const auto again = ml::uniform(key, {one_more_than_seven_groups}, dtype);
                const auto bells = ml::normal(key, {8, 125}, dtype);
                const auto done = engine().evaluate({shares, again, bells});
                ASSERT_TRUE(done) << done.error();

                const auto expected = shares_of(words, digits);
                EXPECT_EQ(read<double>(shares), expected);
                EXPECT_EQ(read<double>(again), std::ranges::to<std::vector>(
                                                   expected | std::views::take(one_more_than_seven_groups)));
                EXPECT_EQ(read<double>(bells), rounded<double>(dtype, normals));
                EXPECT_EQ(engine().path(shares), path);
            }
        }

        constexpr auto more_than_one_row_of_groups = std::uint64_t{(65535 * 128) + 3};
        const auto many = values_of<float>(ml::uniform(key, {more_than_one_row_of_groups}));
        for (const auto place : {std::uint64_t{65535 * 128} - 1, more_than_one_row_of_groups - 1}) {
            const auto block = static_cast<std::uint32_t>(place / 2);
            const auto word = threefry({block, 0}, key)[place % 2];
            EXPECT_EQ(many[place], shares_of({&word, 1}, 24).front()) << place;
        }
    }

    TEST_F(ml_random, dropout_keeps_its_share_and_the_mean) {
        make_engine();
        if (!ready()) {
            return;
        }

        constexpr auto rate = 0.3;
        constexpr auto count = 65536.0;
        const auto key = ml::random_key{20261224};
        const auto places = read<double>(ml::uniform(key, {256, 256}));
        for (const auto dtype : {ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16}) {
            SCOPED_TRACE(std::format("{}", dtype));
            const auto ones = ml::full({256, 256}, 1, dtype);
            const auto dropped = ml::dropout(ones, key, rate);
            const auto slope = ml::gradients(ml::sum(dropped), {ones}).front();
            const auto done = engine().evaluate({dropped, slope});
            ASSERT_TRUE(done) << done.error();

            const auto kept = rounded<double>(dtype, {1 / (1 - rate)}).front();
            const auto left = read<double>(dropped);
            ASSERT_EQ(left.size(), places.size());
            for (auto i = 0uz; i < left.size(); i++) {
                ASSERT_EQ(left[i], places[i] < rate ? 0 : kept) << i;
            }
            const auto zeros = static_cast<double>(std::ranges::count(left, 0.0));
            EXPECT_NEAR(zeros / count, rate, 4 * std::sqrt(rate * (1 - rate) / count));
            EXPECT_NEAR(std::accumulate(left.begin(), left.end(), 0.0) / count, 1, 0.01);
            EXPECT_EQ(read<double>(slope), left);
        }

        const auto value = numbers<double>(ml::dtype::float32, {3}, {-2, 0.5, 4});
        EXPECT_EQ(read<double>(ml::dropout(value, key, 0)), (std::vector{-2.0, 0.5, 4.0}));
        for (const auto wrong : {-0.5, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
            const auto refused = ml::dropout(value, key, wrong);
            ASSERT_TRUE(refused.error()) << wrong;
            EXPECT_EQ(refused.error()->code(), ml::error_code::invalid_argument);
        }

        const auto whole = ml::uniform(key, {3}, ml::dtype::int8);
        ASSERT_TRUE(whole.error());
        EXPECT_EQ(whole.error()->code(), ml::error_code::no_kernel);
        EXPECT_TRUE(whole.error()->detail().contains("float16, bfloat16, float32 or float64"))
            << whole.error()->detail();
    }
} // namespace
