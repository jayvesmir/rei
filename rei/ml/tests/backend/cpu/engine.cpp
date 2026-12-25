#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <optional>
#include <random>
#include <ranges>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/device.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/cpu/engine.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/loss.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/recurrent.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using bits = std::vector<std::uint32_t>;

    constexpr auto mebibyte = std::uint64_t{1024 * 1024};

    class ml_cpu_engine : public ml::tests::engines {
      protected:
        static auto trained_on(std::size_t threads) -> std::vector<std::pair<std::string, bits>> {
            constexpr auto letters = std::uint64_t{6};
            constexpr auto rows = std::uint64_t{32};
            constexpr auto width = std::uint64_t{256};
            constexpr auto classes = std::uint64_t{65};

            const auto engine = *ml::cpu::engine::make({.threads = threads});
            auto random = std::mt19937{3};
            auto cell = ml::lstm::make(random, {.inputs = width, .outputs = width});
            auto head = ml::linear::make(random, {.inputs = width, .outputs = classes});
            const auto parameters = [&] -> ml::parameters { return {{"cell", cell}, {"head", head}}; };
            auto averages = ml::adamw_state::make(parameters());

            const auto given = fractions(random, {letters, rows, width});
            auto numbers = std::vector<std::int32_t>(letters * rows);
            for (auto& number : numbers) {
                number = static_cast<std::int32_t>(random() % classes);
            }
            const auto wanted = array_of<std::int32_t>(ml::dtype::int32, {letters, rows}, numbers);

            for (auto step = 0; step < 3; step++) {
                const auto zeros = ml::full({rows, width}, 0.0F);
                auto state = ml::lstm_state{.output = zeros, .cell = zeros};
                auto outputs = std::vector<ml::array>{};
                for (auto letter = std::uint64_t{}; letter < letters; letter++) {
                    const auto seen = ml::slice(given, 0, {.begin = letter, .end = letter + 1});
                    state = cell(ml::reshape(seen, {rows, width}), state);
                    outputs.push_back(ml::reshape(state.output, {1, rows, width}));
                }
                const auto loss = ml::cross_entropy(head(ml::concatenate(outputs, 0)), wanted);
                const auto slopes = ml::gradients(loss, parameters());
                const auto updated = ml::adamw(parameters(), slopes, averages, {.rate = 1e-2});
                const auto done = engine.evaluate(updated);
                EXPECT_TRUE(done) << done.error();
            }

            auto trained = std::vector<std::pair<std::string, bits>>{};
            for (const auto& entry : parameters().entries()) {
                trained.emplace_back(entry.name, values_of<std::uint32_t>(engine, entry.array));
            }

            return trained;
        }
    };

    TEST_F(ml_cpu_engine, what_it_cannot_do_is_refused_by_name) {
        make_engine();
        const auto shaded = ml::run({.source = std::string{"[numthreads(1, 1, 1)] void main() {}"}},
                                    {floats({2}, {1, 2})}, {{.dtype = ml::dtype::float32, .shape = {2}}})
                                .front();
        const auto refused = engine().evaluate({shaded});
        ASSERT_TRUE(has_error(refused, ml::error_code::no_kernel));
        EXPECT_TRUE(refused.error().detail().contains("the CPU engine runs no shaders"))
            << refused.error().detail();

        const auto too_wide = ml::full({1, 1, 1, (std::uint64_t{1} << 23U) + 1}, 1.0F);
        EXPECT_TRUE(has_error(engine().evaluate({ml::resize(too_wide, {1, 4})}), ml::error_code::too_large));

        EXPECT_TRUE(has_error(ml::cpu::engine::make({.threads = 0}), ml::error_code::invalid_argument));
        EXPECT_TRUE(
            has_error(ml::backend::cpu::device::allocate(std::uint64_t{1} << 60U, ml::backend::use::arrays),
                      out_of_memory));
    }

    TEST_F(ml_cpu_engine, any_number_of_threads_trains_to_the_same_bits) {
        const auto alone = trained_on(1);
        for (const auto threads : std::array{2uz, 4uz, 7uz}) {
            SCOPED_TRACE(threads);
            const auto together = trained_on(threads);
            ASSERT_EQ(together.size(), alone.size());
            for (auto i = 0uz; i < alone.size(); i++) {
                EXPECT_TRUE(together[i] == alone[i]) << alone[i].first;
            }
        }
    }

    TEST_F(ml_cpu_engine, products_added_up_in_one_step_are_those_of_separate_steps) {
        make_engine();
        const auto apart = another_engine({.fuse = false});
        auto random = std::mt19937{5};
        const auto whole_numbers = [&](const ml::shape& shape) -> ml::array {
            auto values = std::vector<float>(*shape.elements());
            for (auto& value : values) {
                value = static_cast<float>(random() % 9) - 4;
            }
            return floats(shape, values);
        };

        const auto units = ml::backend::cpu::matrix_units_here();
        const auto has_matrices = units.sme2 || units.accelerate;
        for (const auto& [rows, columns] : {std::pair{5U, 3U}, std::pair{10U, 10U}, std::pair{70U, 96U}}) {
            SCOPED_TRACE(rows);
            const auto plain = std::array{whole_numbers({2, rows, 7}), whole_numbers({2, 7, columns})};
            const auto turned = std::array{whole_numbers({2, columns, 40}), whole_numbers({2, 40, rows})};
            const auto view = std::array{whole_numbers({2, 9, rows}), whole_numbers({2, columns, 9})};
            const auto made = [&] -> ml::array {
                const auto of_views =
                    ml::matmul(ml::transpose(view[0], {0, 2, 1}), ml::transpose(view[1], {0, 2, 1}));
                const auto of_turned = ml::matmul(turned[0], turned[1]);
                return (ml::matmul(plain[0], plain[1]) + ml::transpose(of_turned, {0, 2, 1})) + of_views;
            };
            const auto joined = made();
            const auto steps = engine().explain({joined});
            ASSERT_TRUE(steps) << steps.error();
            ASSERT_EQ(steps->size(), 1U);
            EXPECT_EQ(steps->front().path, ml::path::generic);
            EXPECT_EQ(steps->front().kernel != ml::backend::cpu::vector_unit(), has_matrices && rows > 5);
            EXPECT_EQ(values_of<float>(joined), values_of<float>(apart, made()));
        }
    }

    TEST_F(ml_cpu_engine, a_sum_takes_a_product_that_was_computed_before_as_it_is) {
        make_engine();
        auto random = std::mt19937{6};
        const auto sum = [&] -> ml::array {
            const auto before = ml::matmul(fractions(random, {40, 50}), fractions(random, {50, 60}));
            EXPECT_TRUE(engine().evaluate({before}));
            return before + ml::matmul(fractions(random, {40, 50}), fractions(random, {50, 60}));
        }();

        random.seed(6);
        const auto product = [&] -> ml::array {
            return ml::matmul(fractions(random, {40, 50}), fractions(random, {50, 60}));
        };
        const auto first = values_of<float>(product());
        const auto second = values_of<float>(product());
        const auto found = values_of<float>(sum);
        for (auto i = 0uz; i < found.size(); i++) {
            EXPECT_EQ(found[i], first[i] + second[i]) << i;
        }
    }

    TEST_F(ml_cpu_engine, threads_that_evaluate_on_one_engine_take_turns) {
        constexpr auto at_once = 4;
        constexpr auto rounds = 400;
        constexpr auto steps = 20;
        const auto shared = another_engine({.fuse = false});
        auto right = std::atomic<std::int32_t>{};
        {
            auto threads = std::vector<std::jthread>{};
            for (auto thread = 0; thread < at_once; thread++) {
                threads.emplace_back([&, first = static_cast<float>(thread)] -> void {
                    for (auto round = 0; round < rounds; round++) {
                        auto value = ml::full({64}, first);
                        for (auto step = 0; step < steps; step++) {
                            value = value + 1.0F;
                        }
                        const auto done = shared.evaluate({value});
                        const auto read = shared.read(value);
                        right += done && read && read->values<float>()->back() == first + steps ? 1 : 0;
                    }
                });
            }
        }
        EXPECT_EQ(right, at_once * rounds);
    }

    TEST_F(ml_cpu_engine, plain_multiplies_in_vectors_only) {
        const auto unit_with = [&](ml::preference prefer) -> std::optional<std::string_view> {
            const auto numbers = ml::full({64, 64}, 1.0F);
            const auto steps = another_engine({.prefer = prefer}).explain({ml::matmul(numbers, numbers)});
            EXPECT_TRUE(steps);
            return steps ? steps->front().kernel : std::nullopt;
        };
        const auto units = ml::backend::cpu::matrix_units_here();
        const auto vectors = ml::backend::cpu::vector_unit();
        make_engine();
        EXPECT_TRUE(engine().device_name().contains(vectors)) << engine().device_name();
        EXPECT_EQ(unit_with(ml::preference::plain), vectors);
        EXPECT_EQ(unit_with(ml::preference::speed) != vectors, units.sme2 || units.accelerate);
    }

    TEST_F(ml_cpu_engine, products_that_read_a_matrix_turned_never_take_another_for_it) {
        make_engine();
        auto random = std::mt19937{8};
        const auto weights = fractions(random, {48, 60});
        const auto lefts = std::pair{fractions(random, {70, 60}), fractions(random, {70, 24})};
        const auto upper = ml::slice(weights, 0, {0, 24});
        const auto lower = ml::slice(weights, 0, {24, 48});
        const auto shaped = ml::reshape(upper, {60, 24});
        ASSERT_TRUE(engine().evaluate({upper, lower, shaped}));

        const auto products_with = [&](const auto& turned) -> std::vector<ml::array> {
            auto products = std::vector<ml::array>{};
            const auto multiply_by = [&](const ml::array& matrix, const ml::array& left) -> void {
                products.push_back(ml::matmul(left, turned(matrix)));
                products.push_back(ml::matmul(left * 2.0F, turned(matrix)));
            };
            multiply_by(upper, lefts.first);
            multiply_by(lower, lefts.first);
            multiply_by(shaped, lefts.second);
            for (auto turn = 0; turn < 4; turn++) {
                multiply_by(upper * ml::max(products.back()), lefts.first);
            }
            return products;
        };
        const auto products =
            products_with([](const ml::array& matrix) -> ml::array { return ml::transpose(matrix, {1, 0}); });
        ASSERT_TRUE(engine().evaluate(products));
        const auto separate = products_with(
            [](const ml::array& matrix) -> ml::array { return ml::transpose(matrix, {1, 0}) + 0.0F; });
        ASSERT_TRUE(engine().evaluate(separate));
        for (const auto& [product, expected] : std::views::zip(products, separate)) {
            EXPECT_EQ(values_of<float>(product), values_of<float>(expected));
        }
    }

    TEST_F(ml_cpu_engine, its_threads_sleep_between_evaluations) {
#if defined(_WIN32)
        GTEST_SKIP() << "clock() counts the time that passes here, not the time that is computed";
#else
        const auto engine = *ml::cpu::engine::make({.memory_limit = 8 * mebibyte, .threads = 4});
        for (const auto rows : {std::uint64_t{1024}, std::uint64_t{4096}}) {
            SCOPED_TRACE(rows == 1024 ? "after an evaluation" : "after a refused one");
            const auto wide = ml::tanh(ml::full({rows, 1024}, 0.5F)) + 1.0F;
            EXPECT_EQ(engine.evaluate({wide}).has_value(), rows == 1024);

            constexpr auto idle = std::chrono::milliseconds{100};
            const auto before = std::clock();
            std::this_thread::sleep_for(idle);
            const auto computed = static_cast<double>(std::clock() - before) / CLOCKS_PER_SEC;
            EXPECT_LT(computed, std::chrono::duration<double>{idle}.count() / 2);
        }
#endif
    }
} // namespace
