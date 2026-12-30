#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <map>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#include <sys/time.h>
#endif

#include "gtest/gtest.h"

#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/cpu/blocks.hpp"
#include "rei/ml/backend/cpu/device.hpp"
#include "rei/ml/backend/cpu/products.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/cpu/engine.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/loss.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/recurrent.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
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
            const auto wanted = ml::array::make({letters, rows}, numbers);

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

    TEST_F(ml_cpu_engine, gradients_pass_a_constant_that_another_thread_evaluates) {
        constexpr auto rounds = 120;
        constexpr auto parts = 500;
        const auto shared = another_engine({});
        auto constant = ml::full({parts}, 0.0F);
        auto together = std::barrier{2};
        auto refused = 0;
        auto failed = 0;
        {
            const auto evaluating = std::jthread{[&] -> void {
                for (auto round = 0; round < rounds; round++) {
                    auto values = std::vector<ml::array>{};
                    for (auto part = 0; part < parts; part++) {
                        values.push_back(ml::full({1}, static_cast<float>(part)));
                    }
                    constant = ml::concatenate(values, 0);
                    values.clear();
                    together.arrive_and_wait();
                    refused += shared.evaluate({constant}) ? 0 : 1;
                    together.arrive_and_wait();
                }
            }};
            for (auto round = 0; round < rounds; round++) {
                together.arrive_and_wait();
                const auto weight = ml::full({parts}, 1.0F);
                const auto loss = ml::sum(constant * weight);
                for (auto again = 0; again < 10; again++) {
                    failed += ml::gradients(loss, {weight}).front().error() ? 1 : 0;
                }
                together.arrive_and_wait();
            }
        }
        EXPECT_EQ(refused, 0);
        EXPECT_EQ(failed, 0);
    }

    TEST_F(ml_cpu_engine, a_product_names_the_unit_that_multiplies_it) {
        make_engine();
        const auto units = ml::backend::cpu::matrix_units_here();
        const auto vectors = ml::backend::cpu::vector_unit();
        EXPECT_TRUE(engine().device_name().contains(vectors)) << engine().device_name();

        const auto numbers = ml::full({64, 64}, 1.0F);
        const auto steps = engine().explain({ml::matmul(numbers, numbers)});
        ASSERT_TRUE(steps) << steps.error();
        EXPECT_EQ(steps->front().kernel != vectors, units.sme2 || units.accelerate);
    }

    TEST_F(ml_cpu_engine, products_that_read_a_matrix_turned_never_take_another_for_it) {
        make_engine();
        auto random = std::mt19937{8};
        const auto weights = fractions(random, {48, 60});
        const auto lefts = std::pair{fractions(random, {70, 60}), fractions(random, {70, 24})};
        const auto upper = ml::slice(weights, 0, {.begin = 0, .end = 24});
        const auto lower = ml::slice(weights, 0, {.begin = 24, .end = 48});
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

#if !defined(_WIN32)
    std::atomic<std::int32_t> signals_taken{};

    class interruptions {
      private:
        struct sigaction m_user_before{};
        struct sigaction m_timer_before{};
        std::jthread m_sender{};

      public:
        interruptions() {
            struct sigaction counts{};
            counts.sa_handler = [](int /*signal*/) -> void { signals_taken++; };
            counts.sa_flags = SA_RESTART;
            ::sigaction(SIGUSR1, &counts, &m_user_before);
            ::sigaction(SIGPROF, &counts, &m_timer_before);

            const auto every = ::timeval{.tv_sec = 0, .tv_usec = 1000};
            const auto rings = ::itimerval{.it_interval = every, .it_value = every};
            ::setitimer(ITIMER_PROF, &rings, nullptr);
            m_sender = std::jthread{[interrupted = ::pthread_self()](const std::stop_token& ends) -> void {
                while (!ends.stop_requested()) {
                    ::pthread_kill(interrupted, SIGUSR1);
                    std::this_thread::sleep_for(std::chrono::microseconds{50});
                }
            }};
        }

        interruptions(const interruptions&) = delete;
        auto operator=(const interruptions&) -> interruptions& = delete;

        ~interruptions() {
            const auto never = ::itimerval{};
            ::setitimer(ITIMER_PROF, &never, nullptr);
            m_sender.request_stop();
            m_sender.join();
            std::signal(SIGUSR1, SIG_IGN);
            std::signal(SIGPROF, SIG_IGN);
            ::sigaction(SIGUSR1, &m_user_before, nullptr);
            ::sigaction(SIGPROF, &m_timer_before, nullptr);
        }
    };

    TEST_F(ml_cpu_engine, a_signal_during_a_product_changes_no_number) {
        auto random = std::mt19937{31};
        const auto left = fractions(random, {96, 256});
        const auto right = fractions(random, {256, 160});
        const auto small = fractions(random, {400, 16, 16});
        const auto square = fractions(random, {128, 128});
        const auto picture = fractions(random, {2, 8, 12, 12});
        const auto weight = fractions(random, {32, 8, 3, 3});
        const auto units = ml::backend::cpu::matrix_units_here();
        const auto large = units.accelerate ? fractions(random, {2048, 2048}) : square;

        using results = std::map<std::string_view, ml::tensor>;
        const auto computed_by = [&](const ml::cpu::engine& engine, bool with_a_large_one) -> results {
            const auto wide = ml::convert(square, ml::dtype::float64);
            const auto whole = ml::convert(square * 100.0F, ml::dtype::int8);
            const auto painted = ml::convolve(picture, weight, std::nullopt, {.padding = {1, 1}});
            const auto slopes = ml::gradients(ml::sum(painted * painted), {picture, weight});
            auto arrays = std::map<std::string_view, ml::array>{
                {"a product", ml::matmul(left, right)},
                {"a stack of small products", ml::matmul(small, small)},
                {"products added up", ml::matmul(left, right) + ml::matmul(left * 2.0F, right)},
                {"a product in float64", ml::matmul(wide, wide)},
                {"a product of bytes", ml::matmul(whole, whole)},
                {"a convolution", painted},
                {"the slope of its picture", slopes.front()},
                {"the slope of its weight", slopes.back()},
            };
            if (with_a_large_one) {
                arrays.emplace("a product that Accelerate would share out",
                               ml::sum(ml::matmul(large, large), {0}));
            }
            EXPECT_TRUE(engine.evaluate(arrays | std::views::values | std::ranges::to<std::vector>()));

            auto found = results{};
            for (const auto& [name, array] : arrays) {
                auto tensor = engine.read(array);
                EXPECT_TRUE(tensor) << name;
                if (tensor) {
                    found.emplace(name, std::move(*tensor));
                }
            }
            return found;
        };
        const auto are_same = [](std::span<const std::byte> one, std::span<const std::byte> other) -> bool {
            return one.size() == other.size() && std::memcmp(one.data(), other.data(), one.size()) == 0;
        };

        const auto turns = units.sme2 || units.accelerate ? 40 : 5;
        for (const auto threads : std::array{1uz, 4uz}) {
            SCOPED_TRACE(threads);
            const auto engine = *ml::cpu::engine::make({.threads = threads});
            const auto quiet = computed_by(engine, true);

            auto changed = std::map<std::string_view, std::int32_t>{};
            const auto interrupted = interruptions{};
            for (auto turn = 0; turn < turns; turn++) {
                for (const auto& [name, tensor] : computed_by(engine, turn % 20 == 0)) {
                    changed[name] += are_same(tensor.bytes(), quiet.at(name).bytes()) ? 0 : 1;
                }
            }
            for (const auto& [name, times] : changed) {
                EXPECT_EQ(times, 0) << name;
            }

            const auto taken = signals_taken.load();
            EXPECT_GT(taken, 0);
            ::raise(SIGUSR1);
            EXPECT_GT(signals_taken, taken);
        }
    }
#endif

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
