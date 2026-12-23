#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/adamw.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/sgd.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;
namespace safetensors = rei::formats::safetensors;

namespace {
    using ml::detail::operation;

    struct network {
        ml::array first;
        ml::array bias;
        ml::array second;

        [[nodiscard]] auto operator()(const ml::array& inputs) const -> ml::array {
            return ml::matmul(ml::tanh(ml::matmul(inputs, first) + bias), second);
        }

        [[nodiscard]] auto parameters() -> ml::parameters {
            return {{"first", first}, {"bias", bias}, {"second", second}};
        }
    };

    struct normalized_network {
        ml::array first;
        ml::batch_norm norm;
        ml::array second;

        [[nodiscard]] auto train(const ml::array& inputs) -> ml::array {
            return ml::matmul(ml::tanh(norm.train(ml::matmul(inputs, first))), second);
        }

        [[nodiscard]] auto parameters() -> ml::parameters {
            return {{"first", first}, {"norm", norm}, {"second", second}};
        }
    };

    struct training {
        ::network network;
        ml::adamw_state state;
        std::mt19937 random;

        [[nodiscard]] auto parameters() -> ml::parameters {
            return {{"network", network}, {"averages", state}};
        }
    };

    class ml_optimizer : public ml::tests::engines {
      private:
        static auto _drawn(std::mt19937& random, std::uint64_t rows, std::uint64_t columns) -> ml::array {
            auto values = std::vector<float>(rows * columns);
            std::ranges::generate(
                values, [&] -> float { return (static_cast<float>(random() >> 8U) / 0x1p23F) - 1.0F; });

            return array_of<float>(ml::dtype::float32, {rows, columns}, values);
        }

      protected:
        static auto stored(ml::dtype dtype, const std::string& name) -> ml::array {
            const auto found = reference().find(name);
            return ml::array{*ml::convert(found->get(), dtype)};
        }

        static auto begun() -> training {
            auto random = std::mt19937{7};
            auto made = ::network{
                .first = _drawn(random, 2, 16),
                .bias = ml::full({16}, 0.0F),
                .second = _drawn(random, 16, 1),
            };
            auto state = ml::adamw_state::make(made.parameters());

            return {.network = std::move(made), .state = std::move(state), .random = random};
        }

        [[nodiscard]] auto losses_of(training& run, std::uint32_t steps) const -> std::vector<float> {
            auto losses = std::vector<float>{};
            for (auto i = 0U; i < steps; i++) {
                const auto inputs = _drawn(run.random, 32, 2);
                const auto targets = ml::sum(inputs * inputs, {1});
                const auto difference = run.network(inputs) - targets;
                const auto loss = ml::mean(difference * difference);
                const auto slopes = ml::gradients(loss, run.network.parameters());

                auto wanted = ml::adamw(run.network.parameters(), slopes, run.state, {.rate = 1e-2});
                wanted.push_back(loss);
                const auto done = engine().evaluate(wanted);
                EXPECT_TRUE(done) << done.error();
                losses.push_back(values_of<float>(loss).front());
            }

            return losses;
        }

        template <typename StateType> auto expect_steady_steps(const auto& optimize) const -> void {
            auto random = std::mt19937{7};
            auto network = ::normalized_network{
                .first = _drawn(random, 2, 16),
                .norm = ml::batch_norm::make(16),
                .second = _drawn(random, 16, 1),
            };
            auto state = StateType::make(network.parameters());

            auto held = ml::parameters{{"state", state}, {"network", network}};
            auto used = std::vector<std::uint64_t>{};
            for (auto step = 1; step <= 200; step++) {
                const auto inputs = _drawn(random, 32, 2);
                const auto difference = network.train(inputs) - ml::sum(inputs * inputs, {1});
                const auto loss = ml::mean(difference * difference);
                const auto slopes = ml::gradients(loss, network.parameters());

                auto wanted = optimize(network.parameters(), slopes, state);
                ASSERT_EQ(wanted.size(), held.entries().size());
                for (const auto& [given, entry] : std::views::zip(wanted, held.entries())) {
                    ASSERT_EQ(operation::id_of(given), operation::id_of(entry.array)) << entry.name;
                }

                wanted.push_back(loss);
                const auto done = engine().evaluate(wanted);
                ASSERT_TRUE(done) << done.error();
                for (const auto& entry : held.entries()) {
                    ASSERT_TRUE(entry.array.get().evaluated()) << entry.name;
                }
                if (step == 20 || step == 200) {
                    EXPECT_TRUE(device().wait(*done));
                    used.push_back(engine().memory().used);
                }
            }
            EXPECT_EQ(used.front(), used.back());
        }

        [[nodiscard]] auto saved(training& run) const -> std::vector<std::byte> {
            auto file = ml::model{};
            for (const auto& [name, array, kind] : run.parameters().entries()) {
                EXPECT_TRUE(file.add(name, *engine().read(array)));
            }

            auto random = std::ostringstream{};
            random << run.random;
            file.metadata()["random"] = random.str();
            file.metadata()["steps"] = std::to_string(run.state.steps);

            return *safetensors::serialize(file);
        }

        static auto loaded(std::span<const std::byte> bytes) -> training {
            const auto file = *safetensors::parse(bytes);
            auto run = begun();
            const auto left = ml::assign(run.parameters(), file);
            EXPECT_TRUE(left && left->empty());

            std::istringstream{file.metadata().at("random")} >> run.random;
            run.state.steps = std::stoull(file.metadata().at("steps"));

            return run;
        }
    };

    TEST_F(ml_optimizer, adamw_equals_pytorch_over_five_steps) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto& [dtype, tolerance] :
             {std::pair{ml::dtype::float32, 1e-6}, std::pair{ml::dtype::float64, 1e-14}}) {
            if (dtype == ml::dtype::float64 && !device().has(gpu::vk::feature::shader_float64)) {
                continue;
            }

            SCOPED_TRACE(ml::to_string(dtype));
            auto weights = std::array{stored(dtype, "adamw.0.start"), stored(dtype, "adamw.1.start")};
            const auto parameters = ml::parameters{{"first", weights[0]}, {"second", weights[1]}};
            auto state = ml::adamw_state::make(parameters);

            for (auto step = 0; step < 5; step++) {
                const auto slopes = std::array{
                    stored(dtype, std::format("adamw.0.slope.{}", step)),
                    stored(dtype, std::format("adamw.1.slope.{}", step)),
                };
                const auto wanted = ml::adamw(parameters, slopes, state,
                                              {
                                                  .rate = 1e-2 / (step + 1),
                                                  .betas = {0.9, 0.99},
                                                  .epsilon = 1e-6,
                                                  .weight_decay = 0.1,
                                              });
                const auto done = engine().evaluate(wanted);
                ASSERT_TRUE(done) << done.error();
                EXPECT_EQ(wanted | std::views::transform(operation::id_of) | std::ranges::to<std::vector>(),
                          (std::vector{
                              operation::id_of(state.means),
                              operation::id_of(state.squares),
                              operation::id_of(weights[0]),
                              operation::id_of(weights[1]),
                          }));
                EXPECT_TRUE(state.means.evaluated() && state.squares.evaluated());

                for (auto place = 0uz; place < weights.size(); place++) {
                    EXPECT_TRUE(weights[place].evaluated());

                    const auto found = read<double>(weights[place]);
                    const auto expected = read<double>(
                        stored(ml::dtype::float64, std::format("adamw.{}.result.{}", place, step)));
                    ASSERT_EQ(found.size(), expected.size());
                    for (auto i = 0uz; i < found.size(); i++) {
                        EXPECT_NEAR(found[i], expected[i], tolerance)
                            << "step " << step << ", array " << place << ", element " << i;
                    }
                }
            }
            EXPECT_EQ(state.steps, 5U);
        }
    }

    TEST_F(ml_optimizer, adamw_changes_nothing_when_a_slope_or_an_average_does_not_fit) {
        auto weight = ml::full({3, 5}, 1.0F);
        auto bias = ml::full({4}, 1.0F);
        const auto parameters = ml::parameters{{"weight", weight}, {"bias", bias}};
        auto state = ml::adamw_state::make(parameters);

        const auto arrays = [&] -> std::array<std::uint64_t, 4> {
            return {
                operation::id_of(weight),
                operation::id_of(bias),
                operation::id_of(state.means),
                operation::id_of(state.squares),
            };
        };
        auto before = arrays();
        const auto check = [&](const std::vector<ml::array>& slopes, ml::error_code code) -> void {
            const auto result = ml::adamw(parameters, slopes, state);
            ASSERT_EQ(result.size(), 1U);
            ASSERT_TRUE(result.front().error());
            EXPECT_EQ(result.front().error()->code(), code) << *result.front().error();
            EXPECT_EQ(arrays(), before);
            EXPECT_EQ(state.steps, 0U);
        };

        const auto of_weight = ml::full({3, 5}, 0.5F);
        const auto of_bias = ml::full({4}, 0.5F);
        check({of_weight}, ml::error_code::invalid_argument);
        check({ml::sum(of_weight, {2}), of_bias}, ml::error_code::invalid_argument);
        check({of_weight, ml::reshape(of_bias, {3})}, ml::error_code::shape_mismatch);
        check({ml::full({5, 3}, 0.5F), of_bias}, ml::error_code::shape_mismatch);
        check({ml::convert(of_weight, ml::dtype::float16), ml::convert(of_bias, ml::dtype::float16)},
              ml::error_code::shape_mismatch);

        const auto average = state.means;
        const auto of_one = ml::full({1}, 0.0F);
        for (const auto& foreign : {
                 ml::adamw_state{.means = of_one, .squares = average},
                 ml::adamw_state{.means = average, .squares = of_one},
             }) {
            state = foreign;
            before = arrays();
            check({of_weight, of_bias}, ml::error_code::shape_mismatch);
        }
    }

    TEST_F(ml_optimizer, a_step_gives_back_the_running_statistics) {
        make_engine();
        if (!ready()) {
            return;
        }

        using slopes = std::vector<ml::array>;
        expect_steady_steps<ml::adamw_state>([](const ml::parameters& parameters, const slopes& slopes,
                                                ml::adamw_state& state) -> std::vector<ml::array> {
            return ml::adamw(parameters, slopes, state, {.rate = 1e-2});
        });
        expect_steady_steps<ml::sgd_state>([](const ml::parameters& parameters, const slopes& slopes,
                                              ml::sgd_state& state) -> std::vector<ml::array> {
            return ml::sgd(parameters, slopes, state);
        });
    }

    TEST_F(ml_optimizer, a_run_saved_at_step_100_goes_on_exactly) {
        make_engine();
        if (!ready()) {
            return;
        }

        auto file = std::vector<std::byte>{};
        auto expected = std::vector<float>{};
        {
            auto run = begun();
            const auto first_half = losses_of(run, 100);
            file = saved(run);
            expected = losses_of(run, 100);
            EXPECT_LT(expected.back(), first_half.front() / 4);
        }

        make_engine();
        auto resumed = loaded(file);
        EXPECT_EQ(losses_of(resumed, 100), expected);
    }
} // namespace
