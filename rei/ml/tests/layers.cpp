#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/loss.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/pool.hpp"
#include "rei/ml/random.hpp"
#include "rei/ml/sgd.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;

namespace {
    using ml::detail::operation;

    using layer = std::function<auto(std::span<const ml::array>)->ml::array>;

    struct sample {
        std::string name;
        std::vector<std::string> inputs;
        std::vector<std::string> constants{};
        double factor{1};
        double error{0x1p-20};
        ::layer layer;
    };

    constexpr auto batches = std::array{
        ml::batch_options{},
        ml::batch_options{.epsilon = 0.02, .momentum = 0.3},
    };

    static_assert(ml::pool_options{}.window == std::array{2U, 2U});
    static_assert(ml::pool_options{}.stride == std::nullopt);
    static_assert(ml::pool_options{}.padding == std::array{0U, 0U});
    static_assert(ml::batch_options{}.epsilon == 1e-5 && ml::batch_options{}.momentum == 0.1);
    static_assert(ml::sgd_options{}.rate == 1e-2 && ml::sgd_options{}.momentum == 0.9);
    static_assert(ml::sgd_options{}.weight_decay == 0);

    class ml_layers : public ml::tests::engines {
      protected:
        [[nodiscard]] auto error_in(ml::dtype dtype, std::span<const ml::array> arrays, double error) const
            -> double {
            const auto steps = engine().explain(arrays);
            EXPECT_TRUE(steps) << steps.error();
            const auto is_narrowed =
                steps && std::ranges::contains(*steps, ml::path::converted, &ml::engine_step::path);

            return dtype == ml::dtype::float64 && !is_narrowed ? error * 0x1p-29 : error;
        }

        auto make_narrowing_engine() -> void { make_engine({}, {.narrow_float64 = true}); }

        static auto numbers_of(const std::string& name) -> std::vector<double> {
            return doubles_of(reference().find(name)->get());
        }

        static auto turned(const ml::array& value) -> ml::array {
            const auto rank = static_cast<std::int32_t>(value.shape().extents().size());
            const auto order = std::views::iota(0, rank) | std::views::reverse | std::ranges::to<ml::axes>();
            return part_of_a_larger_one(value, order);
        }

        static auto with_slopes(const layer& layer, std::span<const ml::array> given, std::size_t count,
                                const ml::array& slope) -> std::vector<ml::array> {
            const auto result = layer(given);
            auto arrays = ml::gradients(ml::sum(result * slope), given.first(count));
            arrays.insert(arrays.begin(), result);

            return arrays;
        }

        auto expect_near(ml::dtype dtype, const std::vector<double>& found, const std::vector<double>& exact,
                         double error) const -> void {
            ASSERT_FALSE(exact.empty());

            const auto size_of = [](double value) -> double { return std::abs(value); };
            const auto largest = std::ranges::max(exact | std::views::transform(size_of));
            expect_within(dtype, found, exact, error * largest);
        }

        auto expect_reference(const sample& sample) const -> void {
            SCOPED_TRACE(sample.name);
            const auto count = sample.inputs.size();
            const auto times = [&](std::span<const ml::array> given,
                                   double factor) -> std::vector<ml::array> {
                auto grown = std::ranges::to<std::vector>(given);
                if (factor != 1) {
                    grown.front() = grown.front() * factor;
                }

                return grown;
            };

            for (const auto dtype : ml::detail::floating_dtypes) {
                SCOPED_TRACE(ml::to_string(dtype));
                const auto is_narrow = ml::bits(dtype) < 32;
                const auto factor = is_narrow ? 1.0 : sample.factor;
                const auto widened = [&](const ml::array& array) -> ml::array {
                    return ml::convert(array, is_narrow ? ml::dtype::float32 : dtype);
                };

                auto given = std::vector<ml::array>{};
                for (const auto& input : sample.inputs) {
                    given.push_back(stored(dtype, std::format("{}.{}", sample.name, input)));
                }
                for (const auto& constant : sample.constants) {
                    given.push_back(stored(dtype, constant));
                }
                const auto wide = given | std::views::transform(widened) | std::ranges::to<std::vector>();
                const auto slope = stored(dtype, sample.name + ".slope");

                const auto dense = [&](std::span<const ml::array> inputs) -> ml::array {
                    return sample.layer(times(inputs, factor));
                };
                const auto from_views = [&](std::span<const ml::array> inputs) -> ml::array {
                    return sample.layer(times(inputs, factor) | std::views::transform(turned) |
                                        std::ranges::to<std::vector>());
                };

                const auto arrays = with_slopes(dense, given, count, slope);
                const auto allowed = error_in(dtype, arrays, sample.error);
                const auto found = read_all<double>(arrays);
                const auto found_from_views = read_all<double>(with_slopes(from_views, given, count, slope));
                const auto in_float32 =
                    is_narrow ? read_all<double>(with_slopes(dense, wide, count, widened(slope))) : found;

                for (auto place = 0uz; place < found.size(); place++) {
                    const auto part = place == 0 ? "result" : sample.inputs[place - 1] + "_slope";
                    SCOPED_TRACE(part);
                    if (is_narrow) {
                        expect_near(dtype, found[place], in_float32[place], 0);
                    } else {
                        expect_near(dtype, found[place], numbers_of(std::format("{}.{}", sample.name, part)),
                                    allowed);
                    }
                    expect_near(dtype, found_from_views[place], in_float32[place], allowed);
                }

                const auto part = ml::slice(given.front(), 0, {.begin = 0, .end = 1});
                const auto spread = ml::broadcast(part, given.front().shape());
                const auto result_of = [&](const ml::array& value) -> std::vector<double> {
                    auto inputs = given;
                    inputs.front() = value;
                    return read<double>(sample.layer(inputs));
                };
                expect_near(dtype, result_of(spread), result_of(spread * 1), allowed);
            }
        }

        static auto options_of(const std::string& name) -> ml::pool_options {
            const auto numbers = *reference().find(name + ".options")->get().values<std::uint32_t>();
            const auto window = std::array{numbers[0], numbers[1]};
            const auto stride = std::array{numbers[2], numbers[3]};

            return {
                .window = window,
                .stride = stride == window ? std::nullopt : std::optional{stride},
                .padding = {numbers[4], numbers[5]},
            };
        }
    };

    TEST_F(ml_layers, pools_equal_pytorch_in_every_dtype) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        for (const auto index : {0, 1, 2, 3}) {
            const auto name = std::format("max_pool.{}", index);
            const auto options = options_of(name);
            expect_reference({
                .name = name,
                .inputs = {"value"},
                .error = 0,
                .layer = [=](std::span<const ml::array> given) -> ml::array {
                    return ml::max_pool(given[0], options);
                },
            });
        }
        for (const auto index : {0, 1}) {
            const auto name = std::format("average_pool.{}", index);
            const auto options = options_of(name);
            expect_reference({
                .name = name,
                .inputs = {"value"},
                .layer = [=](std::span<const ml::array> given) -> ml::array {
                    return ml::average_pool(given[0], options);
                },
            });
        }
    }

    TEST_F(ml_layers, equal_values_share_a_slope_across_windows) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        const auto slopes_of = [&](ml::dtype dtype, const std::vector<double>& values,
                                   const ml::pool_options& options) -> std::vector<std::vector<double>> {
            const auto value = numbers<double>(dtype, {1, 1, 3, 3}, values);
            const auto slope = numbers<double>(dtype, {1, 1, 2, 2}, {12, 24, 36, 48});
            const auto other = numbers<double>(dtype, {1, 1, 3, 3}, {4, 8, 12, 16, 20, 24, 28, 32, 36});
            const auto pulled = [](const ml::array& result, const ml::array& weights,
                                   const ml::array& from) -> ml::array {
                return ml::gradients(ml::sum(turned(result) * turned(weights)), {from}).front();
            };

            const auto first = pulled(ml::max_pool(value, options), slope, value);
            const auto second = pulled(first, other, slope);
            const auto third = pulled(second, slope, other);
            return read_all<double>(std::array{first, second, third});
        };

        for (const auto dtype : ml::detail::floating_dtypes) {
            SCOPED_TRACE(ml::to_string(dtype));
            for (const auto& options : {
                     ml::pool_options{.window = {2, 2}, .stride = std::array{1U, 1U}},
                     ml::pool_options{.window = {3, 3}, .stride = std::array{2U, 2U}, .padding = {1, 1}},
                 }) {
                const auto of_equals = std::vector<double>{3, 9, 6, 12, 30, 18, 9, 21, 12};
                EXPECT_EQ(slopes_of(dtype, std::vector(9, -7.0), options),
                          (std::vector<std::vector<double>>{of_equals, {12, 16, 24, 28}, of_equals}));

                const auto of_some = std::vector<double>{6, 0, 0, 24, 0, 48, 18, 0, 24};
                EXPECT_EQ(slopes_of(dtype, {5, 1, 1, 5, 1, 2, 5, 1, 2}, options),
                          (std::vector<std::vector<double>>{of_some, {10, 24, 22, 30}, of_some}));
            }
        }
    }

    TEST_F(ml_layers, pools_take_each_pixel_of_their_windows_and_no_other) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        const auto slope_of = [](const ml::array& result, const ml::array& value) -> ml::array {
            return ml::gradients(ml::sum(result * 48), {value}).front();
        };
        for (const auto& [side, is_a_kernel] :
             {std::pair{5U, true}, std::pair{64U, true}, std::pair{65U, false}}) {
            SCOPED_TRACE(side);
            const auto drawn = ml::uniform({side}, {2, 3, side, side}) * 64;
            const auto value = ml::convert(ml::convert(drawn, ml::dtype::int32), ml::dtype::float32);
            const auto pooled = ml::max_pool(value, {.window = {side, side}});
            const auto largest = ml::max(value, {2, 3});

            const auto steps = engine().explain({pooled});
            ASSERT_TRUE(steps) << steps.error();
            EXPECT_EQ(std::ranges::contains(*steps, "max_pool", &ml::engine_step::operation), is_a_kernel);

            const auto found = read_all<double>(
                std::array{pooled, slope_of(pooled, value), largest, slope_of(largest, value)});
            EXPECT_EQ(found[0], found[2]);
            EXPECT_EQ(found[1], found[3]);
        }

        const auto even = ml::full({1, 1, 9, 9}, 7);
        const auto overlapping = ml::max_pool(even, {.window = {5, 5}, .stride = std::array{1U, 1U}});
        const auto windows_over = std::views::iota(0uz, 81uz) |
                                  std::views::transform([](std::size_t index) -> double {
                                      const auto down = std::min(index / 9, 8 - (index / 9)) + 1;
                                      const auto across = std::min(index % 9, 8 - (index % 9)) + 1;
                                      return static_cast<double>(down * across);
                                  }) |
                                  std::ranges::to<std::vector>();
        expect_near(ml::dtype::float32,
                    read<double>(ml::gradients(ml::sum(overlapping * 25), {even}).front()), windows_over,
                    0x1p-20);

        constexpr auto none = std::numeric_limits<double>::quiet_NaN();
        const auto apart =
            ml::pool_options{.window = {2, 2}, .stride = std::array{3U, 3U}, .padding = {1, 1}};
        for (const auto dtype : ml::detail::floating_dtypes) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto value =
                numbers<double>(dtype, {1, 1, 4, 4}, {none, 9, 2, 5, 9, 9, 9, 9, 1, 9, 4, 1, 3, 9, 4, 0});
            const auto pooled = ml::max_pool(value, apart);
            const auto found = read_all<double>(std::array{pooled, slope_of(pooled, value)});
            ASSERT_EQ(found[0].size(), 4U);
            EXPECT_TRUE(std::isnan(found[0][0])) << found[0][0];
            EXPECT_EQ(found[0] | std::views::drop(1) | std::ranges::to<std::vector>(),
                      (std::vector<double>{5, 3, 4}));
            EXPECT_EQ(found[1], (std::vector<double>{0, 0, 0, 48, 0, 0, 0, 0, 0, 0, 24, 0, 48, 0, 24, 0}));
        }
    }

    TEST_F(ml_layers, slopes_of_pools_are_rounded_once_where_windows_overlap) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto options = ml::pool_options{.window = {3, 3}, .stride = std::array{1U, 1U}};
        for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
            for (const auto pool : {&ml::max_pool, &ml::average_pool}) {
                const auto slope_in = [&](ml::dtype computed_in) -> std::vector<double> {
                    const auto stored = [&](std::uint32_t key, const ml::shape& shape) -> ml::array {
                        return ml::convert(ml::normal({key}, shape, dtype), computed_in);
                    };
                    const auto whole = ml::convert(stored(3, {1, 2, 9, 9}), ml::dtype::int32);
                    const auto value = ml::convert(whole, computed_in);
                    const auto pooled = pool(value, options, std::source_location::current());
                    const auto loss = ml::sum(pooled * stored(4, {1, 2, 7, 7}));
                    return read<double>(ml::convert(ml::gradients(loss, {value}).front(), dtype));
                };
                EXPECT_EQ(slope_in(dtype), slope_in(ml::dtype::float32)) << ml::to_string(dtype);
            }
        }
    }

    TEST_F(ml_layers, norms_equal_pytorch_in_every_dtype) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        for (auto index = 0uz; index < batches.size(); index++) {
            const auto name = std::format("batch_norm.{}", index);
            const auto batch_norm_of = [=](std::span<const ml::array> given) -> ml::batch_norm {
                return {
                    .weight = given[1],
                    .bias = given[2],
                    .statistics = {.mean = given[3], .variance = given[4]},
                    .options = batches[index],
                };
            };
            expect_reference({
                .name = name + ".used",
                .inputs = {"value", "weight", "bias"},
                .constants = {name + ".mean", name + ".variance"},
                .layer = [=](std::span<const ml::array> given) -> ml::array {
                    return batch_norm_of(given)(given[0]);
                },
            });
            expect_reference({
                .name = name + ".trained",
                .inputs = {"value", "weight", "bias"},
                .constants = {name + ".mean", name + ".variance"},
                .layer = [=](std::span<const ml::array> given) -> ml::array {
                    return batch_norm_of(given).train(given[0]);
                },
            });
        }

        expect_reference({
            .name = "group_norm",
            .inputs = {"value", "weight", "bias"},
            .layer = [](std::span<const ml::array> given) -> ml::array {
                const auto norm =
                    ml::group_norm{.weight = given[1], .bias = given[2], .groups = 2, .epsilon = 0.01};
                return norm(given[0]);
            },
        });
        expect_reference({
            .name = "layer_norm",
            .inputs = {"value", "weight", "bias"},
            .layer = [](std::span<const ml::array> given) -> ml::array {
                return ml::layer_norm{.weight = given[1], .bias = given[2], .epsilon = 0.01}(given[0]);
            },
        });
        expect_reference({
            .name = "rms_norm",
            .inputs = {"value", "weight"},
            .layer = [](std::span<const ml::array> given) -> ml::array {
                return ml::rms_norm{.weight = given[1], .epsilon = 0.01}(given[0]);
            },
        });

        EXPECT_EQ(ml::group_norm::make(4, 2).epsilon, 1e-5);
        EXPECT_EQ(ml::layer_norm::make(4).epsilon, 1e-5);
        EXPECT_EQ(ml::rms_norm::make(4).epsilon, 1e-5);
        const auto value = stored(ml::dtype::float32, "layer_norm.value") * 0.01;
        EXPECT_EQ(read<double>(ml::normalize(value, {-1})), read<double>(ml::normalize(value, {-1}, 1e-5)));
    }

    TEST_F(ml_layers, running_statistics_equal_pytorch_and_serve_inference) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        for (auto index = 0uz; index < batches.size(); index++) {
            const auto name = std::format("batch_norm.{}", index);
            const auto momentum = batches[index].momentum;
            SCOPED_TRACE(name);
            const auto begun = [&](ml::dtype dtype, ml::dtype stored_in) -> ml::batch_norm {
                return {
                    .weight = ml::convert(stored(stored_in, name + ".used.weight"), dtype),
                    .bias = ml::convert(stored(stored_in, name + ".used.bias"), dtype),
                    .statistics =
                        {
                            .mean = ml::convert(stored(stored_in, name + ".mean"), dtype),
                            .variance = ml::convert(stored(stored_in, name + ".variance"), dtype),
                        },
                    .options = batches[index],
                };
            };
            const auto statistics_of = [&](const ml::batch_norm& layer) -> std::vector<std::vector<double>> {
                return read_all<double>(std::array{layer.statistics.mean, layer.statistics.variance});
            };

            for (const auto dtype : {ml::dtype::float32, ml::dtype::float64}) {
                SCOPED_TRACE(ml::to_string(dtype));
                auto layer = begun(dtype, dtype);
                const auto value = stored(dtype, name + ".trained.value");
                const auto before = statistics_of(layer);
                const auto once =
                    std::array{numbers_of(name + ".new_mean"), numbers_of(name + ".new_variance")};

                static_cast<void>(layer.train(value));
                const auto after_one = layer;
                const auto served = layer(value);
                static_cast<void>(layer.train((value * 2) + 3));

                const auto error = error_in(dtype, std::array{layer.statistics.variance}, 0x1p-20);
                const auto twice = statistics_of(layer);
                const auto found = statistics_of(after_one);
                for (const auto& [place, factor, moved] :
                     {std::tuple{0uz, 2.0, 3.0}, std::tuple{1uz, 4.0, 0.0}}) {
                    expect_near(dtype, found[place], once[place], error);

                    const auto expected =
                        std::views::zip(before[place], once[place]) |
                        std::views::transform([&](const auto& pair) -> double {
                            const auto [start, next] = pair;
                            const auto of_batch = (next - ((1 - momentum) * start)) / momentum;
                            return ((1 - momentum) * next) + (momentum * ((factor * of_batch) + moved));
                        }) |
                        std::ranges::to<std::vector>();
                    expect_near(dtype, twice[place], expected, error);
                }

                auto known = begun(dtype, dtype);
                known.statistics = {
                    .mean = stored(dtype, name + ".new_mean"),
                    .variance = stored(dtype, name + ".new_variance"),
                };
                expect_near(dtype, read<double>(served), read<double>(known(value)), error);
            }

            for (const auto dtype : {ml::dtype::float16, ml::dtype::bfloat16}) {
                SCOPED_TRACE(ml::to_string(dtype));
                const auto value = stored(dtype, name + ".trained.value");
                const auto computed = [&](const ml::array& batch,
                                          const ml::batch_norm& layer) -> std::vector<std::vector<double>> {
                    const auto& [result, moved] = ml::normalize_batch(batch, layer.statistics, layer.options);
                    EXPECT_EQ(result.dtype(), batch.dtype());
                    EXPECT_EQ(moved.mean.dtype(), layer.statistics.mean.dtype());
                    EXPECT_EQ(moved.variance.dtype(), layer.statistics.variance.dtype());
                    return read_all<double>(std::array{result, moved.mean, moved.variance});
                };

                const auto in_float32 = begun(ml::dtype::float32, dtype);
                const auto found = computed(value, begun(dtype, dtype));
                const auto exact = computed(ml::convert(value, ml::dtype::float32), in_float32);
                const auto kept_in_float32 = computed(value, in_float32);
                EXPECT_EQ(kept_in_float32[0], found[0]);
                EXPECT_EQ(kept_in_float32[1], exact[1]);
                EXPECT_EQ(kept_in_float32[2], exact[2]);
                for (auto place = 0uz; place < found.size(); place++) {
                    EXPECT_EQ(found[place], rounded<double>(dtype, exact[place]));
                }
            }
        }
    }

    TEST_F(ml_layers, activations_and_losses_equal_pytorch) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        expect_reference({
            .name = "gelu",
            .inputs = {"value"},
            .factor = 3,
            .layer = [](std::span<const ml::array> given) -> ml::array { return ml::gelu_tanh(given[0]); },
        });
        expect_reference({
            .name = "softmax",
            .inputs = {"value"},
            .factor = 3,
            .layer = [](std::span<const ml::array> given) -> ml::array { return ml::softmax(given[0], 1); },
        });
        expect_reference({
            .name = "log_softmax",
            .inputs = {"value"},
            .factor = 3,
            .layer = [](std::span<const ml::array> given) -> ml::array {
                return ml::log_softmax(given[0], 1);
            },
        });
        expect_reference({
            .name = "binary_cross_entropy",
            .inputs = {"scores"},
            .constants = {"binary_cross_entropy.targets"},
            .layer = [](std::span<const ml::array> given) -> ml::array {
                return ml::binary_cross_entropy(given[0], given[1]);
            },
        });

        const auto classes = ml::array{ml::tensor{reference().find("cross_entropy.targets")->get()}};
        const auto computed = ml::convert(ml::convert(classes, ml::dtype::float32), ml::dtype::uint32);
        for (const auto& targets : {classes, computed}) {
            SCOPED_TRACE(ml::to_string(targets.dtype()));
            expect_reference({
                .name = "cross_entropy",
                .inputs = {"scores"},
                .layer = [=](std::span<const ml::array> given) -> ml::array {
                    return ml::cross_entropy(given[0], targets);
                },
            });
        }

        const auto scores = numbers<double>(ml::dtype::float32, {3, 2}, {0, 0, 5, 7, 5, 7});
        const auto outside =
            ml::convert(numbers<double>(ml::dtype::float32, {3}, {1, 2, -1}), ml::dtype::int32);
        const auto loss = ml::cross_entropy(scores, outside);
        const auto slope = ml::gradients(loss, {scores}).front();
        expect_near(ml::dtype::float32, read<double>(loss), {std::numbers::ln2 / 3}, 0x1p-20);
        expect_near(ml::dtype::float32, read<double>(slope), {1.0 / 6, -1.0 / 6, 0, 0, 0, 0}, 0x1p-20);
    }

    TEST_F(ml_layers, gelu_is_the_exact_form_in_every_dtype) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        const auto values = std::vector{-13.0, -5.0, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0, 13.0};
        const auto expected = std::vector{
            -7.952313719414898e-38,
            -1.4332578593959727e-6,
            -0.004049694094890287,
            -0.15865525393145707,
            -0.15426876936299347,
            0.0,
            0.34573123063700656,
            0.8413447460685429,
            2.99595030590511,
            4.99999856674214,
            13.0,
        };
        const auto slopes = std::vector{
            -1.0337304440113359e-36,
            -7.146946001792295e-6,
            -0.011945647204183927,
            -0.08331547058768629,
            0.13250487534383718,
            0.5,
            0.8674951246561629,
            1.0833154705876864,
            1.011945647204184,
            1.0000071469460017,
            1.0,
        };
        for (const auto dtype : ml::detail::floating_dtypes) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto given = numbers<double>(dtype, {values.size()}, values);
            const auto result = ml::gelu(given);
            const auto arrays = std::array{result, ml::gradients(ml::sum(result), {given}).front()};
            const auto error = error_in(dtype, arrays, 0x1p-20);
            const auto found = read_all<double>(arrays);
            expect_near(dtype, found[0], expected, error);
            expect_near(dtype, found[1], slopes, error);
        }

        const auto largest = numbers<double>(ml::dtype::float32, {2}, {0x1.fffffep127, -0x1.fffffep127});
        EXPECT_EQ(read<double>(ml::gelu(largest)), (std::vector{0x1.fffffep127, 0.0}));
    }

    TEST_F(ml_layers, a_label_to_leave_out_counts_for_nothing) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto scores = numbers<double>(ml::dtype::float32, {4, 2}, {0, 0, 5, 7, 3, 1, 0, 0});
        const auto expected = (std::numbers::ln2 + std::log1p(std::exp(2.0))) / 2;
        const auto share = 1 / (1 + std::exp(-2.0));
        for (const auto& [left_out, labels] : {
                 std::pair{-100, std::vector{1, -100, 1, -100}},
                 std::pair{0, std::vector{1, 0, 1, 0}},
             }) {
            SCOPED_TRACE(left_out);
            const auto targets = ml::array::make({4}, labels);
            const auto computed = ml::convert(ml::convert(targets, ml::dtype::float32), ml::dtype::int32);
            for (const auto& given : {targets, computed}) {
                const auto loss = ml::cross_entropy(scores, given, left_out);
                const auto slope = ml::gradients(loss, {scores}).front();
                EXPECT_EQ(loss.shape(), ml::shape{});
                EXPECT_EQ(ml::cross_entropy(scores, given).shape(), ml::shape{});
                expect_near(ml::dtype::float32, read<double>(loss), {expected}, 0x1p-20);
                expect_near(ml::dtype::float32, read<double>(slope),
                            {0.25, -0.25, 0, 0, share / 2, -share / 2, 0, 0}, 0x1p-20);
            }
        }

        const auto none = ml::cross_entropy(scores, ml::full({4}, -1, ml::dtype::int32), -1);
        const auto no_slope = ml::gradients(none, {scores}).front();
        EXPECT_EQ(read<double>(none), std::vector{0.0});
        EXPECT_EQ(read<double>(no_slope), std::vector<double>(8));

        const auto wrong = ml::array::make({4}, {1, 2, -100, 0}, ml::dtype::int32);
        const auto refused = ml::cross_entropy(scores, wrong, -100);
        ASSERT_TRUE(refused.error());
        EXPECT_TRUE(refused.error()->detail().contains("the target 2 is outside the 2 classes"));
        const auto unsigned_labels = ml::full({4}, 1, ml::dtype::uint32);
        EXPECT_TRUE(ml::cross_entropy(scores, unsigned_labels, -100).error());
    }

    TEST_F(ml_layers, large_scores_stay_finite_in_every_dtype) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        for (const auto dtype : ml::detail::floating_dtypes) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto expect = [&](const ml::array& result, const ml::array& value,
                                    const std::vector<double>& expected,
                                    const std::vector<double>& slopes) -> void {
                EXPECT_EQ(result.dtype(), dtype);
                const auto found =
                    read_all<double>(std::array{result, ml::gradients(ml::sum(result), {value}).front()});
                expect_near(dtype, found[0], expected, 0x1p-20);
                expect_near(dtype, found[1], slopes, 0x1p-20);
            };

            const auto size = dtype == ml::dtype::float16 ? 0x1.8p14 : 0x1p126;
            const auto scores = numbers<double>(dtype, {1, 3}, {size, -size, 0});
            const auto second = ml::array::make({1}, {1}, ml::dtype::int32);
            expect(ml::softmax(scores, 1), scores, {1, 0, 0}, {0, 0, 0});
            expect(ml::log_softmax(scores, 1), scores, {0, -2 * size, -size}, {-2, 1, 1});
            expect(ml::cross_entropy(scores, second), scores, {2 * size}, {1, -1, 0});

            const auto chances = numbers<double>(dtype, {4}, {1, 0, 0, 1});
            const auto signs = numbers<double>(dtype, {4}, {size, -size, size, -size});
            expect(ml::binary_cross_entropy(signs, chances), signs, {size / 2}, {0, 0, 0.25, -0.25});

            const auto far = numbers<double>(dtype, {2}, {256, 0});
            expect(ml::mean_squared_error(far, ml::full({2}, 0, dtype)), far, {32768}, {256, 0});

            const auto values = numbers<double>(dtype, {4}, {0xEp12, -0xEp12, 256, -256});
            expect(ml::gelu(values), values, {0xEp12, 0, 256, 0}, {1, 0, 1, 0});
            expect(ml::gelu_tanh(values), values, {0xEp12, 0, 256, 0}, {1, 0, 1, 0});

            const auto pair = ml::slice(values, 0, {.begin = 0, .end = 2});
            for (const auto& unit : {
                     ml::normalize(pair, {0}),
                     ml::rms_norm{.weight = ml::full({2}, 1, dtype)}(pair),
                 }) {
                EXPECT_EQ(unit.dtype(), dtype);
                expect_near(dtype, read<double>(unit), {1, -1}, 0x1p-20);
            }
            EXPECT_EQ(read<double>(ml::average_pool(ml::full({1, 1, 2, 2}, 0xEp12, dtype))),
                      std::vector{0xEp12});
        }
    }

    TEST_F(ml_layers, padding_and_pixel_shuffle_put_every_element_in_its_place) {
        make_narrowing_engine();
        if (!ready()) {
            return;
        }

        for (const auto dtype : {
                 ml::dtype::boolean,
                 ml::dtype::int8,
                 ml::dtype::uint8,
                 ml::dtype::int16,
                 ml::dtype::uint16,
                 ml::dtype::int32,
                 ml::dtype::uint32,
                 ml::dtype::int64,
                 ml::dtype::uint64,
                 ml::dtype::float16,
                 ml::dtype::bfloat16,
                 ml::dtype::float32,
                 ml::dtype::float64,
             }) {
            SCOPED_TRACE(ml::to_string(dtype));
            const auto shape = ml::shape{2, 8, 2, 3};
            const auto width = ml::bits(dtype) / 8;
            auto tensor = *ml::tensor::make(dtype, shape);
            for (auto i = 0uz; i < tensor.bytes().size(); i++) {
                tensor.bytes()[i] =
                    static_cast<std::byte>(dtype == ml::dtype::boolean ? i % 3 % 2 : i / width);
            }
            const auto value = ml::array{tensor};
            const auto bytes_of = [&](const ml::array& array) -> std::vector<std::byte> {
                const auto read = engine().read(array);
                EXPECT_TRUE(read) << read.error();
                return read ? std::ranges::to<std::vector>(read->bytes()) : std::vector<std::byte>{};
            };
            const auto one = bytes_of(ml::full({}, 1, dtype));

            auto expected = std::vector<std::byte>{};
            const auto append = [&](std::initializer_list<std::uint64_t> index) -> void {
                const auto begin = *shape.offset(index) * width;
                expected.append_range(std::span{tensor.bytes()}.subspan(begin, width));
            };
            for (auto i = 0U; i < 2 * 8 * 5 * 3; i++) {
                const auto row = i / 3 % 5;
                if (row < 1 || row > 2) {
                    expected.append_range(one);
                } else {
                    append({i / 120, i / 15 % 8, row - 1, i % 3});
                }
            }
            for (const auto& given : {value, turned(value)}) {
                EXPECT_EQ(bytes_of(ml::pad(given, -2, {.before = 1, .after = 2}, 1)), expected);
            }

            expected.clear();
            for (auto i = 0U; i < 2 * 2 * 4 * 6; i++) {
                const auto row = i / 6 % 4;
                const auto column = i % 6;
                append({i / 48, (i / 24 % 2 * 4) + (row % 2 * 2) + (column % 2), row / 2, column / 2});
            }
            for (const auto& given : {value, turned(value)}) {
                EXPECT_EQ(bytes_of(ml::pixel_shuffle(given, 2)), expected);
            }
        }

        const auto counted = [](const ml::shape& shape) -> ml::array {
            const auto values = std::views::iota(std::uint64_t{0}, *shape.elements()) |
                                std::views::transform([](auto index) -> double { return index; }) |
                                std::ranges::to<std::vector>();
            return numbers<double>(ml::dtype::float32, shape, values);
        };
        const auto picture = counted({1, 4, 2, 3});
        const auto shuffled = ml::pixel_shuffle(picture, 2);
        const auto padded = ml::pad(picture, 1, {.before = 2, .after = 1}, 9);
        const auto weights = counted(padded.shape());
        EXPECT_EQ(read<double>(ml::gradients(ml::sum(shuffled * ml::detach(shuffled)), {picture}).front()),
                  read<double>(picture));
        EXPECT_EQ(read<double>(ml::gradients(ml::sum(padded * weights), {picture}).front()),
                  read<double>(ml::slice(weights, 1, {.begin = 2, .end = 6})));
    }

    TEST_F(ml_layers, layers_refuse_what_does_not_fit_by_name) {
        using enum ml::error_code;

        const auto expect = [](std::string_view name, const ml::array& refused, ml::error_code code) -> void {
            ASSERT_TRUE(refused.error()) << name;
            EXPECT_EQ(refused.error()->code(), code) << *refused.error();
            EXPECT_TRUE(refused.error()->detail().starts_with(std::format("{} of ", name)))
                << refused.error()->detail();
            EXPECT_STREQ(refused.error()->location().file_name(),
                         std::source_location::current().file_name());
        };

        const auto picture = ml::full({2, 6, 5, 4}, 1);
        const auto rows = ml::full({2, 6}, 1);
        const auto whole = ml::full({2, 6}, 1, ml::dtype::int32);
        const auto exact = ml::full({2, 6}, 1, ml::dtype::float64);

        expect("gelu", ml::gelu(whole), no_kernel);
        expect("gelu_tanh", ml::gelu_tanh(whole), no_kernel);
        expect("softmax", ml::softmax(whole, 1), no_kernel);
        expect("softmax", ml::softmax(rows, 2), invalid_argument);
        expect("log_softmax", ml::log_softmax(whole, 1), no_kernel);
        expect("log_softmax", ml::log_softmax(rows, -3), invalid_argument);
        expect("pad", ml::pad(rows, 2, {.before = 1}), invalid_argument);
        const auto half = ml::pad(whole, 0, {.after = 1}, 0.5);
        expect("pad", half, invalid_argument);
        EXPECT_TRUE(half.error()->detail().contains("0.5: int32 does not hold the number"));
        for (const auto dtype : {ml::dtype::float8_e4m3, ml::dtype::complex64}) {
            const auto small = ml::array{*ml::tensor::make(dtype, {2, 6})};
            const auto unwritten = ml::pad(small, 0, {.before = 1});
            expect("pad", unwritten, invalid_argument);
            EXPECT_TRUE(unwritten.error()->detail().contains("no number can be written in"));
            EXPECT_FALSE(ml::pad(small, 0, {}).error());
        }
        expect("pixel_shuffle", ml::pixel_shuffle(rows, 2), shape_mismatch);
        for (const auto factor : {std::uint64_t{0}, std::uint64_t{2}, std::uint64_t{1} << 32U}) {
            expect("pixel_shuffle", ml::pixel_shuffle(picture, factor), shape_mismatch);
        }

        expect("max_pool", ml::max_pool(ml::convert(picture, ml::dtype::int32)), no_kernel);
        expect("average_pool", ml::average_pool(ml::convert(picture, ml::dtype::int8)), no_kernel);
        expect("max_pool", ml::max_pool(rows), shape_mismatch);
        expect("max_pool", ml::max_pool(picture, {.window = {2, 0}}), invalid_argument);
        expect("max_pool", ml::max_pool(picture, {.stride = std::array{0U, 1U}}), invalid_argument);
        expect("average_pool", ml::average_pool(picture, {.window = {5, 5}}), shape_mismatch);
        expect("average_pool", ml::average_pool(picture, {.window = {3, 3}, .padding = {0, 2}}),
               shape_mismatch);

        expect("normalize", ml::normalize(whole, {1}), no_kernel);
        expect("normalize", ml::normalize(rows, {1, -1}), invalid_argument);
        expect("group_norm", ml::group_norm::make(6, 4)(picture), shape_mismatch);
        expect("group_norm", ml::group_norm::make(6, 0)(picture), shape_mismatch);
        expect("group_norm", ml::group_norm::make(4, 2)(picture), shape_mismatch);
        expect("layer_norm", ml::layer_norm::make(6)(picture), shape_mismatch);
        expect("layer_norm", ml::layer_norm::make(6)(exact), shape_mismatch);
        expect("layer_norm", ml::layer_norm::make(1)(ml::full({}, 1)), shape_mismatch);
        expect("rms_norm", ml::rms_norm::make(5)(rows), shape_mismatch);

        const auto kept = ml::batch_norm::make(6);
        const auto serial_of = [](const ml::batch_norm& layer) -> std::array<std::uint64_t, 2> {
            return {operation::id_of(layer.statistics.mean), operation::id_of(layer.statistics.variance)};
        };
        const auto expect_kept = [&](std::string_view name, ml::batch_norm layer, const ml::array& value,
                                     ml::error_code code) -> void {
            const auto before = serial_of(layer);
            expect(name, layer.train(value), code);
            EXPECT_EQ(serial_of(layer), before);
        };
        expect_kept("batch_norm", kept, whole, no_kernel);
        expect_kept("batch_norm", kept, exact, shape_mismatch);
        expect_kept("batch_norm", kept, ml::full({6}, 1), shape_mismatch);
        expect_kept("batch_norm", kept, ml::full({2, 5}, 1), shape_mismatch);
        expect_kept("normalize_batch", kept, ml::full({1, 6}, 1), invalid_argument);
        const auto mean = kept.statistics.mean;
        const auto variance = kept.statistics.variance;
        for (const auto& statistics : {
                 ml::batch_statistics{.mean = ml::full({}, 0), .variance = variance},
                 ml::batch_statistics{.mean = mean, .variance = ml::full({1}, 1)},
                 ml::batch_statistics{.mean = ml::convert(mean, ml::dtype::float64), .variance = variance},
                 ml::batch_statistics{.mean = mean, .variance = ml::convert(variance, ml::dtype::float64)},
             }) {
            auto wrong = kept;
            wrong.statistics = statistics;
            expect_kept("normalize_batch", wrong, rows, shape_mismatch);
            expect("batch_norm", wrong(rows), shape_mismatch);
        }

        const auto classes = ml::array::make({2}, {5, 6}, ml::dtype::int32);
        expect("cross_entropy", ml::cross_entropy(whole, classes), no_kernel);
        expect("cross_entropy", ml::cross_entropy(rows, rows), no_kernel);
        expect("cross_entropy", ml::cross_entropy(rows, whole), shape_mismatch);
        expect("cross_entropy", ml::cross_entropy(ml::full({}, 1), classes), shape_mismatch);
        const auto outside = ml::cross_entropy(rows, classes);
        expect("cross_entropy", outside, invalid_argument);
        EXPECT_TRUE(outside.error()->detail().contains("the target 6 is outside the 6 classes"));
        const auto unsigned_classes = ml::array::make({2}, {5, 6}, ml::dtype::uint32);
        expect("cross_entropy", ml::cross_entropy(rows, unsigned_classes), invalid_argument);
        expect("binary_cross_entropy", ml::binary_cross_entropy(rows, exact), shape_mismatch);
        expect("binary_cross_entropy", ml::binary_cross_entropy(rows, ml::full({6}, 1)), shape_mismatch);
        expect("binary_cross_entropy", ml::binary_cross_entropy(whole, whole), no_kernel);
        expect("mean_squared_error", ml::mean_squared_error(rows, ml::full({6}, 1)), shape_mismatch);

        const auto failed = ml::gelu(whole);
        for (const auto& result : {
                 ml::softmax(failed, 1),
                 ml::pad(failed, 0, {.before = 1}),
                 ml::pixel_shuffle(failed, 2),
                 ml::max_pool(failed),
                 ml::average_pool(failed),
                 ml::normalize(failed, {1}),
                 kept(failed),
                 ml::cross_entropy(rows, failed),
                 ml::binary_cross_entropy(rows, failed),
             }) {
            expect("gelu", result, no_kernel);
        }
    }

    TEST_F(ml_layers, sgd_equals_pytorch_over_five_steps) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto dtype : {ml::dtype::float32, ml::dtype::float64}) {
            if (dtype == ml::dtype::float64 && !computes(ml::dtype::float64)) {
                continue;
            }

            SCOPED_TRACE(ml::to_string(dtype));
            auto weights = std::array{stored(dtype, "sgd.0.start"), stored(dtype, "sgd.1.start")};
            const auto parameters = ml::parameters{{"first", weights[0]}, {"second", weights[1]}};
            auto state = ml::sgd_state::make(parameters);

            for (auto step = 0; step < 5; step++) {
                SCOPED_TRACE(step);
                const auto slopes = std::array{
                    stored(dtype, std::format("sgd.0.slope.{}", step)),
                    stored(dtype, std::format("sgd.1.slope.{}", step)),
                };
                const auto wanted =
                    ml::sgd(parameters, slopes, state,
                            {.rate = 1e-2 / (step + 1), .momentum = 0.8, .weight_decay = 0.1});
                const auto done = engine().evaluate(wanted);
                ASSERT_TRUE(done) << done.error();
                EXPECT_EQ(wanted | std::views::transform(operation::id_of) | std::ranges::to<std::vector>(),
                          (std::vector{
                              operation::id_of(state.velocities),
                              operation::id_of(weights[0]),
                              operation::id_of(weights[1]),
                          }));

                for (auto place = 0uz; place < weights.size(); place++) {
                    EXPECT_TRUE(weights[place].evaluated());
                    expect_near(dtype, read<double>(weights[place]),
                                numbers_of(std::format("sgd.{}.result.{}", place, step)),
                                dtype == ml::dtype::float64 ? 0x1p-49 : 0x1p-20);
                }
            }

            const auto before = operation::id_of(state.velocities);
            const auto refused = ml::sgd(parameters, std::array{weights[0]}, state);
            ASSERT_EQ(refused.size(), 1U);
            EXPECT_TRUE(refused.front().error());
            EXPECT_EQ(operation::id_of(state.velocities), before);
        }
    }
} // namespace
