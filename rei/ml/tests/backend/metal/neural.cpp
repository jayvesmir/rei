#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/neural/unit.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/cpu.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/linear.hpp"
#include "rei/ml/metal.hpp"
#include "rei/ml/norm.hpp"
#include "rei/ml/pool.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    namespace neural = ml::backend::neural;
    using arrays = std::vector<ml::array>;

    auto drawn(std::mt19937& random, const ml::shape& shape, double bound = 1, double middle = 0)
        -> ml::tensor {
        auto wide = *ml::tensor::make(ml::dtype::float32, shape);
        std::ranges::generate(*wide.values<float>(), [&] -> float {
            return static_cast<float>(middle + (bound * ((static_cast<double>(random()) / 0x1p31) - 1)));
        });

        return *ml::convert(wide.view(), ml::dtype::float16);
    }

    auto arrays_of(std::span<const ml::tensor> tensors) -> arrays {
        return tensors | std::views::transform([](const ml::tensor& tensor) -> ml::array {
                   return ml::array{tensor};
               }) |
               std::ranges::to<std::vector>();
    }

    struct network {
        using step = std::function<auto(const arrays& before, const arrays& given)->ml::array>;

        std::vector<ml::tensor> given{};
        std::vector<network::step> steps{};
        std::string text{};

        [[nodiscard]] auto operator()(const arrays& inputs) const -> ml::array {
            auto values = std::vector{inputs.front()};
            for (const auto& each : steps) {
                values.push_back(each(values, inputs));
            }

            return values.back();
        }
    };

    class drawer {
      protected:
        std::mt19937& m_random;
        network m_made{};
        std::vector<ml::shape> m_shapes{};

        explicit drawer(std::mt19937& random) : m_random(random) {}

        [[nodiscard]] auto _from(std::uint64_t least, std::uint64_t most) -> std::uint64_t {
            return least + (m_random() % (most - least + 1));
        }
        [[nodiscard]] auto _one_in(std::uint64_t count) -> bool { return m_random() % count == 0; }

        auto _keep(const ml::shape& shape, double bound, double middle = 0) -> std::size_t {
            m_made.given.push_back(drawn(m_random, shape, bound, middle));
            return m_made.given.size() - 1;
        }

        auto _begin(const ml::shape& shape) -> void {
            _keep(shape, 1);
            m_shapes.push_back(shape);
            m_made.text = std::format("{}", shape);
        }

        auto _add(network::step step, const ml::shape& shape, std::string_view text) -> void {
            m_made.steps.push_back(std::move(step));
            m_shapes.push_back(shape);
            m_made.text += std::format(" | {}", text);
        }

        [[nodiscard]] auto _pick() -> std::size_t {
            return _one_in(4) ? m_random() % m_shapes.size() : m_shapes.size() - 1;
        }

        [[nodiscard]] auto _keep_a_constant(const ml::shape& like, double middle) -> std::size_t {
            auto extents = std::ranges::to<std::vector>(like.extents());
            std::ranges::for_each(extents,
                                  [&](std::uint64_t& extent) -> void { extent = _one_in(2) ? extent : 1; });

            return _keep(ml::shape{std::move(extents)}, _one_in(3) ? 0 : 0.5, middle);
        }

        auto _add_a_small_step(std::size_t from) -> void {
            const auto shape = m_shapes[from];
            const auto alike =
                std::views::iota(0uz, m_shapes.size()) |
                std::views::filter([&](std::size_t each) -> bool { return m_shapes[each] == shape; }) |
                std::ranges::to<std::vector>();
            switch (_from(0, 6)) {
            case 0: {
                const auto factor = _keep_a_constant(shape, 1);
                _add([=](const arrays& before,
                         const arrays& given) -> ml::array { return before[from] * given[factor]; },
                     shape, std::format("{} * c", from));
                break;
            }
            case 1: {
                const auto offset = _keep_a_constant(shape, 0.25);
                _add([=](const arrays& before,
                         const arrays& given) -> ml::array { return given[offset] - (before[from] * 0.5); },
                     shape, std::format("c - {} * 0.5", from));
                break;
            }
            case 2:
                _add([=](const arrays& before,
                         const arrays&) -> ml::array { return (before[from] * 0.75) + 0.25; },
                     shape, std::format("{} * 0.75 + 0.25", from));
                break;
            case 3:
                _add([=](const arrays& before, const arrays&) -> ml::array { return ml::relu(before[from]); },
                     shape, std::format("relu {}", from));
                break;
            case 4:
                _add([=](const arrays& before,
                         const arrays&) -> ml::array { return ml::leaky_relu(before[from], 0.2); },
                     shape, std::format("leaky {}", from));
                break;
            default: {
                const auto other = alike[m_random() % alike.size()];
                _add([=](const arrays& before,
                         const arrays&) -> ml::array { return before[from] + before[other]; },
                     shape, std::format("{} + {}", from, other));
                break;
            }
            }
        }
    };

    class network_of_convolutions : public drawer {
      private:
        static constexpr auto largest_turned = std::uint64_t{80 * 80};

        [[nodiscard]] auto _stride_of(std::uint64_t side) -> std::uint32_t {
            if (side > 64 && _one_in(8)) {
                return 3;
            }

            return side > 64 && _one_in(3) ? 2 : 1;
        }

        auto _add_one_layer(std::size_t from, std::uint64_t outputs, std::uint64_t size, bool is_turned,
                            const ml::convolution_options& options, bool has_computed_weights)
            -> std::size_t {
            const auto inputs = m_shapes[from].extents()[1];
            const auto weight =
                _keep(is_turned ? ml::shape{inputs, outputs / options.groups, size, size}
                                : ml::shape{outputs, inputs / options.groups, size, size},
                      std::sqrt(3.0 / static_cast<double>(inputs / options.groups * size * size)));
            const auto bias = _one_in(2) ? std::optional{_keep({outputs}, 0.3)} : std::nullopt;
            const auto computed = [=](const ml::array& value, const arrays& given) -> ml::array {
                const auto weights = has_computed_weights ? given[weight] * 0.75 : given[weight];
                const auto offset =
                    bias.transform([&](std::size_t place) -> ml::array { return given[place]; });

                return is_turned ? ml::convolve_transposed(value, weights, offset, options)
                                 : ml::convolve(value, weights, offset, options);
            };

            const auto shape =
                computed(ml::full(m_shapes[from], 0, ml::dtype::float16), arrays_of(m_made.given)).shape();
            _add([=](const arrays& before,
                     const arrays& given) -> ml::array { return computed(before[from], given); },
                 shape,
                 std::format("{} {} by {} stride {} dilation {} groups {}{}{}", is_turned ? "turned" : "conv",
                             from, m_made.given[weight].shape(), options.stride[0], options.dilation[0],
                             options.groups, bias ? " bias" : "", has_computed_weights ? " computed" : ""));

            return m_shapes.size() - 1;
        }

        auto _add_a_layer(std::size_t from) -> void {
            const auto extents = m_shapes[from].extents();
            const auto is_turned = extents[2] * extents[3] <= largest_turned && _one_in(3);
            const auto outputs = 16 * _from(4, 8);
            const auto size = is_turned ? _from(2, 5) : _from(1, 5);
            const auto stride = is_turned ? 2U : _stride_of(std::min(extents[2], extents[3]));
            const auto options = ml::convolution_options{
                .stride = {stride, stride},
                .padding = {static_cast<std::uint32_t>(size / 2), size > 1 && _one_in(2) ? 1U : 0U},
                .dilation = {!is_turned && _one_in(5) ? 2U : 1U, 1},
                .groups = _one_in(4) ? 4U : 1U,
            };

            const auto first = _add_one_layer(from, outputs, size, is_turned, options, _one_in(6));
            if (_one_in(3)) {
                const auto second = _add_one_layer(from, outputs, size, is_turned, options, _one_in(2));
                _add([=](const arrays& before,
                         const arrays&) -> ml::array { return before[first] + before[second]; },
                     m_shapes[first], std::format("{} + {}", first, second));
            }
        }

        auto _add_a_norm(std::size_t from) -> void {
            const auto channels = m_shapes[from].extents()[1];
            const auto weight = _keep({channels}, 0.5, 1);
            const auto bias = _keep({channels}, 0.3);
            const auto mean = _keep({channels}, 0.3);
            const auto variance = _keep({channels}, 0.5, 1);
            _add(
                [=](const arrays& before, const arrays& given) -> ml::array {
                    return ml::batch_norm{
                        .weight = given[weight],
                        .bias = given[bias],
                        .statistics = {.mean = given[mean], .variance = given[variance]},
                    }(before[from]);
                },
                m_shapes[from], std::format("norm {}", from));
        }

        auto _add_a_pool(std::size_t from) -> void {
            const auto extents = m_shapes[from].extents();
            _add(
                [=](const arrays& before, const arrays&) -> ml::array {
                    return ml::max_pool(before[from],
                                        {.window = {3, 3}, .stride = std::array{2U, 2U}, .padding = {1, 1}});
                },
                {extents[0], extents[1], (extents[2] + 1) / 2, (extents[3] + 1) / 2},
                std::format("pool {}", from));
        }

      public:
        explicit network_of_convolutions(std::mt19937& random) : drawer(random) {}

        [[nodiscard]] auto made() -> network {
            _begin({_from(1, 2), 16 * _from(4, 8), 16 * _from(5, 8), 16 * _from(5, 8)});
            _add_one_layer(0, 16 * _from(4, 8), 3, false, {.padding = {1, 1}}, false);
            auto layers = 1;
            for (auto left = _from(3, 12); left > 0; left--) {
                const auto from = _pick();
                const auto extents = m_shapes[from].extents();
                const auto kind = _from(0, 9);
                if (kind < 4 && layers < 6) {
                    _add_a_layer(from);
                    layers++;
                } else if (kind == 4) {
                    _add_a_norm(from);
                } else if (kind == 5 && extents[2] > 32) {
                    _add_a_pool(from);
                } else {
                    _add_a_small_step(from);
                }
            }

            return std::move(m_made);
        }
    };

    class stack_of_products : public drawer {
      private:
        auto _add_a_layer(std::size_t from) -> void {
            const auto extents = m_shapes[from].extents();
            const auto inner = extents.back();
            const auto width = 32 * _from(8, 24);
            const auto is_turned = _one_in(2);
            auto sides = is_turned ? std::vector{width, inner} : std::vector{inner, width};
            auto result = std::ranges::to<std::vector>(extents);
            result.back() = width;
            auto order = ml::axes{1, 0};
            if (extents.size() == 3) {
                sides.insert(sides.begin(), extents.front());
                order = {0, 2, 1};
            }

            const auto weight =
                _keep(ml::shape{std::move(sides)}, std::sqrt(3.0 / static_cast<double>(inner)));
            _add(
                [=](const arrays& before, const arrays& given) -> ml::array {
                    return ml::matmul(before[from],
                                      is_turned ? ml::transpose(given[weight], order) : given[weight]);
                },
                ml::shape{std::move(result)},
                std::format("{} by {}{}", from, width, is_turned ? " turned" : ""));
        }

      public:
        explicit stack_of_products(std::mt19937& random) : drawer(random) {}

        [[nodiscard]] auto made() -> network {
            const auto rows = 32 * _from(16, 32);
            const auto width = 32 * _from(8, 24);
            _begin(_one_in(3) ? ml::shape{2, rows, width} : ml::shape{rows, width});
            _add_a_layer(0);
            auto layers = 1;
            for (auto left = _from(2, 9); left > 0; left--) {
                const auto from = _pick();
                if (layers < 5 && _one_in(3)) {
                    _add_a_layer(from);
                    layers++;
                } else {
                    _add_a_small_step(from);
                }
            }

            return std::move(m_made);
        }
    };

    class ml_neural : public ml::tests::engines {
      private:
        std::optional<ml::metal::engine> m_neural{};

      protected:
        static inline const auto picture_of_a_layer = ml::shape{1, 64, 128, 128};
        static inline const auto weights_of_a_layer = ml::shape{64, 64, 3, 3};

        auto TearDown() -> void override {
            m_neural.reset();
            engines::TearDown();
        }

        auto make_engines(ml::metal::engine_options options = {}) -> void {
            m_neural.reset();
            open_metal({});
            if (!ready()) {
                return;
            }

            options.neural_engine = true;
            auto made = ml::metal::engine::make(device(), options);
            if (!made && std::getenv("REI_ML_REQUIRE_NEURAL_ENGINE") == nullptr) {
                GTEST_SKIP() << made.error();
            }
            ASSERT_TRUE(made) << made.error();
            m_neural = std::move(*made);
        }

        static auto layer_of(const ml::array& picture, const ml::array& weight) -> ml::array {
            return ml::relu(ml::convolve(picture, weight, std::nullopt, {.padding = {1, 1}}) + picture);
        }

        [[nodiscard]] auto has_neural() const -> bool { return m_neural.has_value(); }
        [[nodiscard]] auto neural() const -> const ml::metal::engine& { return *m_neural; }
        [[nodiscard]] auto metal() const -> const ml::metal::engine& { return engine(); }
        auto close_neural() -> void { m_neural.reset(); }

        auto evaluate(const ml::array& result) const -> void {
            const auto done = neural().evaluate({result});
            EXPECT_TRUE(done) << done.error();
        }

        static auto steps_there(const ml::metal::engine& engine, std::span<const ml::array> results)
            -> std::ptrdiff_t {
            const auto steps = engine.explain(results);
            EXPECT_TRUE(steps) << steps.error();

            return std::ranges::count(steps.value_or(std::vector<ml::engine_step>{}), "neural_engine",
                                      &ml::engine_step::kernel);
        }

        [[nodiscard]] auto steps_there(const ml::array& result) const -> std::ptrdiff_t {
            return steps_there(neural(), {&result, 1});
        }

        static auto bytes_in(const ml::metal::engine& engine, const ml::array& result)
            -> std::vector<std::byte> {
            const auto read = engine.read(result);
            EXPECT_TRUE(read) << read.error();

            return read ? std::ranges::to<std::vector>(read->bytes()) : std::vector<std::byte>{};
        }

        static auto largest_of(const std::vector<double>& numbers) -> double {
            constexpr auto infinite = std::numeric_limits<double>::infinity();
            return std::ranges::fold_left(numbers, 0.0, [](double largest, double number) -> double {
                return std::max(largest, std::isnan(number) ? infinite : std::abs(number));
            });
        }

        static auto furthest_apart(const std::vector<double>& found, const std::vector<double>& expected)
            -> double {
            EXPECT_EQ(found.size(), expected.size());

            const auto distance = [](const auto& pair) -> double {
                const auto& [left, right] = pair;
                return left - right;
            };

            return largest_of(std::views::zip(found, expected) | std::views::transform(distance) |
                              std::ranges::to<std::vector>());
        }

        template <typename DrawerType>
        auto expect_drawn_as_on_metal(std::uint32_t count, std::uint32_t fewest_there) const -> void {
            auto random = std::mt19937{count};
            auto there = 0U;
            for (auto i = 0U; i < count; i++) {
                const auto drawn = DrawerType{random}.made();
                SCOPED_TRACE(std::format("{} of {}: {}", i, count, drawn.text));
                const auto engine =
                    ml::metal::engine::make(device(), {.overwrite_freed = true, .neural_engine = true});
                ASSERT_TRUE(engine) << engine.error();

                const auto given = arrays_of(drawn.given);
                ASSERT_TRUE(engine->evaluate({drawn(given)}));
                ASSERT_TRUE(engine->evaluate({drawn(given)}));
                const auto result = drawn(given);
                there += steps_there(*engine, {&result, 1}) > 0 ? 1 : 0;

                const auto found = read<double>(*engine, result);
                const auto expected = read<double>(metal(), drawn(arrays_of(drawn.given)));
                EXPECT_TRUE(std::isfinite(largest_of(expected)));
                EXPECT_LE(furthest_apart(found, expected), 1e-2 * largest_of(expected));
            }
            EXPECT_GE(there, fewest_there);
        }
    };

    TEST_F(ml_neural, random_networks_agree_with_metal) {
        make_engines();
        if (!has_neural()) {
            return;
        }

        expect_drawn_as_on_metal<network_of_convolutions>(100, 80);
        expect_drawn_as_on_metal<stack_of_products>(50, 40);
    }

    TEST_F(ml_neural, convolutions_and_products_keep_twice_metals_error) {
        struct single {
            std::string_view name;
            std::vector<ml::shape> shapes;
            std::function<auto(const arrays& given)->ml::array> made;
        };
        make_engines();
        if (!has_neural()) {
            return;
        }

        const auto exact = ml::cpu::engine::make();
        ASSERT_TRUE(exact) << exact.error();
        auto random = std::mt19937{7};
        for (const auto& [name, shapes, made] : std::vector<single>{
                 {
                     .name = "a convolution of 3x3",
                     .shapes = {{1, 64, 128, 128}, {64, 64, 3, 3}, {64}},
                     .made = [](const arrays& given) -> ml::array {
                         return ml::convolve(given[0], given[1], given[2], {.padding = {1, 1}});
                     },
                 },
                 {
                     .name = "a convolution of 5x5 in groups and strides",
                     .shapes = {{2, 64, 160, 160}, {128, 16, 5, 5}, {128}},
                     .made = [](const arrays& given) -> ml::array {
                         return ml::convolve(given[0], given[1], given[2],
                                             {.stride = {2, 2}, .padding = {2, 2}, .groups = 4});
                     },
                 },
                 {
                     .name = "a transposed convolution",
                     .shapes = {{1, 64, 96, 96}, {64, 32, 4, 4}, {32}},
                     .made = [](const arrays& given) -> ml::array {
                         return ml::convolve_transposed(given[0], given[1], given[2],
                                                        {.stride = {2, 2}, .padding = {1, 1}});
                     },
                 },
                 {
                     .name = "a leaky relu behind a number that was added",
                     .shapes = {{1, 64, 96, 96}, {64, 64, 3, 3}, {1, 1, 96, 96}},
                     .made = [](const arrays& given) -> ml::array {
                         const auto value =
                             ml::convolve(given[0], given[1], std::nullopt, {.padding = {1, 1}});
                         return ml::leaky_relu((value * given[2]) + 0.25, 0.2);
                     },
                 },
                 {
                     .name = "a product",
                     .shapes = {{640, 512}, {512, 768}},
                     .made = [](const arrays& given) -> ml::array { return ml::matmul(given[0], given[1]); },
                 },
                 {
                     .name = "a product with a side that is smaller than a page",
                     .shapes = {{16384, 32}, {32, 224}},
                     .made = [](const arrays& given) -> ml::array { return ml::matmul(given[0], given[1]); },
                 },
                 {
                     .name = "a stack of products with a turned side",
                     .shapes = {{3, 512, 512}, {3, 320, 512}},
                     .made = [](const arrays& given) -> ml::array {
                         return ml::matmul(given[0], ml::transpose(given[1], {0, 2, 1}));
                     },
                 },
             }) {
            SCOPED_TRACE(name);
            const auto tensors = shapes | std::views::transform([&](const ml::shape& shape) -> ml::tensor {
                                     return drawn(random, shape);
                                 }) |
                                 std::ranges::to<std::vector>();
            const auto given = arrays_of(tensors);
            ASSERT_TRUE(neural().evaluate({made(given)}));
            ASSERT_TRUE(neural().evaluate({made(given)}));
            const auto result = made(given);
            EXPECT_EQ(steps_there(result), 1);

            const auto wide = arrays_of(tensors) |
                              std::views::transform([](const ml::array& array) -> ml::array {
                                  return ml::convert(array, ml::dtype::float64);
                              }) |
                              std::ranges::to<std::vector>();
            const auto expected = exact->read(made(wide));
            ASSERT_TRUE(expected) << expected.error();
            const auto numbers = doubles_of(expected->view());
            const auto apart_on_metal =
                furthest_apart(read<double>(metal(), made(arrays_of(tensors))), numbers);
            EXPECT_LE(furthest_apart(read<double>(neural(), result), numbers), 2 * apart_on_metal);
        }
    }

    TEST_F(ml_neural, a_network_that_comes_again_is_compiled) {
        constexpr auto remembered = 8;
        make_engines();
        if (!has_neural()) {
            return;
        }

        auto random = std::mt19937{3};
        const auto numbers = drawn(random, picture_of_a_layer);
        const auto picture = ml::array{numbers};
        const auto weight = [&] -> ml::array { return ml::array{drawn(random, weights_of_a_layer, 0.1)}; };
        const auto first = weight();
        const auto second = weight();
        auto results = arrays{};
        for (const auto expected : {0, 0, 1}) {
            for (const auto& each : {first, second}) {
                results.push_back(layer_of(picture, each));
                EXPECT_EQ(steps_there(results.back()), expected);
                evaluate(results.back());
            }
        }

        const auto bytes = bytes_in(neural(), results[2]);
        EXPECT_TRUE(bytes_in(neural(), results[4]) == bytes);
        auto ahead = arrays{};
        for (auto i = 0; i < 6; i++) {
            ahead.push_back(layer_of(picture, first));
            evaluate(ahead.back());
        }
        for (const auto& result : ahead) {
            EXPECT_TRUE(bytes_in(neural(), result) == bytes);
        }

        auto stored = std::optional{picture * 2.0};
        evaluate(*stored);
        const auto over_the_stored = ml::sigmoid(layer_of(*std::exchange(stored, std::nullopt) * 0.5, first));
        EXPECT_EQ(steps_there(over_the_stored), 1);
        EXPECT_TRUE(bytes_in(neural(), over_the_stored) ==
                    bytes_in(neural(), ml::sigmoid(layer_of(picture, first))));

        for (const auto others_between : {remembered - 1, remembered}) {
            const auto returning = weight();
            evaluate(layer_of(picture, returning));
            for (auto i = 0; i < others_between; i++) {
                evaluate(layer_of(picture, first));
            }
            evaluate(layer_of(picture, returning));
            EXPECT_EQ(steps_there(layer_of(picture, returning)), others_between < remembered ? 1 : 0);
        }

        for (auto i = 0; i < 3; i++) {
            const auto trained = weight();
            const auto turned = ml::transpose(picture, {0, 1, 3, 2});
            evaluate(ml::sigmoid(layer_of(picture, trained)) + ml::sigmoid(layer_of(turned, trained)));
            EXPECT_EQ(steps_there(layer_of(picture, trained)), 0);
        }

        const auto matrix = [&](double bound) -> ml::tensor { return drawn(random, {512, 512}, bound); };
        const auto dense = ml::linear{.weight = ml::array{matrix(0.1)}, .bias = std::nullopt};
        for (const auto expected : {0, 0, 1}) {
            const auto made = dense(ml::array{matrix(1)});
            EXPECT_EQ(steps_there(made), expected);
            evaluate(made);
        }

        const auto rows = matrix(1);
        const auto untrained = std::array{matrix(0.1), matrix(0.1)};
        const auto trained_by = [&](const ml::metal::engine& engine) -> std::vector<std::byte> {
            const auto given = ml::array{rows};
            auto weights = arrays_of(untrained);
            for (auto i = 0; i < 3; i++) {
                const auto hidden = ml::relu(ml::linear{.weight = weights[0], .bias = std::nullopt}(given));
                const auto made = ml::linear{.weight = weights[1], .bias = std::nullopt}(hidden);
                const auto slopes = ml::gradients(ml::mean(made * made), weights);
                weights = {weights[0] - slopes[0], weights[1] - slopes[1]};
                EXPECT_EQ(steps_there(engine, weights), 0);
                EXPECT_TRUE(engine.evaluate(weights));
            }

            return bytes_in(engine, ml::concatenate(weights, 0));
        };
        EXPECT_TRUE(trained_by(neural()) == trained_by(metal()));

        const auto buffer = std::make_shared<const gpu::metal::buffer>(
            *gpu::metal::buffer::make(device(), {.size = first.shape().elements().value() * 2}));
        const auto wrapped = neural().wrap(buffer, ml::dtype::float16, weights_of_a_layer);
        for (auto i = 0; i < 4; i++) {
            const auto written = drawn(random, weights_of_a_layer, 0.1);
            std::ranges::copy(written.bytes(), buffer->bytes().begin());
            EXPECT_EQ(steps_there(layer_of(picture, wrapped)), 0);
            EXPECT_TRUE(bytes_in(neural(), layer_of(picture, wrapped)) ==
                        bytes_in(metal(), layer_of(ml::array{numbers}, ml::array{written})));
        }
    }

    TEST_F(ml_neural, at_64_programs_the_gpu_goes_on) {
        constexpr auto most_programs = 64;
        constexpr auto more_surfaces_than_a_process_gets = 40'000;
        make_engines();
        if (!has_neural()) {
            return;
        }

        auto random = std::mt19937{5};
        const auto numbers = drawn(random, {512, 512}, 0.1);
        const auto matrices = [&](std::size_t count) -> arrays {
            return arrays_of(std::vector(count, numbers));
        };
        const auto products_of = [](const arrays& matrices) -> arrays {
            return matrices | std::views::drop(1) |
                   std::views::transform([&](const ml::array& weight) -> ml::array {
                       return ml::matmul(matrices.front(), weight);
                   }) |
                   std::ranges::to<std::vector>();
        };
        const auto ours = matrices(most_programs + 3);
        for (auto i = 0; i < 2; i++) {
            ASSERT_TRUE(neural().evaluate(products_of(ours)));
        }
        const auto results = products_of(ours);
        EXPECT_EQ(steps_there(neural(), results), most_programs);
        for (const auto& [result, on_metal] :
             std::views::zip(results, products_of(matrices(most_programs + 3)))) {
            const auto expected = read<double>(metal(), on_metal);
            EXPECT_LE(furthest_apart(read<double>(neural(), result), expected), 1e-2 * largest_of(expected));
        }

        const auto other = ml::metal::engine::make(device(), {.neural_engine = true});
        ASSERT_TRUE(other) << other.error();
        const auto theirs = matrices(3);
        for (const auto expected : {0, 0, 0, 2}) {
            if (expected > 0) {
                close_neural();
            }
            ASSERT_TRUE(other->evaluate(products_of(theirs)));
            EXPECT_EQ(steps_there(*other, products_of(theirs)), expected);
        }

        other->trim();
        auto taken = std::vector<neural::surface>{};
        while (taken.size() < more_surfaces_than_a_process_gets) {
            auto surface = neural::unit::make_surface(1);
            if (!surface) {
                break;
            }
            taken.push_back(std::move(surface));
        }
        ASSERT_LT(taken.size(), more_surfaces_than_a_process_gets);
        EXPECT_TRUE(bytes_in(*other, products_of(theirs).front()) ==
                    bytes_in(metal(), products_of(matrices(2)).front()));
        EXPECT_EQ(steps_there(*other, products_of(theirs)), 0);
    }

    TEST_F(ml_neural, other_preferences_stay_on_the_gpu) {
        auto random = std::mt19937{11};
        const auto picture = drawn(random, picture_of_a_layer);
        const auto weight = drawn(random, weights_of_a_layer, 0.1);
        for (const auto& options : {
                 ml::metal::engine_options{.prefer = ml::preference::accuracy},
                 ml::metal::engine_options{.matrices = ml::matrix_units::wherever_possible},
                 ml::metal::engine_options{.matrices = ml::matrix_units::never},
                 ml::metal::engine_options{.fuse = false},
             }) {
            make_engines(options);
            if (!has_neural()) {
                return;
            }

            const auto given = std::array{ml::array{picture}, ml::array{weight}};
            for (auto i = 0; i < 3; i++) {
                evaluate(layer_of(given[0], given[1]));
            }
            EXPECT_EQ(steps_there(layer_of(given[0], given[1])), 0);
        }
    }

    TEST_F(ml_neural, a_mac_without_one_says_so) {
        open_metal({});
        if (!ready()) {
            return;
        }

        const auto made = ml::metal::engine::make(device(), {.neural_engine = true});
        if (made) {
            GTEST_SKIP() << "this Mac has a neural engine";
        }
        EXPECT_TRUE(has_error(made, gpu::metal::error_code::no_suitable_device));
        EXPECT_TRUE(made.error().detail().starts_with("the neural engine can't be used: ")) << made.error();
        EXPECT_EQ(read<double>(floats({2}, {1, 2}) + 1.0F), (std::vector<double>{2, 3}));
    }
} // namespace
