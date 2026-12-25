#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <functional>
#include <iostream>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/metal.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/cpu.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/metal.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/vk.hpp"

namespace gpu = rei::gpu;
namespace ml = rei::ml;

namespace {
    using extents = std::vector<std::uint64_t>;
    using results = std::vector<std::vector<double>>;

    enum class graph_kind : std::uint8_t { whole_numbers, smooth_functions };

    class random_graph {
      private:
        std::mt19937 m_random;
        ml::dtype m_dtype;
        graph_kind m_kind;
        std::vector<ml::array> m_parameters{};
        std::vector<ml::array> m_steps{};

        auto _number() -> double {
            constexpr auto largest_whole = std::uint64_t{2};
            if (m_kind == graph_kind::whole_numbers) {
                return static_cast<double>(below((2 * largest_whole) + 1)) - largest_whole;
            }

            return (static_cast<double>(m_random() >> 8U) / 0x1p23) - 1;
        }

      public:
        random_graph(std::uint32_t seed, ml::dtype dtype, graph_kind kind)
            : m_random(seed), m_dtype(dtype), m_kind(kind) {}

        auto below(std::uint64_t bound) -> std::uint64_t { return m_random() % bound; }
        auto axis() -> std::int32_t { return static_cast<std::int32_t>(below(4)); }

        auto axes() -> ml::axes {
            auto chosen = ml::axes{axis()};
            for (const auto axis : {0, 1, 2, 3}) {
                if (axis != chosen.front() && below(2) == 0) {
                    chosen.push_back(axis);
                }
            }

            return chosen;
        }

        auto drawn(const extents& shape) -> ml::array {
            auto values = std::vector<double>(*ml::shape{shape}.elements());
            std::ranges::generate(values, [&] -> double { return _number(); });
            const auto tensor =
                ml::tensor_view::make(ml::dtype::float64, ml::shape{shape}, std::as_bytes(std::span{values}));

            return m_parameters.emplace_back(*ml::convert(*tensor, m_dtype));
        }

        auto beside(const ml::array& value) -> ml::array {
            auto shape = std::ranges::to<extents>(value.shape().extents());
            for (auto& extent : shape) {
                extent = below(2) == 0 ? extent : 1;
            }

            return drawn(shape);
        }

        auto earlier(const ml::array& value) -> ml::array {
            const auto found =
                std::ranges::find(m_steps, value.shape(),
                                  [](const ml::array& step) -> const ml::shape& { return step.shape(); });
            return found == m_steps.end() ? drawn(std::ranges::to<extents>(value.shape().extents())) : *found;
        }

        auto keep(const ml::array& value) -> void { m_steps.push_back(value); }

        [[nodiscard]] auto rounds() const noexcept -> bool { return m_kind == graph_kind::smooth_functions; }

        [[nodiscard]] auto settled(const ml::array& value) const -> ml::array {
            constexpr auto largest = 8;
            return m_kind == graph_kind::whole_numbers ? ml::minimum(ml::maximum(value, -largest), largest)
                                                       : ml::tanh(value * 0.1);
        }

        [[nodiscard]] auto parameters() const -> std::span<const ml::array> { return m_parameters; }
    };

    using step = std::function<auto(random_graph& graph, const ml::array& value)->ml::array>;

    auto over_axes(const ml::array& value, const ml::axes& axes, const auto& reduce) -> ml::array {
        auto kept = std::ranges::to<extents>(value.shape().extents());
        for (const auto axis : axes) {
            kept[axis] = 1;
        }

        return ml::reshape(reduce(value, axes), ml::shape{kept});
    }

    auto part_of(random_graph& graph, const ml::array& value, std::int32_t axis) -> ml::array {
        const auto extent = value.shape().extents()[axis];
        const auto begin = graph.below(extent);

        return ml::slice(value, axis, {.begin = begin, .end = begin + 1 + graph.below(extent - begin)});
    }

    const auto moves = std::vector<step>{
        [](random_graph& graph, const ml::array& value) -> ml::array {
            auto order = ml::axes{0, 1, 2, 3};
            std::ranges::rotate(order, order.begin() + graph.axis());
            std::swap(order[0], order[graph.below(4)]);
            return ml::transpose(value, order);
        },
        [](random_graph&, const ml::array& value) -> ml::array {
            const auto shape = value.shape().extents();
            return ml::reshape(value, {shape[1], shape[0] * shape[3], 1, shape[2]});
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            return part_of(graph, value, graph.axis());
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto axis = graph.axis();
            const auto other = graph.earlier(value);
            return ml::concatenate({part_of(graph, other, axis), value, other}, axis);
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            return ml::pad(value, graph.axis(), {.before = graph.below(3), .after = graph.below(3)}, 1);
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto rows = value.shape().extents()[0];
            auto indices = *ml::tensor::make(ml::dtype::uint32, {1 + graph.below(4)});
            std::ranges::generate(*indices.values<std::uint32_t>(), [&] -> std::uint32_t {
                return static_cast<std::uint32_t>(graph.below(rows));
            });
            return ml::take(value, ml::array{std::move(indices)});
        },
        [](random_graph&, const ml::array& value) -> ml::array {
            return value.shape().extents()[1] % 4 == 0 ? ml::pixel_shuffle(value, 2) : -value;
        },
    };

    const auto products = std::vector<step>{
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto shape = value.shape().extents();
            const auto outputs = graph.below(2) == 0 ? 64 : 1 + graph.below(24);
            const auto rows = ml::reshape(value, {shape[0] * shape[1] * shape[2], shape[3]});
            return ml::reshape(ml::matmul(rows, graph.drawn({shape[3], outputs})),
                               {shape[0], shape[1], shape[2], outputs});
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto shape = value.shape().extents();
            const auto left = graph.drawn({shape[0], 1, shape[2], 1 + graph.below(24)});
            return ml::matmul(ml::transpose(left, {0, 1, 3, 2}), value);
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto channels = value.shape().extents()[1];
            const auto is_wide = channels >= 48;
            const auto outputs = is_wide && graph.rounds() ? 64 : 1 + graph.below(8);
            const auto rows = is_wide ? 3 : 1 + graph.below(3);
            const auto stride = static_cast<std::uint32_t>(1 + graph.below(2));
            return ml::convolve(value, graph.drawn({outputs, channels, rows, 3}), graph.drawn({outputs}),
                                {.stride = {stride, stride}, .padding = {1, 1}});
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto channels = value.shape().extents()[1];
            return ml::convolve_transposed(value, graph.drawn({channels, 1 + graph.below(8), 3, 4}),
                                           std::nullopt, {.stride = {2, 1}, .padding = {1, 1}});
        },
    };

    const auto on_whole_numbers = std::vector<step>{
        [](random_graph& graph, const ml::array& value) -> ml::array { return value + graph.beside(value); },
        [](random_graph& graph, const ml::array& value) -> ml::array { return graph.beside(value) - value; },
        [](random_graph& graph, const ml::array& value) -> ml::array { return value * graph.beside(value); },
        [](random_graph& graph, const ml::array& value) -> ml::array { return value - graph.earlier(value); },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            return ml::maximum(value, graph.beside(value));
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto other = graph.beside(value);
            return ml::select(value < other, value + 3, -other);
        },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::relu(value) + 1; },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::leaky_relu(value, 0.5); },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::absolute(value) - 2; },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto sums =
                over_axes(value, graph.axes(), [](const ml::array& given, const ml::axes& axes) -> ml::array {
                    return ml::sum(given, axes);
                });
            return value + graph.settled(sums);
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto largest =
                over_axes(value, graph.axes(), [](const ml::array& given, const ml::axes& axes) -> ml::array {
                    return ml::max(given, axes);
                });
            return value - ml::detach(largest);
        },
        [](random_graph&, const ml::array& value) -> ml::array {
            return ml::convert(ml::convert(value, ml::dtype::float16) + 1, value.dtype());
        },
    };

    const auto smooth = std::vector<step>{
        [](random_graph& graph, const ml::array& value) -> ml::array { return value + graph.beside(value); },
        [](random_graph& graph, const ml::array& value) -> ml::array { return value * graph.beside(value); },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto other = graph.earlier(value);
            return value / ((other * other) + 1);
        },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::exp(ml::tanh(value)); },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::log((value * value) + 1); },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::sqrt((value * value) + 1); },
        [](random_graph&, const ml::array& value) -> ml::array {
            return ml::reciprocal((value * value) + 1);
        },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::sigmoid(value); },
        [](random_graph&, const ml::array& value) -> ml::array { return ml::gelu(value); },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            return ml::softmax(value, graph.axis());
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            return value * ml::log_softmax(value, graph.axis());
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            const auto means =
                over_axes(value, graph.axes(), [](const ml::array& given, const ml::axes& axes) -> ml::array {
                    return ml::mean(given, axes);
                });
            return value - means;
        },
        [](random_graph& graph, const ml::array& value) -> ml::array {
            return ml::resize(value, {1 + graph.below(20), 1 + graph.below(20)});
        },
    };

    auto graph_of(std::uint32_t seed, ml::dtype dtype, graph_kind kind) -> std::vector<ml::array> {
        constexpr auto rounds = 2;
        constexpr auto between_large_ones = 4U;
        const auto& functions = kind == graph_kind::whole_numbers ? on_whole_numbers : smooth;
        const auto is_large = seed / 2 % between_large_ones == 0;

        auto graph = random_graph{seed, dtype, kind};
        auto value = is_large ? graph.drawn({2, 64, 20, 32})
                              : graph.drawn({
                                    1 + graph.below(3),
                                    4 * (1 + graph.below(3)),
                                    3 + graph.below(8),
                                    3 + graph.below(12),
                                });
        for (auto round = 0; round < rounds; round++) {
            for (const auto& steps : {std::cref(functions), std::cref(moves), std::cref(functions)}) {
                value = steps.get()[graph.below(steps.get().size())](graph, value);
                graph.keep(value);
            }
            value = graph.settled(products[graph.below(products.size())](graph, value));
        }

        auto roots = ml::gradients(ml::sum(value * graph.earlier(value)), graph.parameters());
        roots.push_back(value);

        return roots;
    }

    class ml_engines : public ml::tests::checks {
      private:
        struct entry {
            std::string_view name;
            std::function<auto(std::span<const ml::array>)->results> read;
        };

        std::optional<gpu::vk::instance> m_instance;
        std::vector<entry> m_engines{};

        template <typename EngineType>
        auto _add(std::string_view name, std::expected<EngineType, rei::error> engine) -> void {
            ASSERT_TRUE(engine) << name << ": " << engine.error();

            m_engines.push_back({
                .name = name,
                .read = [engine = std::move(*engine)](std::span<const ml::array> arrays) -> results {
                    const auto done = engine.evaluate(arrays);
                    EXPECT_TRUE(done) << done.error();

                    auto found = results{};
                    for (const auto& array : arrays) {
                        const auto tensor = engine.read(array);
                        EXPECT_TRUE(tensor) << tensor.error();
                        found.push_back(tensor ? doubles_of(tensor->view()) : std::vector<double>{});
                    }

                    return found;
                },
            });
        }

        auto _add_vulkan() -> void {
            auto instance = gpu::vk::instance::make({.application = "engines"});
            const auto device = instance.and_then([](const gpu::vk::instance& made) -> auto {
                return gpu::vk::device::make(made, {.prefer = ml::vk::engine::features(), .compute = true});
            });
            if (!device && std::getenv("REI_GPU_VK_REQUIRE_DRIVER") == nullptr) {
                std::cout << "without Vulkan: " << device.error() << "\n";
                return;
            }
            ASSERT_TRUE(device) << device.error();

            m_instance = std::move(*instance);
            _add("Vulkan", ml::vk::engine::make(*device));
        }

      protected:
        auto SetUp() -> void override {
            _add("CPU", ml::cpu::engine::make());
            _add("Metal", gpu::metal::device::make().and_then([](const gpu::metal::device& device) -> auto {
                return ml::metal::engine::make(device);
            }));
            _add_vulkan();
        }

        auto TearDown() -> void override {
            m_engines.clear();
            m_instance.reset();
        }

        [[nodiscard]] auto engines() const -> std::span<const entry> { return m_engines; }

        static auto expect_close(const results& found, const results& exact, double part_of_the_largest)
            -> void {
            const auto bound =
                part_of_the_largest *
                std::ranges::max(exact | std::views::join | std::views::transform([](double value) -> double {
                                     return std::abs(value);
                                 }));
            ASSERT_EQ(found.size(), exact.size());
            for (auto i = 0uz; i < found.size(); i++) {
                ASSERT_EQ(found[i].size(), exact[i].size());
                const auto wrong =
                    std::ranges::mismatch(found[i], exact[i], [&](double left, double right) -> bool {
                        return std::abs(left - right) <= bound;
                    });
                EXPECT_TRUE(wrong.in1 == found[i].end())
                    << std::format("element {} of result {} is {} and not {}, {} off is allowed",
                                   wrong.in1 - found[i].begin(), i, *wrong.in1, *wrong.in2, bound);
            }
        }
    };

    TEST_F(ml_engines, random_graphs_agree) {
        constexpr auto graphs = 100U;
        for (auto seed = 0U; seed < graphs; seed++) {
            const auto kind = seed % 2 == 0 ? graph_kind::whole_numbers : graph_kind::smooth_functions;
            const auto exact = engines().front().read(graph_of(seed, ml::dtype::float64, kind));
            for (const auto& [name, read] : engines()) {
                SCOPED_TRACE(std::format("graph {} on {}", seed, name));
                expect_close(read(graph_of(seed, ml::dtype::float32, kind)), exact,
                             kind == graph_kind::whole_numbers ? 0 : 3e-5);
            }
        }
    }
} // namespace
