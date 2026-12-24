#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <future>
#include <limits>
#include <ranges>
#include <source_location>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/gpu/vk.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/gradients.hpp"
#include "rei/ml/random.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/support.hpp"
#include "rei/ml/vk/detail/kernels.hpp"

namespace ml = rei::ml;
namespace gpu = rei::gpu;

namespace {
    using gpu::vk::feature;
    using ml::detail::operation;
    namespace nodes = ml::detail::nodes;

    constexpr auto floats =
        std::array{ml::dtype::float32, ml::dtype::float16, ml::dtype::bfloat16, ml::dtype::float64};
    constexpr auto wide = std::uint64_t{2049};
    static_assert(wide * wide > 65535 * 64);

    class ml_lookups : public ml::tests::engines {
      protected:
        static auto stored(std::uint32_t index, std::string_view name) -> const ml::tensor_view& {
            return reference().find(std::format("take.{}.{}", index, name))->get();
        }

        static auto indices_of(std::uint32_t index) -> ml::array {
            return ml::array{ml::tensor{stored(index, "indices")}};
        }

        template <typename StoredType>
        static auto stored_in(ml::dtype dtype, std::uint32_t index, std::string_view name) -> ml::array {
            const auto& values = stored(index, name);
            return numbers<double>(dtype, values.shape(),
                                   std::ranges::to<std::vector<double>>(*values.values<StoredType>()));
        }

        static auto on_the_gpu(ml::dtype dtype, const std::vector<double>& values) -> ml::array {
            return ml::convert(numbers<double>(ml::dtype::float64, {values.size()}, values), dtype);
        }

        static auto patterned(const ml::tensor_view& values, ml::dtype dtype) -> ml::tensor {
            auto result = *ml::tensor::make(dtype, values.shape());
            const auto width = ml::bits(dtype) / 8;
            for (auto i = 0uz; i < result.bytes().size(); i++) {
                const auto value = std::to_integer<std::size_t>(values.bytes()[i / width]);
                result.bytes()[i] = static_cast<std::byte>(value + (37 * (i % width)));
            }

            return result;
        }

        static auto views_of(const ml::array& value) -> std::array<ml::array, 3> {
            const auto rank = static_cast<std::int32_t>(value.shape().extents().size());
            const auto as_it_is = std::views::iota(0, rank);

            return {
                value,
                part_of_a_larger_one(value, std::ranges::to<ml::axes>(as_it_is)),
                part_of_a_larger_one(value, std::ranges::to<ml::axes>(as_it_is | std::views::reverse)),
            };
        }

        static auto slope_of(const ml::array& slope, const ml::array& indices, const ml::shape& table)
            -> ml::array {
            return operation::make(nodes::take{.target = nodes::role::first}, {slope, indices}, slope.dtype(),
                                   table, std::source_location::current());
        }

        [[nodiscard]] auto adds_whole() const -> bool {
            return device().has(feature::shader_buffer_int64_atomics);
        }
        [[nodiscard]] auto adds_up() const -> bool {
            return adds_whole() || device().has(feature::shader_buffer_float32_atomic_add_ext);
        }

        auto expect_refusal(const ml::array& array, ml::error_code code) const -> void {
            const auto refused = engine().evaluate({array});
            ASSERT_FALSE(refused);
            EXPECT_EQ(refused.error().code(), code) << refused.error();
        }
    };

    TEST_F(ml_lookups, rows_equal_pytorch_in_every_dtype) {
        make_engine();
        if (!ready()) {
            return;
        }

        for (const auto index : {0U, 1U, 2U}) {
            const auto places = views_of(indices_of(index));
            for (auto i = 0U; i <= std::to_underlying(ml::dtype::uint64); i++) {
                const auto dtype = static_cast<ml::dtype>(i);
                if (ml::bits(dtype) < 8) {
                    continue;
                }

                const auto table = views_of(ml::array{patterned(stored(index, "table"), dtype)});
                const auto expected = patterned(stored(index, "result"), dtype);
                for (auto view = 0uz; view < table.size(); view++) {
                    SCOPED_TRACE(std::format("lookup {} in {}, view {}", index, dtype, view));
                    const auto rows = ml::take(table[view], places[places.size() - 1 - view]);
                    const auto read = engine().read(rows);
                    ASSERT_TRUE(read) << read.error();
                    EXPECT_EQ(read->shape(), expected.shape());
                    EXPECT_TRUE(std::ranges::equal(read->bytes(), expected.bytes()));
                    EXPECT_EQ(engine().path(rows), std::nullopt);
                }
            }
        }

        auto bytes = *ml::tensor::make(ml::dtype::uint8, {3, wide});
        std::ranges::generate(bytes.bytes(), [next = 0U] mutable -> std::byte {
            return static_cast<std::byte>(next++ * 7 / 4);
        });
        auto order = std::vector<std::uint32_t>(wide);
        std::ranges::generate(order, [next = 0U] mutable -> std::uint32_t { return next++ * 5 % 3; });
        const auto rows = engine().read(
            ml::take(ml::array{bytes}, array_of<std::uint32_t>(ml::dtype::uint32, {wide}, order)));
        ASSERT_TRUE(rows) << rows.error();
        for (auto i = 0uz; i < wide; i++) {
            ASSERT_TRUE(std::ranges::equal(rows->bytes().subspan(i * wide, wide),
                                           std::as_const(bytes).bytes().subspan(order[i] * wide, wide)))
                << i;
        }

        make_engine({feature::shader_int8});
        const auto places = array_of<std::int32_t>(ml::dtype::int32, {1}, std::array{1});
        expect_refusal(ml::take(ml::array{bytes}, places), ml::error_code::no_kernel);
        EXPECT_EQ(read<double>(ml::take(numbers<double>(ml::dtype::float32, {2}, {3, 4}), places)),
                  std::vector{4.0});
    }

    TEST_F(ml_lookups, an_index_is_checked_while_another_thread_evaluates_its_array) {
        make_engine();
        if (!ready()) {
            return;
        }

        const auto table = numbers<double>(ml::dtype::float32, {3}, {5, 6, 7});
        const auto order = std::vector<std::int32_t>(std::size_t{1} << 20U, 2);
        for (auto turn = 0; turn < 10; turn++) {
            const auto places = array_of<std::int32_t>(ml::dtype::int32, {order.size()}, order);
            auto is_done = std::atomic<bool>{false};
            auto evaluation = std::async(std::launch::async, [&] -> bool {
                const auto done = engine().evaluate({ml::sum(places)});
                is_done = true;
                return done.has_value();
            });
            auto refused = 0;
            do {
                refused += ml::take(table, places).error() ? 1 : 0;
            } while (!is_done);
            EXPECT_TRUE(evaluation.get());
            EXPECT_EQ(refused, 0);
        }
    }

    TEST_F(ml_lookups, slopes_equal_pytorch_on_every_path) {
        for (const auto withheld :
             {feature::shader_buffer_float32_atomic_add_ext, feature::shader_buffer_int64_atomics}) {
            SCOPED_TRACE(std::format("without {}", gpu::vk::to_string(withheld)));
            make_engine({withheld}, {.narrow_float64 = true});
            if (!ready()) {
                return;
            }
            if (!adds_up()) {
                continue;
            }

            for (const auto dtype : floats) {
                const auto in_a_type = adds_whole() ? ml::path::hardware : ml::path::generic;
                const auto path = dtype == ml::dtype::float64 ? ml::path::converted : in_a_type;

                for (const auto index : {0U, 1U, 2U}) {
                    SCOPED_TRACE(std::format("lookup {} in {}", index, dtype));
                    const auto expected = read<double>(stored_in<std::int16_t>(dtype, index, "table_slope"));
                    const auto slope = stored_in<std::int8_t>(dtype, index, "slope");
                    const auto table = stored_in<std::int8_t>(dtype, index, "table");
                    const auto places = views_of(indices_of(index));

                    const auto loss = ml::sum(ml::take(table, places[0]) * slope);
                    EXPECT_EQ(read<double>(ml::gradients(loss, {table}).front()), expected);
                    for (const auto& [slopes, indices] :
                         std::views::zip(views_of(slope), places | std::views::reverse)) {
                        const auto added = slope_of(slopes, indices, table.shape());
                        EXPECT_EQ(read<double>(added), expected);
                        EXPECT_EQ(engine().path(added), path);
                    }
                }

                SCOPED_TRACE(std::format("2112 rows onto one in {}", dtype));
                auto shares = std::vector<double>(2 * 2112);
                auto totals = std::vector<double>(3 * 2);
                for (auto i = 0uz; i < shares.size(); i++) {
                    shares[i] = static_cast<double>(i * 5 % 13);
                    totals[2 + (i % 2)] += shares[i];
                }
                const auto second =
                    ml::broadcast(array_of<std::int32_t>(ml::dtype::int32, {}, std::array{1}), {33, 64});
                EXPECT_EQ(read<double>(slope_of(numbers<double>(dtype, {33, 64, 2}, shares), second, {3, 2})),
                          rounded<double>(dtype, totals));
            }

            auto order = std::vector<std::int32_t>(wide);
            auto columns = std::vector<double>(wide);
            auto totals = std::vector<double>(3 * wide);
            for (auto i = 0uz; i < wide; i++) {
                order[i] = static_cast<std::int32_t>(i * i % 3);
                columns[i] = static_cast<double>(i % 5);
            }
            for (auto i = 0uz; i < wide * wide; i++) {
                totals[(order[i / wide] * wide) + (i % wide)] += columns[i % wide];
            }
            const auto places = array_of<std::int32_t>(ml::dtype::int32, {wide}, order);
            const auto slopes =
                ml::broadcast(numbers<double>(ml::dtype::float32, {wide}, columns), {wide, wide});
            EXPECT_EQ(read<double>(slope_of(slopes, places, {3, wide})), totals);

            if (adds_whole()) {
                const auto uneven = ml::normal({5}, {wide, 7});
                const auto bits = values_of<std::uint32_t>(slope_of(uneven, places, {3, 7}));
                for (auto turn = 0; turn < 4; turn++) {
                    EXPECT_EQ(values_of<std::uint32_t>(slope_of(uneven, places, {3, 7})), bits);
                }
            }

            const auto one = ml::full({1}, 1);
            const auto too_many = ml::shape{std::uint64_t{1} << 32U};
            expect_refusal(slope_of(ml::broadcast(one, too_many),
                                    ml::broadcast(ml::convert(one, ml::dtype::int32), too_many), {3}),
                           ml::error_code::too_large);
        }
    }

    TEST_F(ml_lookups, how_a_slope_is_added_up_follows_from_the_table_and_the_indices) {
        const auto facts = ml::vk::detail::facts{
            .features =
                {
                    feature::shader_buffer_int64_atomics,
                    feature::shader_buffer_float32_atomic_add_ext,
                    feature::shader_int64,
                },
            .largest_buffer = 800,
        };
        const auto chosen = [&](std::uint64_t rows, std::uint64_t count) -> ml::vk::detail::chosen {
            const auto indices = ml::full({count}, 0, ml::dtype::int32);
            const auto added = slope_of(ml::full({count}, 1), indices, {rows});
            return ml::vk::detail::choose(facts, nodes::take{.target = nodes::role::first}, added);
        };
        EXPECT_EQ(chosen(100, 200)->path, ml::path::hardware);
        EXPECT_EQ(chosen(101, 200)->path, ml::path::generic);
        const auto refused = chosen(1, 201);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().code(), ml::error_code::too_large);
    }

    TEST_F(ml_lookups, an_index_outside_the_table_gives_zeros_and_adds_nothing) {
        for (const auto withheld :
             {feature::shader_buffer_float32_atomic_add_ext, feature::shader_buffer_int64_atomics}) {
            SCOPED_TRACE(std::format("without {}", gpu::vk::to_string(withheld)));
            make_engine({withheld});
            if (!ready()) {
                return;
            }

            const auto table = numbers<double>(ml::dtype::float32, {3, 2}, {1, 2, 3, 4, 5, 6});
            const auto slope = numbers<double>(ml::dtype::float32, {7, 2},
                                               {100, 100, 1, 2, 100, 100, 10, 20, 100, 100, 3, 4, 100, 100});
            for (const auto& [dtype, places] : {
                     std::pair{ml::dtype::int32, std::vector<double>{-1, 2, 3, 0, 0x7FFFFFFF, 2, -0x1p31}},
                     std::pair{ml::dtype::uint32, std::vector<double>{3, 2, 1e9, 0, 0x1p31, 2, 0xFFFFFFFF}},
                 }) {
                SCOPED_TRACE(std::format("{}", dtype));
                const auto indices = on_the_gpu(dtype, places);
                for (const auto& view : views_of(table)) {
                    EXPECT_EQ(read<double>(ml::take(view, indices)),
                              (std::vector<double>{0, 0, 5, 6, 0, 0, 1, 2, 0, 0, 5, 6, 0, 0}));
                }
                if (adds_up()) {
                    EXPECT_EQ(read<double>(slope_of(slope, indices, table.shape())),
                              (std::vector<double>{10, 20, 0, 0, 4, 6}));
                }
            }

            const auto of_the_host = array_of<std::int32_t>(ml::dtype::int32, {2}, std::array{-1, 1});
            EXPECT_TRUE(ml::take(table, of_the_host).error());
            ASSERT_TRUE(engine().evaluate({of_the_host + 1}));
            EXPECT_EQ(read<double>(ml::take(table, of_the_host)), (std::vector<double>{0, 0, 3, 4}));

            const auto of_three = numbers<double>(ml::dtype::float32, {3, 1}, {1, 2, 3});
            const auto slope_through = [&](const ml::array& places, double far) -> ml::array {
                const auto shares = numbers<double>(ml::dtype::float32, {4, 1}, {1, 2, far, 4});
                return ml::gradients(ml::sum(ml::take(of_three, places) * shares), {of_three}).front();
            };
            for (const auto far : {1e15, std::numeric_limits<double>::infinity()}) {
                if (!adds_up()) {
                    continue;
                }
                for (const auto& places : {
                         on_the_gpu(ml::dtype::int32, {0, 1, -1, 1}),
                         on_the_gpu(ml::dtype::int32, {0, 1, 3, 1}),
                         on_the_gpu(ml::dtype::uint32, {0, 1, 3, 1}),
                     }) {
                    EXPECT_EQ(read<double>(slope_through(places, far)), (std::vector<double>{1, 6, 0}));
                }
            }
            const auto selects = [&](const ml::array& places) -> std::ptrdiff_t {
                return std::ranges::count(*engine().explain({slope_through(places, 1)}), "select",
                                          &ml::engine_step::operation);
            };
            if (adds_up()) {
                EXPECT_EQ(selects(on_the_gpu(ml::dtype::int32, {0, 1, 2, 1})), 2);
                EXPECT_EQ(selects(array_of<std::int32_t>(ml::dtype::int32, {4}, std::array{0, 1, 2, 1})), 0);
            }

            if (adds_whole()) {
                const auto endless =
                    numbers<double>(ml::dtype::float32, {2}, {std::numeric_limits<double>::infinity(), 1});
                const auto added =
                    read<double>(slope_of(endless, on_the_gpu(ml::dtype::int32, {-1, 0}), {2}));
                EXPECT_TRUE(std::ranges::all_of(added, [](double sum) -> bool { return std::isnan(sum); }))
                    << testing::PrintToString(added);
            }
        }

        const auto last = on_the_gpu(ml::dtype::int32, {0x7FFFFFFF, -2, -1});
        const auto row = ml::full({1}, 7);
        constexpr auto most_rows = std::uint64_t{1} << 31U;
        EXPECT_EQ(read<double>(ml::take(ml::broadcast(row, {most_rows}), last)),
                  (std::vector<double>{7, 0, 0}));
        expect_refusal(ml::take(ml::broadcast(row, {most_rows + 1}), last), ml::error_code::too_large);
    }

    TEST_F(ml_lookups, a_device_without_atomics_refuses_the_slope) {
        make_engine({feature::shader_buffer_int64_atomics, feature::shader_buffer_float32_atomic_add_ext});
        if (!ready()) {
            return;
        }

        const auto table = numbers<double>(ml::dtype::float32, {2}, {3, 4});
        const auto rows = ml::take(table, array_of<std::int32_t>(ml::dtype::int32, {2}, std::array{1, 1}));
        expect_refusal(ml::gradients(ml::sum(rows), {table}).front(), ml::error_code::no_kernel);
        EXPECT_EQ(read<double>(rows), (std::vector<double>{4, 4}));

        make_engine();
        const auto doubles = numbers<double>(ml::dtype::float64, {2}, {3, 4});
        expect_refusal(slope_of(doubles, on_the_gpu(ml::dtype::int32, {1, 1}), {2}),
                       ml::error_code::no_kernel);
    }
} // namespace
