#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/ml/array.hpp"
#include "rei/ml/backend/engine.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/tests/checks.hpp"
#include "rei/ml/tests/steps/host.hpp"

namespace ml = rei::ml;

namespace {
    namespace backend = ml::backend;
    namespace nodes = ml::detail::nodes;
    using ml::detail::operation;
    using ml::tests::host_device;
    using shared_engine = backend::engine_state<host_device>;

    constexpr auto kibibyte = std::uint64_t{1024};
    constexpr auto large = std::uint64_t{64 * kibibyte};
    constexpr auto in_turn = backend::limits{.bound = 1U << 30U, .allocated = 1U << 30U, .under_way = 3};
    constexpr auto at_once = backend::limits{
        .bound = 1U << 30U,
        .allocated = 1U << 30U,
        .computes_at_once = true,
    };

    class engine_with_guests : public shared_engine {
      public:
        using shared_engine::shared_engine;

        [[nodiscard]] auto filled_by_others(std::uint64_t count, std::uint64_t ticket) -> ml::array {
            auto memory = *_pool().lend(count * sizeof(float));
            _pool().arrives(memory, ticket);

            auto made = operation::make(nodes::leaf{}, {}, ml::dtype::float32, {count},
                                        std::source_location::current());
            operation::output_of(made).value = backend::storage{
                .engine = _number(),
                .memory = std::move(memory),
                .strides = {1},
            };

            return made;
        }

        [[nodiscard]] auto read_by_others(const ml::array& array, std::uint64_t ticket)
            -> ml::tests::host_memory {
            const auto memory = backend::tensor_of(array).storage.memory;
            _pool().hold(memory, ticket);

            return *static_cast<const ml::tests::host_memory*>(memory.owner.get());
        }
    };

    class ml_steps : public ml::tests::checks {
      private:
        std::shared_ptr<ml::tests::host> m_host{std::make_shared<ml::tests::host>()};
        std::optional<engine_with_guests> m_engine;

      protected:
        auto make_engine(const backend::limits& limits, const ml::tests::engine_options& options = {})
            -> void {
            m_engine.reset();
            m_host = std::make_shared<ml::tests::host>();
            m_engine.emplace(host_device{m_host, limits}, options);
        }

        [[nodiscard]] static auto make_another(const backend::limits& limits) -> shared_engine {
            return shared_engine{
                host_device{std::make_shared<ml::tests::host>(), limits},
                ml::tests::engine_options{},
            };
        }

        [[nodiscard]] auto host() const -> ml::tests::host& { return *m_host; }
        [[nodiscard]] auto engine() -> engine_with_guests& { return *m_engine; }

        static auto tensor_in(const ml::array& array) -> std::optional<std::span<const std::byte>> {
            const auto* const tensor =
                std::any_cast<ml::detail::given_tensor>(&operation::output_of(array).value);
            return tensor == nullptr ? std::nullopt : std::optional{(*tensor)->bytes()};
        }

        [[nodiscard]] auto evaluate(std::span<const ml::array> arrays,
                                    std::span<const std::uint64_t> after = {}) -> bool {
            const auto done = engine().evaluate(arrays, after);
            EXPECT_TRUE(done) << done.error();
            return done.has_value();
        }

        [[nodiscard]] auto values_of(const ml::array& array) -> std::vector<float> {
            return checks::values_of(engine(), array);
        }
    };

    TEST_F(ml_steps, parameters_are_evaluated_together_and_read_under_their_names) {
        make_engine(in_turn);
        const auto shared = floats({2}, {1, 2}) + floats({2}, {3, 4});
        auto weight = shared * shared;
        auto average = shared + shared;
        auto given = floats({3}, {7, 8, 9});

        const auto model = engine().read({
            {"weight", weight},
            {"norm.average", average, ml::parameters::kind::kept},
            {"given", given},
        });
        ASSERT_TRUE(model) << model.error();
        EXPECT_EQ(host().submissions.size(), 1U);
        ASSERT_EQ(model->entries().size(), 3U);
        for (const auto& [name, array] :
             {std::pair{"weight", weight}, std::pair{"norm.average", average}, std::pair{"given", given}}) {
            const auto found = model->find(name);
            ASSERT_TRUE(found) << name;
            EXPECT_TRUE(std::ranges::equal(*found->get().values<float>(), values_of(array))) << name;
        }

        auto broken = weight + given;
        const auto refused = engine().read({{"weight", weight}, {"broken", broken}});
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().detail(), broken.error()->detail());
        EXPECT_TRUE(
            has_error(engine().read({{"one", weight}, {"one", average}}), ml::error_code::duplicate_name));
    }

    TEST_F(ml_steps, a_device_that_computes_at_once_reads_tensors_where_they_lie) {
        make_engine(at_once);
        const auto given = floats({1000}, counted(1000, 0.0F));
        const auto* const lies_at = tensor_in(given)->data();

        const auto sum = given + given;
        const auto results = std::array{sum, given};
        ASSERT_TRUE(evaluate(results));
        ASSERT_TRUE(tensor_in(given));
        EXPECT_EQ(tensor_in(given)->data(), lies_at);
        EXPECT_EQ(engine().memory().peak, backend::rounded_up(1000 * sizeof(float), 256));
        EXPECT_EQ(values_of(sum)[999], 1998.0F);

        const auto rows = floats({2, 3}, counted(6, 0.0F));
        const auto turned = ml::transpose(rows, {1, 0});
        ASSERT_TRUE(evaluate({&turned, 1}));
        const auto in_rows =
            std::weak_ptr{std::any_cast<ml::detail::given_tensor>(operation::output_of(rows).value)};
        auto other = make_another(in_turn);
        ASSERT_TRUE(other.evaluate(std::array{rows + rows}, {}));
        EXPECT_FALSE(tensor_in(rows));
        EXPECT_FALSE(in_rows.expired());
        EXPECT_EQ(values_of(turned), (std::vector<float>{0, 3, 1, 4, 2, 5}));

        make_engine(in_turn);
        ASSERT_TRUE(evaluate(std::array{given + given, given}));
        EXPECT_FALSE(tensor_in(given));
        EXPECT_EQ(values_of(given), counted(1000, 0.0F));
    }

    TEST_F(ml_steps, a_device_that_computes_at_once_never_writes_over_what_it_was_given) {
        make_engine(at_once, {.memory_limit = 2048 * kibibyte});
        for (const auto is_stored : {true, false}) {
            SCOPED_TRACE(is_stored ? "a value that was computed" : "a tensor");
            auto given = std::optional{floats({large}, counted(large, 1.0F))};
            if (is_stored) {
                given = *given * 1.0F;
                ASSERT_TRUE(evaluate({&*given, 1}));
            }
            const auto next = *given + 1.0F;
            given.reset();

            const auto more_than_the_limit =
                ml::full({1024 * kibibyte}, 1.0F) + ml::slice(next, 0, {.begin = 0, .end = 1});
            const auto refused = engine().evaluate(std::array{next, more_than_the_limit}, {});
            ASSERT_TRUE(has_error(refused, std::make_error_code(std::errc::not_enough_memory)));
            EXPECT_FALSE(next.evaluated());
            EXPECT_EQ(values_of(next), counted(large, 2.0F));
        }
    }

    TEST_F(ml_steps, a_second_engine_is_refused_what_the_first_computes_with) {
        const auto ones = std::vector<float>(8, 1.0F);
        const auto is_told = [](const auto& result, std::string_view reason) -> bool {
            return has_error(result, ml::error_code::invalid_argument) &&
                   result.error().detail().ends_with(reason);
        };
        const auto is_refused = [&](const auto& result) -> bool {
            return is_told(result, "float32 [8]: another engine computes with it at this moment");
        };

        for (const auto is_computed : {false, true}) {
            SCOPED_TRACE(is_computed ? "a step" : "a tensor");
            make_engine(in_turn);
            auto second = make_another(in_turn);
            const auto met = is_computed ? floats({8}, ones) * 1.0F : floats({8}, ones);
            const auto apart = floats({8}, ones);
            host().meanwhile = [&] -> void {
                EXPECT_TRUE(is_refused(second.evaluate({&met, 1}, {})));
                EXPECT_TRUE(is_refused(second.evaluate(std::array{apart + met}, {})));
                EXPECT_TRUE(is_refused(second.explain(std::array{apart + met})));
            };
            ASSERT_TRUE(evaluate(std::array{met + 1.0F}));
            EXPECT_FALSE(host().meanwhile);
            EXPECT_EQ(values_of(apart + met), std::vector<float>(8, 2.0F));
            EXPECT_TRUE(is_told(second.evaluate({&met, 1}, {}), "another engine holds its value"));
        }

        make_engine(at_once);
        auto alike = make_another(at_once);
        auto alone = make_another(in_turn);
        const auto given = floats({8}, ones);
        const auto computed = given * 2.0F;
        host().meanwhile = [&] -> void {
            const auto sum = alike.read(given + 1.0F);
            ASSERT_TRUE(sum) << sum.error();
            EXPECT_EQ(sum->values<float>()->front(), 2.0F);
            EXPECT_TRUE(is_refused(alike.evaluate({&computed, 1}, {})));
            EXPECT_TRUE(is_refused(alone.evaluate(std::array{given + 1.0F}, {})));
            EXPECT_TRUE(alone.read(given));
        };
        ASSERT_TRUE(evaluate({&computed, 1}));
        EXPECT_FALSE(host().meanwhile);

        host().room = 0;
        EXPECT_TRUE(has_error(engine().evaluate(std::array{given + 1.0F}, {}),
                              std::make_error_code(std::errc::not_enough_memory)));
        EXPECT_TRUE(engine().explain(std::array{given + 1.0F}));
        EXPECT_TRUE(alone.evaluate(std::array{given + 1.0F}, {}));
    }

    TEST_F(ml_steps, what_the_host_writes_goes_where_no_submission_reads) {
        constexpr auto firsts = std::array{1.0F, 2.0F, 3.0F, 4.0F, 5.0F};
        for (const auto rows : {std::uint64_t{1}, std::uint64_t{2}}) {
            SCOPED_TRACE(rows == 1 ? "written over at once" : "free after its last reader");
            make_engine(in_turn);
            auto results = std::vector<ml::array>{};
            for (const auto first : firsts) {
                results.push_back(floats({1000}, counted(1000, first)) *
                                  ml::full({rows, 1000}, 10.0F * first));
                ASSERT_TRUE(evaluate({&results.back(), 1}));
                EXPECT_LE(host().submissions.size() - host().finished, in_turn.under_way);
            }
            EXPECT_EQ(host().finished, 2U);
            for (const auto& [result, first] : std::views::zip(results, firsts)) {
                EXPECT_EQ(values_of(result)[7], 10.0F * first * (first + 7.0F));
            }
        }
    }

    TEST_F(ml_steps, an_evaluation_is_handed_over_in_parts_unless_it_writes_over_what_it_was_given) {
        const auto parts_of = [&](ml::array start, std::int32_t steps) -> std::vector<std::size_t> {
            auto chain = std::optional{std::move(start)};
            for (auto i = 0; i < steps; i++) {
                chain = *chain + 1.0F;
            }
            const auto before = host().submissions.size();
            const auto outside = std::array{std::uint64_t{7}};
            EXPECT_TRUE(evaluate({&*chain, 1}, outside));

            const auto sent = host().submissions | std::views::drop(before);
            EXPECT_EQ(sent.front().after, std::vector<std::uint64_t>{7});
            EXPECT_TRUE(std::ranges::all_of(sent | std::views::drop(1),
                                            [](const auto& each) -> bool { return each.after.empty(); }));
            const auto sizes =
                sent |
                std::views::transform([](const auto& each) -> std::size_t { return each.steps.size(); }) |
                std::ranges::to<std::vector>();
            EXPECT_EQ(values_of(*chain)[0], 1.0F + static_cast<float>(steps));

            return sizes;
        };

        make_engine(in_turn);
        EXPECT_EQ(parts_of(floats({8}, counted(8, 1.0F)), 60), (std::vector<std::size_t>{8, 16, 32, 4}));

        auto stored = std::optional{floats({large}, counted(large, 1.0F)) * 1.0F};
        ASSERT_TRUE(evaluate({&*stored, 1}));
        EXPECT_EQ(parts_of(*std::exchange(stored, std::nullopt), 12), std::vector<std::size_t>{12});

        auto in_short_parts = in_turn;
        in_short_parts.dispatches_of_a_part = 20;
        make_engine(in_short_parts);
        EXPECT_EQ(parts_of(floats({8}, counted(8, 1.0F)), 60), (std::vector<std::size_t>{8, 16, 20, 16}));
    }

    TEST_F(ml_steps, what_others_fill_is_awaited_once_and_what_they_read_is_left_alone) {
        constexpr auto far_away = std::uint64_t{1000};
        make_engine(in_turn);
        const auto awaited_by = [&](const ml::array& array) -> std::vector<std::uint64_t> {
            EXPECT_TRUE(evaluate({&array, 1}));
            return host().submissions.back().after;
        };
        const auto first = engine().filled_by_others(8, far_away);
        const auto second = engine().filled_by_others(8, far_away + 1);
        EXPECT_EQ(awaited_by(first + 1.0F), std::vector{far_away});
        EXPECT_EQ(awaited_by(first + 2.0F), std::vector<std::uint64_t>{});
        EXPECT_EQ(awaited_by(second + first), std::vector{far_away + 1});
        EXPECT_EQ(host().finished, 0U);
        EXPECT_TRUE(engine().read(first));
        EXPECT_GE(host().finished, 1U);

        auto shown = std::optional{ml::full({large}, 0.5F) + 0.5F};
        EXPECT_EQ(values_of(*shown)[0], 1.0F);
        const auto read = engine().read_by_others(*shown, far_away);
        const auto before = *read;
        const auto changed = *shown + 1.0F;
        shown.reset();
        EXPECT_EQ(values_of(changed)[0], 2.0F);
        EXPECT_EQ(values_of(ml::full({large}, 7.0F) + 1.0F)[0], 8.0F);
        EXPECT_TRUE(*read == before);
    }

    TEST_F(ml_steps, a_full_device_gets_its_spare_memory_back_and_a_second_try) {
        make_engine(in_turn);
        host().room = 1024 * kibibyte;
        ASSERT_TRUE(evaluate(std::array{ml::full({large}, 1.0F) + 1.0F, ml::full({large}, 1.0F) + 2.0F}));
        EXPECT_GE(engine().memory().spare, 512 * kibibyte);

        const auto larger = ml::full({3 * large}, 1.0F) + 3.0F;
        EXPECT_EQ(values_of(larger), std::vector<float>(3 * large, 4.0F));

        const auto refused = engine().evaluate(std::array{ml::full({4 * large}, 1.0F) + 1.0F}, {});
        ASSERT_TRUE(has_error(refused, std::make_error_code(std::errc::not_enough_memory)));
        EXPECT_TRUE(refused.error().detail().starts_with("add of float32")) << refused.error();
    }

    TEST_F(ml_steps, a_working_set_is_the_limit_unless_a_program_sets_its_own) {
        auto limits = in_turn;
        limits.working_set = 1025 * kibibyte;
        const auto ones = [](std::uint64_t count) -> ml::array { return ml::full({count}, 1.0F); };
        make_engine(limits);
        const auto kept = ones(large) + 1.0F;
        ASSERT_TRUE(evaluate({&kept, 1}));
        ASSERT_TRUE(evaluate(std::array{ones(2 * large) + 1.0F}));

        const auto larger = ones(3 * large) + 1.0F;
        EXPECT_EQ(values_of(larger), std::vector<float>(3 * large, 2.0F));
        const auto refused = engine().evaluate(std::array{ones(large) + 2.0F}, {});
        ASSERT_TRUE(has_error(refused, std::make_error_code(std::errc::not_enough_memory)));
        EXPECT_TRUE(refused.error().detail().ends_with(
            "0 of them spare, and without an engine_options::memory_limit the most is the device's working "
            "set of 1049600"))
            << refused.error();
        EXPECT_EQ(values_of(kept), std::vector<float>(large, 2.0F));

        make_engine(limits, {.memory_limit = 4096 * kibibyte});
        EXPECT_TRUE(evaluate(std::array{ones(3 * large) + 1.0F, ones(2 * large) + 1.0F}));
    }

    TEST_F(ml_steps, a_value_is_read_once_its_own_submission_has_run) {
        make_engine(in_turn);
        const auto given = floats({1000}, counted(1000, 0.0F));
        const auto sum = given + given;
        const auto product = given * given;
        ASSERT_TRUE(evaluate({&sum, 1}));
        ASSERT_TRUE(evaluate({&product, 1}));
        ASSERT_EQ(host().submissions.size(), 2U);

        EXPECT_EQ(values_of(sum)[999], 1998.0F);
        EXPECT_EQ(host().finished, 1U);

        host().fails = 2;
        EXPECT_FALSE(engine().read(product));
        EXPECT_EQ(values_of(sum)[999], 1998.0F);
    }

    TEST_F(ml_steps, a_value_that_lies_in_a_row_is_read_without_a_copy) {
        make_engine(in_turn);
        const auto rows = floats({3, 4}, counted(12, 0.0F)) + 1.0F;
        const auto turned = ml::transpose(rows, {1, 0});
        const auto second = ml::slice(rows, 0, {.begin = 1, .end = 2});
        ASSERT_TRUE(evaluate(std::array{rows, turned, second}));

        const auto sent = host().submissions.size();
        EXPECT_EQ(values_of(rows), counted(12, 1.0F));
        EXPECT_EQ(values_of(second), counted(4, 5.0F));
        EXPECT_EQ(host().submissions.size(), sent);
        EXPECT_EQ(values_of(turned), (std::vector<float>{1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12}));
        EXPECT_EQ(host().submissions.size(), sent + 1);
    }
} // namespace
