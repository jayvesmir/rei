#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <ratio>
#include <span>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/timer.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/choices.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/winograd.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/pool.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/backend/vk/tuned.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::backend::vk {
    namespace {
        namespace nodes = ml::detail::nodes;
        using ml::detail::operation;
        using clock = std::chrono::steady_clock;
        using duration = std::chrono::duration<double, std::nano>;

        constexpr auto numbers_of_a_draw = 16uz;
        constexpr auto trials = 4U;
        constexpr auto measured_rounds = 16U;
        constexpr auto most_waiting = 2uz;
        constexpr auto wanted_run = duration{std::chrono::milliseconds{5}};
        constexpr auto time_to_settle = duration{std::chrono::milliseconds{80}};
        constexpr auto time_to_warm_up = duration{std::chrono::seconds{1}};
        constexpr auto share_of_the_checks = 0.25;
        constexpr auto share_of_the_first_races = 0.6;
        constexpr auto share_of_the_warm_up = 0.125;
        constexpr auto most_times_slower = 2.0;

        struct session {
            vk::device device;
            vk::tuning_rules rules;
            clock::time_point begun;
            duration limit;
            std::shared_ptr<backend::memory_pool<vk::device>> pool{
                std::make_shared<backend::memory_pool<vk::device>>(device, std::nullopt),
            };

            [[nodiscard]] auto is_over(double share = 1) const -> bool {
                return clock::now() - begun >= limit * share;
            }

            [[nodiscard]] auto record() -> vk::recording { return device.record("tune", pool->lender()); }
        };

        struct submission {
            gpu::vk::ticket ticket;
            std::uint64_t number;
        };

        struct problem {
            ml::array array;
            std::vector<backend::tensor> operands;
            backend::tensor result;
        };

        struct contender {
            backend::candidate candidate;
            bool is_built_in{false};
            std::uint32_t repeats{1};
            duration time_of_one{};
            duration time_of_a_run{};
        };

        struct match {
            ml::array array;
            std::string name;
            std::vector<contender> contenders;
            std::vector<std::vector<double>> rounds{};
        };

        struct timing {
            duration on_the_host;
            duration on_the_card;
        };

        using timings = std::vector<timing>;

        template <typename CallType>
        auto with_node(const ml::array& array, const CallType& call)
            -> std::invoke_result_t<const CallType&, const nodes::matmul&> {
            const auto& node = operation::of(array).node();
            const auto* const product = std::get_if<nodes::matmul>(&node);

            return product == nullptr ? call(std::get<nodes::convolve>(node)) : call(*product);
        }

        auto does_not_fit(const rei::error& error) -> bool {
            return error.code() == gpu::vk::error_code::out_of_memory ||
                   error.code() == ml::error_code::too_large;
        }

        auto is_plain(const backend::candidate& candidate) -> bool {
            return candidate.choice.path != ml::path::hardware && candidate.choice.kernel != "winograd";
        }

        auto can_be_compared(const ml::array& array, const backend::candidate& candidate) -> bool {
            const auto* const node = std::get_if<nodes::convolve>(&operation::of(array).node());

            return candidate.is_exact || node == nullptr ||
                   backend::winograd_keeps_whole_numbers(*node, array);
        }

        auto are_the_same_whole_numbers(std::span<const std::byte> found, std::span<const std::byte> expected)
            -> bool {
            const auto number_at = [](std::span<const std::byte> bytes, std::size_t index) -> float {
                auto number = float{};
                std::memcpy(&number, &bytes[index * sizeof(number)], sizeof(number));

                return std::round(number);
            };

            return std::ranges::all_of(std::views::iota(0uz, found.size() / sizeof(float)),
                                       [&](std::size_t index) -> bool {
                                           return number_at(found, index) == number_at(expected, index);
                                       });
        }

        auto describe(const session& session, const ml::array& array, const backend::candidate& candidate)
            -> std::string {
            return with_node(array, [&](const auto& node) -> std::string {
                return backend::describe(session.device.facts(), node, candidate.choice);
            });
        }

        auto submit(session& session, vk::recording recording) -> std::expected<submission, rei::error> {
            if (session.is_over()) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::timed_out)});
            }

            return session.device.submit(std::move(recording), {})
                .transform([&](gpu::vk::ticket ticket) -> submission {
                    return {.ticket = ticket, .number = session.pool->submitted()};
                });
        }

        auto wait(session& session, const submission& submitted) -> std::expected<void, rei::error> {
            return session.device.wait(submitted.ticket).transform([&] -> void {
                session.pool->finished(submitted.number);
            });
        }

        auto run(session& session, vk::recording recording) -> std::expected<void, rei::error> {
            return submit(session, std::move(recording))
                .and_then([&](const submission& submitted) -> std::expected<void, rei::error> {
                    return wait(session, submitted);
                });
        }

        auto problem_of(session& session, const ml::array& array) -> std::expected<problem, rei::error> {
            session.pool->trim();
            auto recording = session.record();
            auto& recorder = recording.recorder();
            auto operands = std::vector<backend::tensor>{};
            for (const auto& [input, shape] :
                 std::views::zip(operation::of(array).inputs(), backend::operands_of(array))) {
                auto operand =
                    recorder.scratch(input.dtype(), std::ranges::to<backend::extents>(shape.extents()));
                if (!operand) {
                    return std::unexpected(std::move(operand).error());
                }
                operands.push_back(std::move(*operand));
            }

            return recorder.scratch(array.dtype(), std::ranges::to<backend::extents>(array.shape().extents()))
                .transform([&](backend::tensor result) -> problem {
                    return {.array = array, .operands = std::move(operands), .result = std::move(result)};
                });
        }

        auto fill_with_whole_numbers(session& session, const problem& given, std::uint32_t seed)
            -> std::expected<void, rei::error> {
            auto random = std::mt19937{seed};
            auto recording = session.record();
            auto& recorder = recording.recorder();
            for (const auto& operand : given.operands) {
                const auto is_unsigned = operand.dtype == ml::dtype::uint8;
                const auto values = is_unsigned ? std::array<std::int8_t, 4>{1, 2, 3, 4}
                                                : std::array<std::int8_t, 4>{-2, -1, 1, 2};
                auto numbers = std::vector<std::byte>(backend::elements(operand.extents));
                auto drawn = random();
                for (auto i = 0uz; i < numbers.size(); i++) {
                    numbers[i] = static_cast<std::byte>(values[drawn % values.size()]);
                    drawn = (i + 1) % numbers_of_a_draw == 0 ? random() : drawn / values.size();
                }

                const auto held =
                    recorder.scratch(is_unsigned ? ml::dtype::uint8 : ml::dtype::int8, operand.extents);
                if (!held) {
                    return std::unexpected(held.error());
                }
                recording.commands().upload(vk::buffer_of(held->storage.memory), numbers);
                if (auto converted = backend::convert(recorder, *held, operand); !converted) {
                    return converted;
                }
            }

            return run(session, std::move(recording));
        }

        auto record(backend::recorder& recorder, const problem& given, const backend::choice& choice)
            -> backend::recorded {
            const auto operands =
                std::views::zip(given.operands, operation::of(given.array).inputs()) |
                std::views::transform([](const auto& pair) -> backend::tensor {
                    auto spread = std::get<0>(pair);
                    auto& strides = spread.storage.strides;
                    spread.extents = std::ranges::to<backend::extents>(std::get<1>(pair).shape().extents());
                    strides.insert(strides.begin(), spread.extents.size() - strides.size(), 0);

                    return spread;
                }) |
                std::ranges::to<std::vector>();
            recorder.wait_for_writes();

            return with_node(given.array, [&](const auto& node) -> backend::recorded {
                return backend::record(recorder, node, choice, operands, given.result);
            });
        }

        auto bytes_of(session& session, const problem& given, const backend::choice& choice)
            -> std::expected<std::vector<std::byte>, rei::error> {
            const auto& result = given.result;
            const auto size = backend::elements(result.extents) * ml::bits(result.dtype) / 8;
            const auto target = gpu::vk::buffer::make(session.device.native(),
                                                      {
                                                          .size = size,
                                                          .usage = gpu::vk::buffer_usage::transfer_dst,
                                                          .host = gpu::vk::host_access::read_write,
                                                          .name = "tuned result",
                                                      });
            if (!target) {
                return std::unexpected(target.error());
            }

            auto recording = session.record();
            auto& recorder = recording.recorder();
            auto recorded = backend::clear(recorder, result).and_then([&] -> backend::recorded {
                return record(recorder, given, choice);
            });
            if (!recorded) {
                return std::unexpected(std::move(recorded).error());
            }
            recording.commands().copy(vk::buffer_of(result.storage.memory), *target, {.size = size});

            auto bytes = std::vector<std::byte>(size);
            return run(session, std::move(recording))
                .and_then([&] -> std::expected<void, rei::error> { return target->read(bytes); })
                .transform([&] -> std::vector<std::byte> { return std::move(bytes); });
        }

        auto race(session& session, const problem& given, std::span<const contender> contenders,
                  std::size_t rounds) -> std::expected<std::vector<timings>, rei::error> {
            const auto count = rounds * contenders.size();
            auto timer = gpu::vk::timer::make(
                session.device.native(), {.marks = static_cast<std::uint32_t>(2 * count), .name = "tune"});
            if (!timer) {
                return std::unexpected(std::move(timer).error());
            }
            const auto mark = [&](std::size_t index) -> std::expected<gpu::vk::ticket, rei::error> {
                const auto& queue = session.device.queue();
                auto commands = queue.record("mark");
                commands.mark(*timer, static_cast<std::uint32_t>(index));

                return queue.submit(std::move(commands));
            };

            auto times = std::vector<timings>(rounds, timings(contenders.size()));
            auto waiting = std::deque<submission>{};
            for (auto i = 0uz; i < count; i++) {
                const auto& each = contenders[i % contenders.size()];
                const auto begun = clock::now();
                auto recording = session.record();
                for (auto j = 0U; j < each.repeats; j++) {
                    if (auto recorded = record(recording.recorder(), given, each.candidate.choice);
                        !recorded) {
                        return std::unexpected(std::move(recorded).error());
                    }
                }
                times[i / contenders.size()][i % contenders.size()].on_the_host =
                    duration{clock::now() - begun} / each.repeats;

                const auto finished =
                    mark(2 * i)
                        .and_then([&](gpu::vk::ticket) -> std::expected<submission, rei::error> {
                            return submit(session, std::move(recording));
                        })
                        .and_then([&](const submission& submitted) -> std::expected<submission, rei::error> {
                            return mark((2 * i) + 1).transform([&](gpu::vk::ticket ticket) -> submission {
                                return {.ticket = ticket, .number = submitted.number};
                            });
                        });
                if (!finished) {
                    return std::unexpected(finished.error());
                }
                waiting.push_back(*finished);
                while (waiting.size() > (i + 1 < count ? most_waiting : 0)) {
                    if (auto waited = wait(session, waiting.front()); !waited) {
                        return std::unexpected(std::move(waited).error());
                    }
                    waiting.pop_front();
                }
            }

            return timer->read().transform(
                [&](const std::vector<std::chrono::nanoseconds>& marks) -> std::vector<timings> {
                    for (auto i = 0uz; i < count; i++) {
                        const auto index = i % contenders.size();
                        times[i / contenders.size()][index].on_the_card =
                            duration{marks[(2 * i) + 1] - marks[2 * i]} / contenders[index].repeats;
                    }

                    return std::move(times);
                });
        }

        auto agree(session& session, const problem& given, std::uint32_t seed,
                   const backend::candidate& trusted, const backend::candidate& other)
            -> std::expected<bool, rei::error> {
            if (auto filled = fill_with_whole_numbers(session, given, seed); !filled) {
                return std::unexpected(std::move(filled).error());
            }
            const auto expected = bytes_of(session, given, trusted.choice);
            if (!expected) {
                return std::unexpected(expected.error());
            }

            return bytes_of(session, given, other.choice)
                .transform([&](const std::vector<std::byte>& found) -> bool {
                    return trusted.is_exact && other.is_exact ? found == *expected
                                                              : are_the_same_whole_numbers(found, *expected);
                });
        }

        auto check(session& session, const ml::array& array, const std::string& name,
                   std::vector<backend::candidate> candidates, ml::vk::tuning_report& report)
            -> std::expected<std::vector<contender>, rei::error> {
            const auto given = problem_of(session, array);
            if (!given) {
                return std::unexpected(given.error());
            }
            const auto built_in = std::array{contender{.candidate = candidates.front()}};
            const auto runs = race(session, *given, built_in, trials);
            if (!runs) {
                return std::unexpected(runs.error());
            }
            const auto quickest =
                std::ranges::min(*runs | std::views::join, {}, &timing::on_the_card).on_the_card;
            if (quickest > session.rules.longest_beside_plain) {
                const auto plain = std::ranges::remove_if(candidates | std::views::drop(1), is_plain);
                candidates.erase(plain.begin(), plain.end());
            }

            const auto plain = std::ranges::find_if(candidates, is_plain);
            const auto& trusted = plain == candidates.end() ? candidates.front() : *plain;
            auto right = std::vector<contender>{};
            for (auto i = 0U; i < candidates.size(); i++) {
                const auto& each = candidates[i];
                const auto is_right = agree(session, *given, i, trusted, each);
                if (!is_right && i > 0 && does_not_fit(is_right.error())) {
                    report.not_reached.push_back(std::format(
                        "{} by {}: {}", name, describe(session, array, each), is_right.error().detail()));
                } else if (!is_right) {
                    return std::unexpected(is_right.error());
                } else if (!*is_right) {
                    report.wrong.push_back(std::format("{} by {}: other numbers than by {}", name,
                                                       describe(session, array, each),
                                                       describe(session, array, trusted)));
                } else {
                    right.push_back({.candidate = each, .is_built_in = i == 0});
                }
            }

            return right;
        }

        auto measure(session& session, match& match, duration to_settle) -> std::expected<void, rei::error> {
            const auto given = problem_of(session, match.array);
            if (!given) {
                return std::unexpected(given.error());
            }

            auto& contenders = match.contenders;
            for (auto i = 0U; i < trials; i++) {
                const auto trial = race(session, *given, contenders, 1);
                if (!trial) {
                    return std::unexpected(trial.error());
                }
                for (const auto& [each, time] : std::views::zip(contenders, trial->front())) {
                    const auto slower = std::max(time.on_the_host, time.on_the_card);
                    each.repeats = static_cast<std::uint32_t>(std::max(wanted_run / slower, 1.0));
                    each.time_of_one = time.on_the_card;
                    each.time_of_a_run = slower * each.repeats;
                }
            }

            const auto fastest = std::ranges::min(contenders, {}, &contender::time_of_one).time_of_one;
            const auto slow = std::ranges::remove_if(
                contenders | std::views::drop(1),
                [&](duration time) -> bool { return time > most_times_slower * fastest; },
                &contender::time_of_one);
            contenders.erase(slow.begin(), slow.end());

            const auto time_of_a_round = std::ranges::fold_left(
                contenders | std::views::transform(&contender::time_of_a_run), duration{}, std::plus{});
            const auto unsettled = static_cast<std::size_t>(std::ceil(to_settle / time_of_a_round));

            return race(session, *given, contenders, unsettled + measured_rounds)
                .transform([&](const std::vector<timings>& rounds) -> void {
                    match.rounds = rounds | std::views::drop(unsettled) |
                                   std::views::transform([](const timings& round) -> std::vector<double> {
                                       return round | std::views::transform([](const timing& time) -> double {
                                                  return time.on_the_card.count();
                                              }) |
                                              std::ranges::to<std::vector>();
                                   }) |
                                   std::ranges::to<std::vector>();
                });
        }

        auto leave_out(const ml::array& array, const std::string& name, const rei::error& error,
                       ml::vk::tuning_report& report) -> std::expected<void, rei::error> {
            const auto is_too_large = does_not_fit(error);
            if (!is_too_large && error.code() != std::errc::timed_out) {
                return std::unexpected(ml::detail::error_of(array, error));
            }

            report.not_reached.push_back(is_too_large ? std::format("{}: {}", name, error.detail()) : name);
            return {};
        }

        auto comparable(const session& session, const ml::array& array, const std::string& name,
                        std::vector<backend::candidate> candidates, ml::vk::tuning_report& report)
            -> std::vector<backend::candidate> {
            const auto is_tunable = can_be_compared(array, candidates.front());
            std::erase_if(candidates, [&](const backend::candidate& each) -> bool {
                const auto is_left_out = !can_be_compared(array, each);
                if (is_left_out) {
                    report.not_reached.push_back(std::format("{} by {}: its sums are too long to be compared",
                                                             name, describe(session, array, each)));
                }

                return is_left_out;
            });

            return is_tunable ? std::move(candidates) : std::vector<backend::candidate>{};
        }

        auto matches_in(session& session, std::span<const ml::array> arrays,
                        const vk::candidate_source& candidates_of, ml::vk::tuning_report& report)
            -> std::expected<std::vector<match>, rei::error> {
            auto known = std::unordered_set<std::string>{};
            auto matches = std::vector<match>{};
            for (const auto& array : ml::detail::reachable(arrays)) {
                if (array.evaluated()) {
                    continue;
                }

                auto candidates = candidates_of(session.device.facts(), array);
                if (candidates.size() < 2) {
                    continue;
                }
                const auto name = backend::operation_of(array);
                if (!known.insert(name).second) {
                    continue;
                }
                candidates = comparable(session, array, name, std::move(candidates), report);
                if (candidates.size() < 2) {
                    continue;
                }
                if (session.is_over(share_of_the_checks)) {
                    report.not_reached.push_back(name);
                    continue;
                }

                auto contenders = check(session, array, name, std::move(candidates), report);
                if (!contenders) {
                    if (auto left_out = leave_out(array, name, contenders.error(), report); !left_out) {
                        return std::unexpected(std::move(left_out).error());
                    }
                } else if (!contenders->empty()) {
                    matches.push_back({.array = array, .name = name, .contenders = std::move(*contenders)});
                }
            }

            return matches;
        }

        auto measure_or_leave_out(session& session, match& match, duration to_settle,
                                  ml::vk::tuning_report& report) -> std::expected<void, rei::error> {
            return measure(session, match, to_settle)
                .or_else([&](const rei::error& error) -> std::expected<void, rei::error> {
                    return leave_out(match.array, match.name, error, report);
                });
        }

        auto judge(const session& session, const match& match, ml::vk::tuning_report& report)
            -> std::expected<void, rei::error> {
            const auto [chosen, built_in_time, chosen_time] =
                vk::verdict_on(match.rounds, session.rules.margin);
            const auto& best = match.contenders[chosen].candidate;
            auto entry = vk::entry_of(match.array, best);
            if (!entry) {
                return std::unexpected(std::move(entry).error());
            }
            report.tuning.operations.push_back(std::move(*entry));

            if (const auto& first = match.contenders.front(); first.is_built_in) {
                report.rows.push_back({
                    .operation = match.name,
                    .built_in = describe(session, match.array, first.candidate),
                    .chosen = describe(session, match.array, best),
                    .built_in_time = std::chrono::round<std::chrono::nanoseconds>(duration{built_in_time}),
                    .chosen_time = std::chrono::round<std::chrono::nanoseconds>(duration{chosen_time}),
                });
            }

            return {};
        }
    } // namespace

    auto verdict_on(std::span<const std::vector<double>> rounds, double margin) -> vk::verdict {
        const auto median = [&](const auto& number_in) -> double {
            auto numbers = rounds | std::views::transform(number_in) | std::ranges::to<std::vector>();
            const auto middle = numbers.begin() + static_cast<std::ptrdiff_t>(numbers.size() / 2);
            std::ranges::nth_element(numbers, middle);

            return *middle;
        };
        const auto built_in_time =
            median([](const std::vector<double>& round) -> double { return round.front(); });

        auto best = vk::verdict{
            .chosen = 0,
            .built_in_time = built_in_time,
            .chosen_time = built_in_time,
        };
        auto lowest = 1 - margin;
        for (auto i = 1uz; i < rounds.front().size(); i++) {
            const auto ratio =
                median([&](const std::vector<double>& round) -> double { return round[i] / round.front(); });
            if (ratio < lowest) {
                best.chosen = i;
                best.chosen_time = built_in_time * ratio;
                lowest = ratio;
            }
        }

        return best;
    }

    auto tune(const gpu::vk::device& device, std::span<const ml::array> arrays,
              const ml::vk::tune_options& options, const vk::candidate_source& candidates,
              const vk::tuning_rules& rules) -> std::expected<ml::vk::tuning_report, rei::error> {
        const auto begun = clock::now();
        if (const auto failed = ml::detail::first_failed(arrays)) {
            return std::unexpected(*failed->error());
        }

        auto made = vk::device::make(device, {});
        if (!made) {
            return std::unexpected(std::move(made).error());
        }

        auto session = vk::session{
            .device = std::move(*made),
            .rules = rules,
            .begun = begun,
            .limit = options.limit,
        };
        auto report = ml::vk::tuning_report{};
        report.tuning.device = device.physical().name;

        auto matches = matches_in(session, arrays, candidates, report);
        if (!matches) {
            return std::unexpected(std::move(matches).error());
        }

        auto to_settle = std::min(time_to_warm_up, session.limit * share_of_the_warm_up);
        for (auto& each : *matches) {
            if (session.is_over(share_of_the_first_races)) {
                report.not_reached.push_back(each.name);
                continue;
            }

            auto measured =
                measure_or_leave_out(session, each, std::exchange(to_settle, time_to_settle), report);
            if (!measured) {
                return std::unexpected(std::move(measured).error());
            }
        }

        for (auto& each : *matches) {
            const auto winner = each.rounds.empty() ? 0 : vk::verdict_on(each.rounds, rules.margin).chosen;
            if (winner == 0) {
                continue;
            }

            each.contenders = {each.contenders.front(), each.contenders[winner]};
            each.rounds.clear();
            if (auto confirmed = measure_or_leave_out(session, each, time_to_settle, report); !confirmed) {
                return std::unexpected(std::move(confirmed).error());
            }
        }

        for (const auto& each : *matches) {
            if (each.rounds.empty()) {
                continue;
            }
            if (auto judged = judge(session, each, report); !judged) {
                return std::unexpected(std::move(judged).error());
            }
        }

        return report;
    }
} // namespace rei::ml::backend::vk

namespace rei::ml::vk {
    auto tune(const gpu::vk::device& device, std::initializer_list<ml::array> arrays,
              const vk::tune_options& options) -> std::expected<vk::tuning_report, rei::error> {
        return vk::tune(device, std::span{arrays.begin(), arrays.size()}, options);
    }

    auto tune(const gpu::vk::device& device, std::span<const ml::array> arrays,
              const vk::tune_options& options) -> std::expected<vk::tuning_report, rei::error> {
        return backend::vk::tune(
            device, arrays, options,
            [](const backend::facts& facts, const ml::array& array) -> std::vector<backend::candidate> {
                return backend::candidates(facts, array);
            },
            {});
    }
} // namespace rei::ml::vk
