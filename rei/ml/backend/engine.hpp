#pragma once

#include <algorithm>
#include <any>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/evaluation.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/pool.hpp"
#include "rei/ml/backend/waiting.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/parameters.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend {
    [[nodiscard]] auto next_engine() noexcept -> std::uint64_t;

    template <backend::runs_steps DeviceType> class engine_state {
      private:
        using memory_pool = backend::memory_pool<DeviceType>;
        using recording = DeviceType::recording;
        using ticket = DeviceType::ticket;

        struct submission {
            engine_state::ticket ticket{};
            std::uint64_t number{};
        };

        struct readback {
            backend::memory memory;
            std::uint64_t offset{};
            engine_state::submission submission;
        };

        DeviceType m_device;
        std::shared_ptr<memory_pool> m_pool;
        std::uint64_t m_number;
        bool m_fuses;
        bool m_overwrites_freed;
        std::mutex m_mutex{};
        std::vector<engine_state::submission> m_running{};
        engine_state::submission m_last{};
        std::uint64_t m_awaited_arrivals{};
        backend::waiting_thread m_waiting{};

        [[nodiscard]] auto _choose(const ml::array& array) const -> backend::chosen {
            const auto& value = ml::detail::operation::output_of(array).value;
            if (value.has_value()) {
                const auto* const stored = std::any_cast<backend::storage>(&value);
                const auto ours = stored != nullptr && stored->engine == m_number;
                if (!ours && value.type() != typeid(ml::detail::given_tensor)) {
                    return std::unexpected(ml::detail::error_of(array, ml::error_code::invalid_argument,
                                                                "another engine holds its value"));
                }

                return backend::choice{};
            }
            if (!backend::is_computed(ml::detail::operation::of(array).node())) {
                return backend::choice{};
            }

            return m_device.choose(array).transform_error(
                [&](const rei::error& error) -> rei::error { return ml::detail::error_of(array, error); });
        }

        [[nodiscard]] auto _plan_of(std::span<const ml::array> arrays) const
            -> std::expected<backend::plan, rei::error> {
            auto walk = ml::detail::walk_from(
                arrays, ml::detail::claims{m_number, m_device.limits().computes_at_once});
            if (const auto& refused = walk.refused) {
                return std::unexpected(rei::error{
                    ml::error_code::invalid_argument,
                    std::format("{} {}: another engine computes with it at this moment", refused->dtype(),
                                refused->shape()),
                    ml::detail::operation::of(*refused).location(),
                });
            }

            auto made = backend::plan_of(std::move(walk));
            for (const auto& [array, step] : std::views::zip(made.order, made.steps)) {
                const auto chosen = _choose(array);
                if (!chosen) {
                    return std::unexpected(chosen.error());
                }
                step.choice = *chosen;

                const auto* const stored =
                    std::any_cast<backend::storage>(&ml::detail::operation::output_of(array).value);
                step.held = step.held || (stored != nullptr && m_pool->is_held(stored->memory));
            }
            if (m_fuses) {
                m_device.join(made);
            }

            return made;
        }

        [[nodiscard]] auto _plan_to_run(std::span<const ml::array> arrays)
            -> std::expected<backend::plan, rei::error> {
            if constexpr (backend::makes_programs<DeviceType>) {
                auto planned = _plan_of(arrays);
                const auto read = [&](const ml::array& array) -> std::expected<ml::tensor, rei::error> {
                    return _reading(array)();
                };
                if (!planned || !m_device.make_programs(*planned, read)) {
                    return planned;
                }
            }

            return _plan_of(arrays);
        }

        [[nodiscard]] auto _newest_arrival_in(std::span<const ml::array> arrays) const
            -> std::optional<backend::arrival<engine_state::ticket>> {
            auto newest = std::optional<backend::arrival<engine_state::ticket>>{};
            for (const auto& array : arrays) {
                const auto* const stored =
                    std::any_cast<backend::storage>(&ml::detail::operation::output_of(array).value);
                const auto arrival = stored == nullptr ? std::nullopt : m_pool->arrival_of(stored->memory);
                if (arrival && arrival->number > (newest ? newest->number : m_awaited_arrivals)) {
                    newest = arrival;
                }
            }

            return newest;
        }

        auto _submit_part(engine_state::recording recording, std::span<const engine_state::ticket> after)
            -> std::expected<engine_state::submission, rei::error> {
            return m_device.submit(std::move(recording), after)
                .transform([&](const engine_state::ticket& ticket) -> engine_state::submission {
                    m_last = {.ticket = ticket, .number = m_pool->submitted()};
                    return m_last;
                });
        }

        template <typename CallType>
        auto _with_room(const CallType& call) -> std::invoke_result_t<const CallType&> {
            auto result = call();
            if (result || result.error().code() != make_error_code(DeviceType::out_of_memory)) {
                return result;
            }

            m_pool->trim();
            if (auto waited = m_device.wait(m_last.ticket); !waited) {
                return std::unexpected(std::move(waited).error());
            }

            return call();
        }

        auto _copy_out(const ml::array& array) -> std::expected<engine_state::readback, rei::error> {
            if (auto evaluated = _evaluate({&array, 1}, {}); !evaluated) {
                return std::unexpected(std::move(evaluated).error());
            }

            const auto source = backend::tensor_of(array);
            const auto& stored = source.storage;
            if (!stored.memory.bytes.empty() && backend::contiguous(source)) {
                auto awaited = m_last;
                if (stored.submission && !stored.wrapped) {
                    const auto running =
                        std::ranges::find(m_running, *stored.submission, &engine_state::submission::number);
                    awaited = running == m_running.end() ? engine_state::submission{} : *running;
                }

                return engine_state::readback{
                    .memory = stored.memory,
                    .offset = stored.offset * ml::bits(source.dtype) / 8,
                    .submission = awaited,
                };
            }

            if (auto caught = _catch_up(); !caught) {
                return std::unexpected(std::move(caught).error());
            }
            const auto size = backend::bytes_of(source.dtype, source.extents, m_device.limits().bound);
            if (!size) {
                return std::unexpected(ml::detail::error_of(array, size.error()));
            }
            auto allocated = m_device.allocate(*size, backend::use::readbacks);
            if (!allocated) {
                return std::unexpected(std::move(allocated).error());
            }

            const auto owner = std::make_shared<const typename DeviceType::allocation>(std::move(*allocated));
            auto memory = DeviceType::memory_of(*owner);
            memory.owner = owner;
            auto recording = _record("read");
            const auto copied =
                recording.copy(source, {
                                           .dtype = source.dtype,
                                           .extents = source.extents,
                                           .storage =
                                               {
                                                   .memory = memory,
                                                   .strides = backend::dense_strides(source.extents),
                                               },
                                       });
            if (!copied) {
                return std::unexpected(ml::detail::error_of(array, copied.error()));
            }

            return _submit(std::move(recording), {})
                .transform([&](const engine_state::submission& submitted) -> engine_state::readback {
                    return {.memory = std::move(memory), .submission = submitted};
                });
        }

        [[nodiscard]] auto _reading(const ml::array& array)
            -> std::function<auto()->std::expected<ml::tensor, rei::error>> {
            auto values = ml::detail::operation::hold_host_values();
            if (const auto* const host =
                    std::any_cast<ml::detail::given_tensor>(&ml::detail::operation::output_of(array).value)) {
                return [given = *host] -> std::expected<ml::tensor, rei::error> { return *given; };
            }
            values.unlock();

            auto copied = _with_room(
                [&] -> std::expected<engine_state::readback, rei::error> { return _copy_out(array); });
            return [this, copied = std::move(copied), dtype = array.dtype(),
                    shape = array.shape()] -> std::expected<ml::tensor, rei::error> {
                if (!copied) {
                    return std::unexpected(copied.error());
                }
                const auto& [memory, offset, submission] = *copied;
                if (auto waited = m_device.wait(submission.ticket); !waited) {
                    return std::unexpected(std::move(waited).error());
                }
                m_pool->finished(submission.number);

                auto made = ml::tensor::make(dtype, shape);
                if (!made) {
                    return made;
                }
                if constexpr (backend::moves_bytes<DeviceType>) {
                    if (auto read = DeviceType::read(memory, offset, made->bytes()); !read) {
                        return std::unexpected(std::move(read).error());
                    }
                } else {
                    std::ranges::copy(memory.bytes.subspan(offset, made->bytes().size()),
                                      made->bytes().begin());
                }

                return made;
            };
        }

        [[nodiscard]] auto _reading_in_turn(const ml::array& array)
            -> std::function<auto()->std::expected<ml::tensor, rei::error>> {
            const auto lock = std::scoped_lock{m_mutex};
            return _reading(array);
        }

      protected:
        [[nodiscard]] auto _pool() const noexcept -> memory_pool& { return *m_pool; }
        [[nodiscard]] auto _number() const noexcept -> std::uint64_t { return m_number; }
        [[nodiscard]] auto _last() const noexcept -> const engine_state::ticket& { return m_last.ticket; }

        template <typename CallType>
        auto _exclusively(const CallType& call) -> std::invoke_result_t<const CallType&> {
            const auto lock = std::scoped_lock{m_mutex};
            return _with_room(call);
        }

        [[nodiscard]] auto _record(std::string_view name) -> engine_state::recording {
            return m_device.record(name, m_pool->lender());
        }

        auto _catch_up() -> std::expected<void, rei::error> {
            while (m_running.size() >= m_device.limits().under_way) {
                if (auto waited = m_device.wait(m_running.front().ticket); !waited) {
                    return waited;
                }

                m_pool->finished(m_running.front().number);
                m_running.erase(m_running.begin());
            }

            return {};
        }

        auto _submit(engine_state::recording recording, std::span<const engine_state::ticket> after)
            -> std::expected<engine_state::submission, rei::error> {
            auto submitted = _submit_part(std::move(recording), after);
            if (submitted) {
                m_running.push_back(*submitted);
            }

            return submitted;
        }

        auto _evaluate(std::span<const ml::array> arrays, std::span<const engine_state::ticket> after)
            -> std::expected<engine_state::ticket, rei::error> {
            if (const auto failed = ml::detail::first_failed(arrays)) {
                return std::unexpected(*failed->error());
            }

            auto planned = _plan_to_run(arrays);
            if (!planned) {
                return std::unexpected(std::move(planned).error());
            }

            auto waits = std::ranges::to<std::vector>(after);
            const auto newest = _newest_arrival_in(planned->order);
            if (newest) {
                waits.push_back(newest->ticket);
            }
            if (waits.empty() && std::ranges::all_of(planned->order, &ml::array::evaluated)) {
                return m_last.ticket;
            }
            if (auto caught = _catch_up(); !caught) {
                return std::unexpected(std::move(caught).error());
            }

            auto memory = backend::plan_memory(*planned, m_device.limits());
            if (!memory) {
                return std::unexpected(std::move(memory).error());
            }
            m_pool->next_evaluation();
            auto workspace = m_pool->workspace(memory->workspace);
            if (!workspace) {
                return std::unexpected(std::move(workspace).error());
            }

            const auto before = m_last.number;
            auto evaluating = backend::evaluation<DeviceType>{
                m_device,
                *m_pool,
                m_number,
                m_overwrites_freed,
                *planned,
                std::move(*memory),
                std::move(*workspace),
            };
            const auto submitted = evaluating
                                       .record([&](engine_state::recording part)
                                                   -> std::expected<engine_state::submission, rei::error> {
                                           return _submit_part(std::move(part), std::exchange(waits, {}));
                                       })
                                       .and_then([&](engine_state::recording recording)
                                                     -> std::expected<engine_state::submission, rei::error> {
                                           return _submit(std::move(recording), waits);
                                       });
            if (!submitted) {
                if (m_last.number != before) {
                    m_running.push_back(m_last);
                }

                return std::unexpected(submitted.error());
            }

            m_awaited_arrivals = newest ? newest->number : m_awaited_arrivals;
            evaluating.settle(submitted->number);
            planned->claims.reset();
            while (!planned->order.empty()) {
                planned->order.pop_back();
            }

            return submitted->ticket;
        }

      public:
        template <typename OptionsType>
        engine_state(DeviceType device, const OptionsType& options)
            : m_device(std::move(device)),
              m_pool(std::make_shared<memory_pool>(m_device, options.memory_limit)),
              m_number(backend::next_engine()), m_fuses(options.fuse),
              m_overwrites_freed(options.overwrite_freed) {}

        [[nodiscard]] auto device() const noexcept -> const DeviceType& { return m_device; }

        auto evaluate(std::span<const ml::array> arrays, std::span<const engine_state::ticket> after)
            -> std::expected<engine_state::ticket, rei::error> {
            return _exclusively(
                [&] -> std::expected<engine_state::ticket, rei::error> { return _evaluate(arrays, after); });
        }

        [[nodiscard]] auto wait(const engine_state::ticket& ticket) const -> std::expected<void, rei::error> {
            return m_device.wait(ticket);
        }

        auto wait(const engine_state::ticket& ticket, ml::wait_handler then) -> void {
            m_waiting.add([this, ticket,
                           then = std::move(then)](const std::expected<void, rei::error>& started) -> void {
                then(started.and_then(
                    [&] -> std::expected<void, rei::error> { return m_device.wait(ticket); }));
            });
        }

        [[nodiscard]] auto done(const engine_state::ticket& ticket) const noexcept -> bool {
            return m_device.done(ticket);
        }

        [[nodiscard]] auto read(const ml::array& array) -> std::expected<ml::tensor, rei::error> {
            return _reading_in_turn(array)();
        }

        [[nodiscard]] auto read(const ml::parameters& parameters) -> std::expected<ml::model, rei::error> {
            const auto entries = parameters.entries();
            const auto array_of = [](const ml::parameters::entry& entry) -> ml::array {
                return entry.array.get();
            };
            const auto arrays = entries | std::views::transform(array_of) | std::ranges::to<std::vector>();
            if (auto evaluated = evaluate(arrays, {}); !evaluated) {
                return std::unexpected(std::move(evaluated).error());
            }

            auto made = ml::model{};
            for (const auto& [name, array, kind] : entries) {
                auto added =
                    read(array.get()).and_then([&](ml::tensor tensor) -> std::expected<void, rei::error> {
                        return made.add(name, std::move(tensor));
                    });
                if (!added) {
                    return std::unexpected(std::move(added).error());
                }
            }

            return made;
        }

        auto read(const ml::array& array, ml::read_handler then) -> void {
            m_waiting.add([value = _reading_in_turn(array),
                           then = std::move(then)](const std::expected<void, rei::error>& started) -> void {
                then(started.and_then(value));
            });
        }

        [[nodiscard]] auto wrap(ml::array made, backend::memory memory, std::uint64_t offset) const
            -> ml::array {
            const auto refuse = [&](const std::string& reason) -> ml::array {
                return ml::detail::operation::failed(
                    ml::detail::error_of(made, ml::error_code::invalid_argument, reason));
            };
            const auto width = std::uint64_t{ml::bits(made.dtype())} / 8;
            const auto size =
                backend::bytes_of(made.dtype(), made.shape().extents(), m_device.limits().bound);

            if (!size) {
                return ml::detail::operation::failed(ml::detail::error_of(made, size.error()));
            }
            if (offset % width != 0) {
                return refuse(std::format("the offset {} is no multiple of {} bytes", offset, width));
            }
            if (offset > memory.size || *size > memory.size - offset) {
                return refuse(std::format("{} bytes at offset {} go past the end of the buffer at {}", *size,
                                          offset, memory.size));
            }

            ml::detail::operation::output_of(made).value = backend::storage{
                .engine = m_number,
                .memory = std::move(memory),
                .wrapped = true,
                .offset = offset / width,
                .strides = backend::dense_strides(made.shape().extents()),
            };

            return made;
        }

        [[nodiscard]] auto path(const ml::array& array) -> std::optional<ml::path> {
            if (array.error()) {
                return std::nullopt;
            }

            const auto lock = std::scoped_lock{m_mutex};
            const auto values = ml::detail::operation::hold_host_values();
            const auto& value = ml::detail::operation::output_of(array).value;
            if (const auto* const stored = std::any_cast<backend::storage>(&value)) {
                return stored->path;
            }

            return _choose(array).value_or(backend::choice{}).path;
        }

        [[nodiscard]] auto explain(std::span<const ml::array> arrays)
            -> std::expected<std::vector<ml::engine_step>, rei::error> {
            if (const auto failed = ml::detail::first_failed(arrays)) {
                return std::unexpected(*failed->error());
            }

            const auto lock = std::scoped_lock{m_mutex};
            return _plan_of(arrays).transform(&backend::explained);
        }

        [[nodiscard]] auto memory() const -> ml::engine_memory { return m_pool->memory(); }
        auto trim() -> void { m_pool->trim(); }
    };
} // namespace rei::ml::backend
