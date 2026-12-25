#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/format.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/chain.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/pool.hpp"
#include "rei/ml/backend/vk/device.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/support.hpp"

namespace rei::ml::vk {
    namespace {
        namespace nodes = ml::detail::nodes;
        using ml::detail::operation;

        constexpr auto dispatches_of_the_first_part = 8uz;
        constexpr auto no_number = std::uint64_t{0x7FFF7FFF7FFF7FFF};

        constinit auto next_engine = std::atomic<std::uint64_t>{1};

        struct texel {
            ml::dtype dtype;
            std::uint64_t channels;
            std::array<gpu::vk::format, 3> formats;
        };

        struct picture {
            ml::dtype dtype;
            ml::shape shape;
        };

        auto picture_of(const gpu::vk::image& image) -> std::expected<picture, rei::error> {
            using enum gpu::vk::format;
            using enum ml::dtype;
            static constexpr auto texels = std::to_array<texel>({
                {.dtype = uint8, .channels = 1, .formats = {r8_unorm, r8_uint, r8_srgb}},
                {.dtype = uint8, .channels = 2, .formats = {r8g8_unorm, r8g8_uint, r8g8_srgb}},
                {.dtype = uint8, .channels = 3, .formats = {r8g8b8_unorm, r8g8b8_uint, r8g8b8_srgb}},
                {.dtype = uint8, .channels = 3, .formats = {b8g8r8_unorm, b8g8r8_uint, b8g8r8_srgb}},
                {.dtype = uint8, .channels = 4, .formats = {r8g8b8a8_unorm, r8g8b8a8_uint, r8g8b8a8_srgb}},
                {.dtype = uint8, .channels = 4, .formats = {b8g8r8a8_unorm, b8g8r8a8_uint, b8g8r8a8_srgb}},
                {.dtype = uint16, .channels = 1, .formats = {r16_unorm, r16_uint}},
                {.dtype = uint16, .channels = 2, .formats = {r16g16_unorm, r16g16_uint}},
                {.dtype = uint16, .channels = 3, .formats = {r16g16b16_unorm, r16g16b16_uint}},
                {.dtype = uint16, .channels = 4, .formats = {r16g16b16a16_unorm, r16g16b16a16_uint}},
                {.dtype = float16, .channels = 1, .formats = {r16_sfloat}},
                {.dtype = float16, .channels = 2, .formats = {r16g16_sfloat}},
                {.dtype = float16, .channels = 3, .formats = {r16g16b16_sfloat}},
                {.dtype = float16, .channels = 4, .formats = {r16g16b16a16_sfloat}},
                {.dtype = float32, .channels = 1, .formats = {r32_sfloat}},
                {.dtype = float32, .channels = 2, .formats = {r32g32_sfloat}},
                {.dtype = float32, .channels = 3, .formats = {r32g32b32_sfloat}},
                {.dtype = float32, .channels = 4, .formats = {r32g32b32a32_sfloat}},
            });

            const auto extent = image.extent();
            for (const auto& [dtype, channels, formats] : texels) {
                if (std::ranges::contains(formats, image.format()) && extent.depth == 1 &&
                    image.array_layers() == 1) {
                    return picture{.dtype = dtype, .shape = {extent.height, extent.width, channels}};
                }
            }

            return std::unexpected(rei::error{
                ml::error_code::invalid_argument,
                "the image needs one layer, and 1 to 4 channels of uint8, uint16, float16 or float32",
            });
        }

        template <backend::runs_steps DeviceType> class evaluation {
          private:
            using recording = DeviceType::recording;

            DeviceType& m_device;
            backend::memory_pool<DeviceType>& m_pool;
            std::uint64_t m_engine;
            bool m_overwrites_freed;
            const backend::plan& m_plan;
            backend::memory_plan m_memory;
            std::vector<backend::memory> m_workspace;
            std::uint32_t m_pass{};
            bool m_writes_over_given{false};
            evaluation::recording m_recording;

            auto _write_numbers() -> backend::recorded {
                auto& numbers = m_memory.numbers;
                if (m_overwrites_freed &&
                    std::ranges::any_of(m_memory.regions, [](const backend::region& region) -> bool {
                        return region.freed_after.has_value();
                    })) {
                    numbers.push_back(no_number);
                }
                if (numbers.empty()) {
                    return {};
                }

                return m_pool.lend(std::as_bytes(std::span{numbers}))
                    .transform([&](backend::memory memory) -> void {
                        m_memory.regions[backend::region_of_numbers].memory = std::move(memory);
                    });
            }

            auto _upload() -> backend::recorded {
                for (const auto& [array, place] : std::views::zip(m_plan.order, m_memory.places)) {
                    auto* const tensor = std::any_cast<ml::tensor>(&operation::output_of(array).value);
                    if (tensor == nullptr || !place) {
                        continue;
                    }

                    auto& region = m_memory.regions[place->region];
                    auto memory = _memory_with(*tensor, region.size);
                    if (!memory) {
                        return std::unexpected(ml::detail::error_of(array, memory.error()));
                    }
                    region.memory = std::move(*memory);
                }

                return {};
            }

            auto _memory_with(ml::tensor& tensor, std::uint64_t size)
                -> std::expected<backend::memory, rei::error> {
                const auto bytes = tensor.bytes();
                if (m_device.limits().computes_at_once) {
                    return backend::memory{
                        .handle = reinterpret_cast<std::uintptr_t>(bytes.data()),
                        .size = bytes.size(),
                        .bytes = bytes,
                    };
                }

                if constexpr (backend::records_uploads<evaluation::recording>) {
                    return m_pool.lend(size).transform([&](backend::memory memory) -> backend::memory {
                        m_recording.upload(memory, bytes);
                        return memory;
                    });
                } else {
                    return m_pool.lend(std::span<const std::byte>{bytes});
                }
            }

            auto _compute(std::size_t index) -> backend::recorded {
                const auto& step = m_plan.steps[index];
                const auto reads = _tensors(step.reads);
                m_recording.ready(reads);

                const auto made = std::views::iota(index, index + step.results);
                for (const auto result : made) {
                    auto& region = m_memory.regions[m_memory.places[result]->region];
                    m_writes_over_given = m_writes_over_given || region.given;
                    if (auto lent = _lend(region); !lent) {
                        return lent;
                    }
                }
                const auto results = _tensors(made);
                if (step.tail) {
                    return _compute_with_tail(step, results);
                }

                const auto& source = operation::of(m_plan.order[index]).node();
                return std::visit(
                    [&]<typename NodeType>(const NodeType&) -> backend::recorded {
                        if constexpr (backend::view_node<NodeType>) {
                            auto copy = results.front();
                            copy.extents = reads.front().extents;
                            copy.storage.strides = backend::dense_strides(copy.extents);

                            return m_recording.copy(reads.front(), copy);
                        } else if constexpr (backend::value_node<NodeType>) {
                            return std::unexpected(
                                rei::error{ml::error_code::invalid_argument, "it has no value"});
                        } else {
                            return m_recording.compute({
                                .node = source,
                                .choice = step.choice,
                                .reads = reads,
                                .results = results,
                                .chain =
                                    step.chain ? std::span{*step.chain} : std::span<const backend::link>{},
                            });
                        }
                    },
                    source);
            }

            auto _compute_with_tail(const backend::step& step, std::span<const backend::tensor> results)
                -> backend::recorded {
                const auto& [replaced, factor, addend, function] = *step.tail;
                const auto& source = operation::of(replaced.front());
                const auto tensor_of = [&](const ml::array& array) -> backend::tensor {
                    return _tensor(m_plan.index_of(array));
                };
                const auto inputs =
                    source.inputs() | std::views::transform(tensor_of) | std::ranges::to<std::vector>();

                return m_recording.compute({
                    .node = source.node(),
                    .choice = step.choice,
                    .reads = inputs,
                    .results = results,
                    .tail =
                        backend::tail{
                            .factor = factor.transform(tensor_of),
                            .addend = addend.transform(tensor_of),
                            .function = function,
                        },
                });
            }

            auto _hole_of(std::uint64_t bytes) -> std::optional<backend::lent_memory> {
                if (bytes < backend::smallest_planned) {
                    return std::nullopt;
                }

                const auto block = m_pool.block();
                const auto claim = backend::claim{
                    .size = backend::rounded_up(bytes, backend::memory_unit),
                    .first = m_pass,
                    .last = m_pass,
                };
                const auto begin = backend::lowest_free(m_memory.taken, claim, block);
                if (begin + claim.size > m_memory.workspace) {
                    return std::nullopt;
                }
                backend::take(m_memory.taken, {.begin = begin, .claim = claim});

                return backend::lent_memory{.memory = m_workspace[begin / block], .begin = begin % block};
            }

            auto _lender() -> backend::lender {
                auto lender = m_pool.lender();
                lender.lend = [this, from_the_pool = std::move(lender.lend)](
                                  std::uint64_t bytes) -> std::expected<backend::lent_memory, rei::error> {
                    if (auto hole = _hole_of(bytes)) {
                        return std::move(*hole);
                    }

                    return from_the_pool(bytes);
                };

                return lender;
            }

            auto _lend(backend::region& region) -> backend::recorded {
                if (region.memory.owner) {
                    return {};
                }
                if (region.planned_at) {
                    region.memory = m_workspace[*region.planned_at / m_pool.block()];
                    return {};
                }

                return m_pool.lend(region.size).transform([&](backend::memory memory) -> void {
                    region.memory = std::move(memory);
                });
            }

            template <typename RangeType>
            auto _free_after(std::size_t index, const RangeType& touched) -> backend::recorded {
                for (const auto each : touched) {
                    auto& region = m_memory.regions[m_memory.places[each]->region];
                    if (region.freed_after != index) {
                        continue;
                    }

                    const auto memory = std::exchange(region.memory, {});
                    if (memory.owner && m_overwrites_freed) {
                        m_writes_over_given = m_writes_over_given || region.given;
                        const auto place = region.planned_at.value_or(0) % m_pool.block();
                        if (auto written = _overwrite(memory, place, region.size); !written) {
                            return written;
                        }
                    }
                }

                return {};
            }

            auto _overwrite(const backend::memory& memory, std::uint64_t begin, std::uint64_t size)
                -> backend::recorded {
                const auto& numbers = m_memory.regions[backend::region_of_numbers].memory;
                const auto words = backend::extents{size / 4};
                const auto pattern = backend::tensor{
                    .dtype = ml::dtype::uint32,
                    .extents = words,
                    .storage =
                        {
                            .memory = numbers,
                            .offset = (m_memory.numbers.size() - 1) * 2,
                            .strides = {0},
                        },
                };
                const auto freed = backend::tensor{
                    .dtype = ml::dtype::uint32,
                    .extents = words,
                    .storage = {.memory = memory, .offset = begin / 4, .strides = {1}},
                };

                return m_recording.copy(pattern, freed);
            }

            [[nodiscard]] auto _tensor(std::size_t index) const -> backend::tensor {
                const auto& array = m_plan.order[index];
                const auto& [region, offset, strides] = *m_memory.places[index];
                const auto& [size, memory, given, wrapped, planned_at, freed_after] =
                    m_memory.regions[region];
                const auto begin = planned_at.value_or(0) % m_pool.block() * 8 / ml::bits(array.dtype());
                const auto borrowed =
                    std::shared_ptr<const void>{std::shared_ptr<const void>{}, memory.owner.get()};

                return {
                    .dtype = array.dtype(),
                    .extents = std::ranges::to<backend::extents>(array.shape().extents()),
                    .storage =
                        {
                            .engine = m_engine,
                            .memory =
                                {
                                    .owner = borrowed,
                                    .handle = memory.handle,
                                    .size = memory.size,
                                    .bytes = memory.bytes,
                                },
                            .wrapped = wrapped,
                            .offset = begin + offset,
                            .strides = strides,
                        },
                };
            }

            template <typename RangeType>
            [[nodiscard]] auto _tensors(const RangeType& indexes) const -> std::vector<backend::tensor> {
                return indexes | std::views::transform([&](std::size_t index) -> backend::tensor {
                           return _tensor(index);
                       }) |
                       std::ranges::to<std::vector>();
            }

          public:
            evaluation(DeviceType& device, backend::memory_pool<DeviceType>& pool, std::uint64_t engine,
                       bool overwrites_freed, const backend::plan& plan, backend::memory_plan memory,
                       std::vector<backend::memory> workspace)
                : m_device(device), m_pool(pool), m_engine(engine), m_overwrites_freed(overwrites_freed),
                  m_plan(plan), m_memory(std::move(memory)), m_workspace(std::move(workspace)),
                  m_recording(device.record("evaluate", _lender())) {}

            template <typename SubmitType>
            auto record(const SubmitType& submit) -> std::expected<evaluation::recording, rei::error> {
                if (auto written = _write_numbers(); !written) {
                    return std::unexpected(std::move(written).error());
                }
                if (auto uploaded = _upload(); !uploaded) {
                    return std::unexpected(std::move(uploaded).error());
                }

                auto most = dispatches_of_the_first_part;
                for (const auto& [index, pass] : std::views::zip(m_memory.computed, m_memory.passes)) {
                    if (!m_writes_over_given && m_recording.dispatches() >= most) {
                        auto part = std::exchange(m_recording, m_device.record("evaluate", _lender()));
                        if (auto submitted = submit(std::move(part)); !submitted) {
                            return std::unexpected(std::move(submitted).error());
                        }
                        most *= 2;
                    }

                    const auto& step = m_plan.steps[index];
                    m_pass = pass;
                    const auto done =
                        _compute(index)
                            .and_then([&] -> backend::recorded { return _free_after(index, step.reads); })
                            .and_then([&] -> backend::recorded {
                                return _free_after(index, std::views::iota(index, index + step.results));
                            });
                    if (!done) {
                        return std::unexpected(ml::detail::error_of(m_plan.order[index], done.error()));
                    }
                }

                return std::move(m_recording);
            }

            auto settle() const -> void {
                const auto leaves_tensors = m_device.limits().computes_at_once;
                for (auto index = 0uz; index < m_plan.order.size(); index++) {
                    const auto& array = m_plan.order[index];
                    const auto& value = operation::output_of(array).value;
                    if (!m_plan.steps[index].held || !m_memory.places[index] ||
                        value.type() == typeid(backend::storage) ||
                        (leaves_tensors && value.type() == typeid(ml::tensor))) {
                        continue;
                    }

                    const auto results = std::views::iota(index, index + m_plan.steps[index].results);
                    operation::of(array).settle(
                        results | std::views::transform([&](std::size_t result) -> std::any {
                            auto storage = _tensor(result).storage;
                            storage.memory = m_memory.regions[m_memory.places[result]->region].memory;
                            storage.path = m_plan.steps[result].choice.path;

                            return storage;
                        }) |
                        std::ranges::to<std::vector>());
                }
            }
        };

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

            [[nodiscard]] auto _choose(const ml::array& array) const -> backend::chosen {
                const auto& value = operation::output_of(array).value;
                if (value.has_value()) {
                    const auto* const stored = std::any_cast<backend::storage>(&value);
                    const auto ours = stored != nullptr && stored->engine == m_number;
                    if (!ours && value.type() != typeid(ml::tensor)) {
                        return std::unexpected(ml::detail::error_of(array, ml::error_code::invalid_argument,
                                                                    "another engine holds its value"));
                    }

                    return backend::choice{};
                }
                if (!backend::is_computed(operation::of(array).node())) {
                    return backend::choice{};
                }

                return m_device.choose(array).transform_error([&](const rei::error& error) -> rei::error {
                    return ml::detail::error_of(array, error);
                });
            }

            [[nodiscard]] auto _plan_of(std::span<const ml::array> arrays) const
                -> std::expected<backend::plan, rei::error> {
                auto made = backend::plan_of(arrays);
                for (const auto& [array, step] : std::views::zip(made.order, made.steps)) {
                    const auto chosen = _choose(array);
                    if (!chosen) {
                        return std::unexpected(chosen.error());
                    }
                    step.choice = *chosen;

                    const auto* const stored =
                        std::any_cast<backend::storage>(&operation::output_of(array).value);
                    step.held = step.held || (stored != nullptr && m_pool->is_held(stored->memory));
                }
                if (m_fuses) {
                    m_device.join(made);
                }

                return made;
            }

            [[nodiscard]] auto _newest_arrival_in(std::span<const ml::array> arrays) const
                -> std::optional<backend::arrival<engine_state::ticket>> {
                auto newest = std::optional<backend::arrival<engine_state::ticket>>{};
                for (const auto& array : arrays) {
                    const auto* const stored =
                        std::any_cast<backend::storage>(&operation::output_of(array).value);
                    const auto arrival =
                        stored == nullptr ? std::nullopt : m_pool->arrival_of(stored->memory);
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
                    return engine_state::readback{
                        .memory = stored.memory,
                        .offset = stored.offset * ml::bits(source.dtype) / 8,
                        .submission = m_last,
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

                const auto owner =
                    std::make_shared<const typename DeviceType::allocation>(std::move(*allocated));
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

                auto planned = _plan_of(arrays);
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
                auto evaluating = evaluation<DeviceType>{
                    m_device,
                    *m_pool,
                    m_number,
                    m_overwrites_freed,
                    *planned,
                    std::move(*memory),
                    std::move(*workspace),
                };
                const auto submitted =
                    evaluating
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
                evaluating.settle();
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
                  m_number(next_engine.fetch_add(1, std::memory_order_relaxed)), m_fuses(options.fuse),
                  m_overwrites_freed(options.overwrite_freed) {}

            [[nodiscard]] auto device() const noexcept -> const DeviceType& { return m_device; }

            auto evaluate(std::span<const ml::array> arrays, std::span<const engine_state::ticket> after)
                -> std::expected<engine_state::ticket, rei::error> {
                return _exclusively([&] -> std::expected<engine_state::ticket, rei::error> {
                    return _evaluate(arrays, after);
                });
            }

            [[nodiscard]] auto wait(const engine_state::ticket& ticket) const
                -> std::expected<void, rei::error> {
                return m_device.wait(ticket);
            }

            [[nodiscard]] auto read(const ml::array& array) -> std::expected<ml::tensor, rei::error> {
                auto lock = std::unique_lock{m_mutex};
                if (const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(array).value)) {
                    return *host;
                }
                const auto copied = _with_room(
                    [&] -> std::expected<engine_state::readback, rei::error> { return _copy_out(array); });
                lock.unlock();

                if (!copied) {
                    return std::unexpected(copied.error());
                }
                const auto& [memory, offset, submission] = *copied;
                if (auto waited = m_device.wait(submission.ticket); !waited) {
                    return std::unexpected(std::move(waited).error());
                }
                m_pool->finished(submission.number);

                auto made = ml::tensor::make(array.dtype(), array.shape());
                if (made) {
                    if (auto read = DeviceType::read(memory, offset, made->bytes()); !read) {
                        return std::unexpected(std::move(read).error());
                    }
                }

                return made;
            }

            [[nodiscard]] auto wrap(ml::array made, backend::memory memory, std::uint64_t offset) const
                -> ml::array {
                const auto refuse = [&](const std::string& reason) -> ml::array {
                    return operation::failed(
                        ml::detail::error_of(made, ml::error_code::invalid_argument, reason));
                };
                const auto width = std::uint64_t{ml::bits(made.dtype())} / 8;
                const auto size =
                    backend::bytes_of(made.dtype(), made.shape().extents(), m_device.limits().bound);

                if (!size) {
                    return operation::failed(ml::detail::error_of(made, size.error()));
                }
                if (offset % width != 0) {
                    return refuse(std::format("the offset {} is no multiple of {} bytes", offset, width));
                }
                if (offset > memory.size || *size > memory.size - offset) {
                    return refuse(std::format("{} bytes at offset {} go past the end of the buffer at {}",
                                              *size, offset, memory.size));
                }

                operation::output_of(made).value = backend::storage{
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
                const auto& value = operation::output_of(array).value;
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
    } // namespace

    struct engine::state : engine_state<backend::vk::device> {
        using engine_state::engine_state;

        auto fill(const ml::array& array, const gpu::vk::image& image,
                  std::initializer_list<gpu::vk::ticket> after)
            -> std::expected<backend::storage, rei::error> {
            return _exclusively([&] -> std::expected<backend::storage, rei::error> {
                auto memory =
                    backend::bytes_of(array.dtype(), array.shape().extents(), device().limits().bound)
                        .and_then([&](std::uint64_t bytes) -> std::expected<backend::memory, rei::error> {
                            return _pool().lend(bytes);
                        });
                if (!memory) {
                    return std::unexpected(std::move(memory).error());
                }

                const auto graphics = device().native().queue();
                auto commands = graphics.record("from an image");
                commands.copy(image, backend::vk::buffer_of(*memory));
                auto waits = std::ranges::to<std::vector>(after);
                waits.push_back(_last());
                const auto ticket = graphics.submit(std::move(commands), waits);
                if (!ticket) {
                    return std::unexpected(ticket.error());
                }
                _pool().arrives(*memory, *ticket);

                return backend::storage{
                    .engine = _number(),
                    .memory = std::move(*memory),
                    .strides = backend::dense_strides(array.shape().extents()),
                };
            });
        }

        auto copy_into(const gpu::vk::image& image, const ml::array& texels)
            -> std::expected<gpu::vk::ticket, rei::error> {
            return _exclusively([&] -> std::expected<gpu::vk::ticket, rei::error> {
                const auto graphics = device().native().queue();
                const auto refuse = [&](const rei::error& error) -> rei::error {
                    return ml::detail::error_of(texels, error);
                };
                if (const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(texels).value)) {
                    auto commands = graphics.record("to an image");
                    commands.upload(image, host->bytes());
                    return graphics.submit(std::move(commands)).transform_error(refuse);
                }

                auto computed = _evaluate({&texels, 1}, {});
                if (!computed) {
                    return computed;
                }

                auto source = backend::tensor_of(texels);
                if (source.storage.wrapped || !backend::contiguous(source) ||
                    source.storage.offset % source.extents.back() != 0) {
                    if (auto caught = _catch_up(); !caught) {
                        return std::unexpected(std::move(caught).error());
                    }

                    auto recording = _record("to an image");
                    auto packed = backend::copied(recording.recorder(), source, source.extents);
                    if (!packed) {
                        return std::unexpected(refuse(packed.error()));
                    }
                    const auto submitted = _submit(std::move(recording), {});
                    if (!submitted) {
                        return std::unexpected(submitted.error());
                    }
                    computed = submitted->ticket;
                    source = std::move(*packed);
                }

                auto commands = graphics.record("to an image");
                commands.copy(backend::vk::buffer_of(source.storage.memory), image,
                              {.buffer_offset = source.storage.offset * ml::bits(source.dtype) / 8});
                auto ticket = graphics.submit(std::move(commands), {*computed}).transform_error(refuse);
                if (ticket) {
                    _pool().hold(source.storage.memory, *ticket);
                }

                return ticket;
            });
        }
    };

    engine::engine(std::shared_ptr<engine::state> state) noexcept : m_state(std::move(state)) {}

    auto engine::features() -> std::vector<gpu::vk::feature> {
        auto wanted = std::vector{
            gpu::vk::feature::vulkan_memory_model_device_scope,
            gpu::vk::feature::shader_buffer_float32_atomic_add_ext,
            gpu::vk::feature::shader_buffer_int64_atomics,
        };
        for (auto i = 0U; i <= std::to_underlying(ml::dtype::uint64); i++) {
            const auto dtype = static_cast<ml::dtype>(i);
            for (const auto& needed : {
                     vk::features(dtype, vk::level::storage),
                     vk::features(dtype, vk::level::arithmetic),
                     vk::matrix_features(dtype),
                 }) {
                for (const auto feature : needed.value_or(std::span<const gpu::vk::feature>{})) {
                    if (!std::ranges::contains(wanted, feature)) {
                        wanted.push_back(feature);
                    }
                }
            }
        }

        return wanted;
    }

    auto engine::make(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<vk::engine, rei::error> {
        return backend::vk::device::make(device, options)
            .transform([&](backend::vk::device made) -> vk::engine {
                return vk::engine{std::make_shared<engine::state>(std::move(made), options)};
            });
    }

    auto engine::evaluate(std::initializer_list<ml::array> arrays,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return evaluate(std::span{arrays.begin(), arrays.size()}, after);
    }

    auto engine::evaluate(std::span<const ml::array> arrays,
                          std::initializer_list<gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return m_state->evaluate(arrays, {after.begin(), after.size()});
    }

    auto engine::wait(engine::ticket ticket) const -> std::expected<void, rei::error> {
        return m_state->wait(ticket);
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        return m_state->read(array);
    }

    auto engine::wrap(std::shared_ptr<const gpu::vk::buffer> buffer, ml::dtype dtype, ml::shape shape,
                      std::uint64_t offset, std::source_location location) const -> ml::array {
        const auto made = operation::make(nodes::leaf{}, {}, dtype, std::move(shape), location);
        if (made.error()) {
            return made;
        }

        const auto refuse = [&](std::error_code code, std::string_view reason) -> ml::array {
            return operation::failed(ml::detail::error_of(made, code, reason));
        };
        const auto& device = m_state->device().native();
        if (!buffer) {
            return refuse(ml::error_code::invalid_argument, "there is no buffer to wrap");
        }
        if (buffer->device().handle() != device.handle()) {
            return refuse(ml::error_code::invalid_argument, "the buffer belongs to another device");
        }
        if (!gpu::vk::has(buffer->usage(), gpu::vk::buffer_usage::storage_buffer)) {
            return refuse(ml::error_code::invalid_argument,
                          "the buffer was made without storage_buffer usage");
        }

        auto memory = backend::vk::device::memory_of(*buffer);
        memory.owner = std::move(buffer);
        auto wrapped = m_state->wrap(made, std::move(memory), offset);

        const auto size = made.shape().elements().value_or(0) * ml::bits(dtype) / 8;
        const auto& limits = device.limits();
        if (!wrapped.error() &&
            (offset % limits.minStorageBufferOffsetAlignment) + size > limits.maxStorageBufferRange) {
            return refuse(ml::error_code::too_large,
                          std::format("it takes {} bytes at offset {}, and the device binds {} at most", size,
                                      offset, limits.maxStorageBufferRange));
        }

        return wrapped;
    }

    auto engine::from_image(const gpu::vk::image& image, std::initializer_list<gpu::vk::ticket> after,
                            std::source_location location) const -> ml::array {
        const auto picture = picture_of(image);
        if (!picture) {
            return operation::failed(picture.error(), location);
        }

        auto made = operation::make(nodes::leaf{}, {}, picture->dtype, picture->shape, location);
        if (made.error()) {
            return made;
        }

        auto filled = m_state->fill(made, image, after);
        if (!filled) {
            return operation::failed(ml::detail::error_of(made, filled.error()));
        }
        operation::output_of(made).value = std::move(*filled);

        return made;
    }

    auto engine::to_image(const ml::array& texels, const gpu::vk::image& image) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        if (const auto& error = texels.error()) {
            return std::unexpected(*error);
        }

        const auto picture = picture_of(image);
        if (!picture) {
            return std::unexpected(ml::detail::error_of(texels, picture.error()));
        }
        if (texels.dtype() != picture->dtype || texels.shape() != picture->shape) {
            return std::unexpected(
                ml::detail::error_of(texels, ml::error_code::invalid_argument,
                                     std::format("the image takes {} {}", picture->dtype, picture->shape)));
        }

        return m_state->copy_into(image, texels);
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        return m_state->path(array);
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return explain(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return m_state->explain(arrays);
    }

    auto engine::unused_tuning() const -> std::vector<std::string> {
        return m_state->device().unused_tuning();
    }

    auto engine::device_name() const -> std::string_view {
        return m_state->device().native().physical().name;
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_state->memory();
    }

    auto engine::trim() const -> void {
        m_state->trim();
    }
} // namespace rei::ml::vk
