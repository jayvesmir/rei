#pragma once

#include <algorithm>
#include <any>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/pool.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend {
    constexpr auto dispatches_of_the_first_part = 8uz;
    constexpr auto no_number = std::uint64_t{0x7FFF7FFF7FFF7FFF};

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
                const auto* const tensor =
                    std::any_cast<ml::detail::given_tensor>(&ml::detail::operation::output_of(array).value);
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

        [[nodiscard]] auto _memory_with(const ml::detail::given_tensor& tensor, std::uint64_t size)
            -> std::expected<backend::memory, rei::error> {
            const auto bytes = tensor->bytes();
            if (m_device.limits().computes_at_once) {
                return backend::memory{
                    .owner = {tensor, nullptr},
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
                return _compute_with_tail(index, results);
            }
            if (step.group) {
                return m_recording.compute({
                    .array = m_plan.order[index],
                    .node = ml::detail::operation::of(m_plan.order[index]).node(),
                    .choice = step.choice,
                    .reads = reads,
                    .results = results,
                    .group = m_plan.groups[*step.group],
                });
            }

            const auto& source = ml::detail::operation::of(m_plan.order[index]).node();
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
                            .array = m_plan.order[index],
                            .node = source,
                            .choice = step.choice,
                            .reads = reads,
                            .results = results,
                            .chain = step.chain ? std::span{*step.chain} : std::span<const backend::link>{},
                            .sum = step.sum ? std::span{*step.sum} : std::span<const backend::product>{},
                        });
                    }
                },
                source);
        }

        auto _compute_with_tail(std::size_t index, std::span<const backend::tensor> results)
            -> backend::recorded {
            const auto& step = m_plan.steps[index];
            const auto& [replaced, factor, addend, function] = *step.tail;
            const auto& source = ml::detail::operation::of(replaced.front());
            const auto tensor_of = [&](const ml::array& array) -> backend::tensor {
                return _tensor(m_plan.index_of(array));
            };
            const auto inputs =
                source.inputs() | std::views::transform(tensor_of) | std::ranges::to<std::vector>();

            return m_recording.compute({
                .array = m_plan.order[index],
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
            const auto& [size, memory, given, wrapped, planned_at, freed_after] = m_memory.regions[region];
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
        [[nodiscard]] auto record(const SubmitType& submit)
            -> std::expected<evaluation::recording, rei::error> {
            if (auto written = _write_numbers(); !written) {
                return std::unexpected(std::move(written).error());
            }
            if (auto uploaded = _upload(); !uploaded) {
                return std::unexpected(std::move(uploaded).error());
            }

            auto most = dispatches_of_the_first_part;
            for (const auto& [index, pass] : std::views::zip(m_memory.computed, m_memory.passes)) {
                if (!m_writes_over_given && m_recording.dispatches() >= most) {
                    if (auto submitted = submit(std::move(m_recording)); !submitted) {
                        return std::unexpected(std::move(submitted).error());
                    }
                    m_recording = m_device.record("evaluate", _lender());
                    most = std::min(most * 2, m_device.limits().dispatches_of_a_part);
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

        auto settle(std::uint64_t submission) const -> void {
            const auto leaves_tensors = m_device.limits().computes_at_once;
            for (auto index = 0uz; index < m_plan.order.size(); index++) {
                const auto& array = m_plan.order[index];
                const auto& value = ml::detail::operation::output_of(array).value;
                if (!m_plan.steps[index].held || !m_memory.places[index] ||
                    value.type() == typeid(backend::storage) ||
                    (leaves_tensors && value.type() == typeid(ml::detail::given_tensor))) {
                    continue;
                }

                const auto results = std::views::iota(index, index + m_plan.steps[index].results);
                ml::detail::operation::of(array).settle(
                    results | std::views::transform([&](std::size_t result) -> std::any {
                        auto storage = _tensor(result).storage;
                        storage.memory = m_memory.regions[m_memory.places[result]->region].memory;
                        storage.path = m_plan.steps[result].choice.path;
                        storage.submission = submission;

                        return storage;
                    }) |
                    std::ranges::to<std::vector>());
            }
        }
    };
} // namespace rei::ml::backend
