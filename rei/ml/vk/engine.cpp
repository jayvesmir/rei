#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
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
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/error_code.hpp"
#include "rei/gpu/vk/format.hpp"
#include "rei/gpu/vk/image.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/choices.hpp"
#include "rei/ml/vk/detail/folding.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/recorder.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/kernels/chain.hpp"
#include "rei/ml/vk/support.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk {
    namespace {
        namespace nodes = ml::detail::nodes;
        using ml::detail::operation;

        constexpr auto most_running = 2uz;
        constexpr auto dispatches_of_the_first_part = 8uz;
        constexpr auto no_number = std::uint64_t{0x7FFF7FFF7FFF7FFF};

        constinit auto next_engine = std::atomic<std::uint64_t>{1};

        struct readback {
            detail::shared_buffer buffer;
            gpu::vk::ticket ticket;
        };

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

        auto tensor_of(const ml::array& array) -> detail::tensor {
            return {
                .dtype = array.dtype(),
                .extents = std::ranges::to<detail::extents>(array.shape().extents()),
                .storage = std::any_cast<const detail::storage&>(operation::output_of(array).value),
            };
        }

        auto fold_steps(detail::plan& plan) -> void {
            const auto is_private = [&](const ml::array& array) -> bool {
                const auto& step = plan.steps[plan.index_of(array)];
                return step.readers == 1 && !step.kept && !step.is_replaced && !array.evaluated();
            };

            for (const auto index : std::views::iota(0uz, plan.order.size()) | std::views::reverse) {
                const auto& array = plan.order[index];
                auto& step = plan.steps[index];
                if (step.is_replaced || array.evaluated()) {
                    continue;
                }

                auto folded = detail::fold(array, is_private);
                if (!folded) {
                    continue;
                }
                const auto& source = folded->replaced.front();
                const auto& node = std::get<nodes::convolve>(operation::of(source).node());
                const auto& choice = plan.steps[plan.index_of(source)].choice;
                if (!detail::takes_a_tail(node, choice, source)) {
                    continue;
                }

                step.choice = choice;
                auto reads = std::move(step.reads);
                for (const auto& each : folded->replaced) {
                    auto& replaced = plan.steps[plan.index_of(each)];
                    replaced.is_replaced = true;
                    reads.append_range(replaced.reads);
                }
                std::erase_if(reads, [&](std::size_t read) -> bool { return plan.steps[read].is_replaced; });
                step.reads = std::move(reads);
                step.folded = std::move(folded);
            }
        }

        class evaluation {
          private:
            detail::resources& m_resources;
            const detail::plan& m_plan;
            detail::memory_plan m_memory;
            std::vector<detail::shared_buffer> m_workspace;
            std::uint32_t m_pass{};
            bool m_writes_over_given{false};
            detail::recorder m_recorder;

            auto _write_constants() -> detail::recorded {
                auto& constants = m_memory.constants;
                if (m_resources.overwrite_freed &&
                    std::ranges::any_of(m_memory.regions, [](const detail::region& region) -> bool {
                        return region.freed_after.has_value();
                    })) {
                    constants.push_back(no_number);
                }
                if (constants.empty()) {
                    return {};
                }

                return m_resources.pool->lend(std::as_bytes(std::span{constants}))
                    .transform([&](detail::shared_buffer buffer) -> void {
                        m_memory.regions[detail::region_of_constants].buffer = std::move(buffer);
                    });
            }

            auto _upload() -> detail::recorded {
                for (const auto& [array, place] : std::views::zip(m_plan.order, m_memory.places)) {
                    const auto* const tensor = std::any_cast<ml::tensor>(&operation::output_of(array).value);
                    if (tensor == nullptr || !place) {
                        continue;
                    }

                    auto& region = m_memory.regions[place->region];
                    auto buffer = m_resources.pool->lend(region.size);
                    if (!buffer) {
                        return std::unexpected(
                            ml::detail::error_of(array, buffer.error().code(), buffer.error().detail()));
                    }
                    region.buffer = std::move(*buffer);
                    m_recorder.commands().upload(*region.buffer, tensor->bytes());
                }

                return {};
            }

            auto _compute(std::size_t index) -> detail::recorded {
                const auto& step = m_plan.steps[index];
                const auto& source = operation::of(m_plan.order[index]);
                const auto reads = _tensors(step.reads);
                m_recorder.ready(reads);

                const auto made = std::views::iota(index, index + step.results);
                for (const auto result : made) {
                    auto& region = m_memory.regions[m_memory.places[result]->region];
                    m_writes_over_given = m_writes_over_given || region.given;
                    if (auto lent = _lend(region); !lent) {
                        return lent;
                    }
                }
                const auto results = _tensors(made);
                if (step.folded) {
                    return _compute_folded(step, results.front());
                }
                if (step.chain) {
                    const auto* const reduce = std::get_if<nodes::reduce>(&source.node());
                    return reduce == nullptr ? detail::record(m_recorder, *step.chain, reads, results.front())
                                             : detail::record(m_recorder, *step.chain, *reduce, step.choice,
                                                              reads, results.front());
                }

                return std::visit(
                    [&]<typename NodeType>(const NodeType& node) -> detail::recorded {
                        if constexpr (std::same_as<NodeType, nodes::kernel>) {
                            return detail::record(m_recorder, node, reads, results);
                        } else if constexpr (detail::view_node<NodeType>) {
                            auto copy = results.front();
                            copy.extents = reads.front().extents;
                            copy.storage.strides = detail::dense_strides(copy.extents);

                            return detail::copy(m_recorder, reads.front(), copy);
                        } else if constexpr (detail::value_node<NodeType>) {
                            return std::unexpected(
                                rei::error{ml::error_code::invalid_argument, "it has no value"});
                        } else {
                            return detail::record(m_recorder, node, step.choice, reads, results.front());
                        }
                    },
                    source.node());
            }

            auto _compute_folded(const detail::step& step, const detail::tensor& result) -> detail::recorded {
                const auto& [replaced, factor, addend, function] = *step.folded;
                const auto& source = operation::of(replaced.front());
                const auto tensor_of = [&](const ml::array& array) -> detail::tensor {
                    return _tensor(m_plan.index_of(array));
                };
                const auto inputs =
                    source.inputs() | std::views::transform(tensor_of) | std::ranges::to<std::vector>();

                return detail::record(m_recorder, std::get<nodes::convolve>(source.node()), step.choice,
                                      inputs,
                                      detail::tail{
                                          .factor = factor.transform(tensor_of),
                                          .addend = addend.transform(tensor_of),
                                          .function = function,
                                      },
                                      result);
            }

            auto _hole_of(std::uint64_t bytes) -> std::optional<detail::hole> {
                if (bytes < detail::smallest_planned) {
                    return std::nullopt;
                }

                const auto block = m_resources.pool->block();
                const auto claim = detail::claim{
                    .size = (bytes + detail::memory_unit - 1) / detail::memory_unit * detail::memory_unit,
                    .first = m_pass,
                    .last = m_pass,
                };
                const auto begin = detail::lowest_free(m_memory.taken, claim, block);
                if (begin + claim.size > m_memory.workspace) {
                    return std::nullopt;
                }
                detail::take(m_memory.taken, {.begin = begin, .claim = claim});

                return detail::hole{.buffer = m_workspace[begin / block], .begin = begin % block};
            }

            auto _lend(detail::region& region) -> detail::recorded {
                if (region.buffer) {
                    return {};
                }
                if (region.planned_at) {
                    region.buffer = m_workspace[*region.planned_at / m_resources.pool->block()];
                    return {};
                }

                return m_resources.pool->lend(region.size)
                    .transform(
                        [&](detail::shared_buffer buffer) -> void { region.buffer = std::move(buffer); });
            }

            template <typename RangeType>
            auto _free_after(std::size_t index, const RangeType& touched) -> detail::recorded {
                for (const auto each : touched) {
                    auto& region = m_memory.regions[m_memory.places[each]->region];
                    if (region.freed_after != index) {
                        continue;
                    }

                    const auto buffer = std::exchange(region.buffer, {});
                    if (buffer && m_resources.overwrite_freed) {
                        m_writes_over_given = m_writes_over_given || region.given;
                        const auto place = region.planned_at.value_or(0) % m_resources.pool->block();
                        if (auto written = _overwrite(buffer, place, region.size); !written) {
                            return written;
                        }
                    }
                }

                return {};
            }

            auto _overwrite(const detail::shared_buffer& buffer, std::uint64_t begin, std::uint64_t size)
                -> detail::recorded {
                const auto& constants = m_memory.regions[detail::region_of_constants].buffer;
                const auto words = detail::extents{size / 4};
                const auto pattern = detail::tensor{
                    .dtype = ml::dtype::uint32,
                    .extents = words,
                    .storage =
                        {
                            .buffer = constants,
                            .offset = (m_memory.constants.size() - 1) * 2,
                            .strides = {0},
                        },
                };
                const auto freed = detail::tensor{
                    .dtype = ml::dtype::uint32,
                    .extents = words,
                    .storage = {.buffer = buffer, .offset = begin / 4, .strides = {1}},
                };

                return detail::copy(m_recorder, pattern, freed);
            }

            [[nodiscard]] auto _tensor(std::size_t index) const -> detail::tensor {
                const auto& array = m_plan.order[index];
                const auto& [region, offset, strides] = *m_memory.places[index];
                const auto& [size, buffer, given, wrapped, planned_at, freed_after] =
                    m_memory.regions[region];
                const auto begin =
                    planned_at.value_or(0) % m_resources.pool->block() * 8 / ml::bits(array.dtype());
                const auto borrowed = detail::shared_buffer{detail::shared_buffer{}, buffer.get()};

                return {
                    .dtype = array.dtype(),
                    .extents = std::ranges::to<detail::extents>(array.shape().extents()),
                    .storage =
                        {
                            .engine = m_resources.engine,
                            .buffer = borrowed,
                            .wrapped = wrapped,
                            .offset = begin + offset,
                            .strides = strides,
                        },
                };
            }

            template <typename RangeType>
            [[nodiscard]] auto _tensors(const RangeType& indexes) const -> std::vector<detail::tensor> {
                return indexes | std::views::transform([&](std::size_t index) -> detail::tensor {
                           return _tensor(index);
                       }) |
                       std::ranges::to<std::vector>();
            }

          public:
            evaluation(detail::resources& resources, const detail::plan& plan, detail::memory_plan memory,
                       std::vector<detail::shared_buffer> workspace)
                : m_resources(resources), m_plan(plan), m_memory(std::move(memory)),
                  m_workspace(std::move(workspace)),
                  m_recorder(resources, "evaluate",
                             [this](std::uint64_t bytes) -> std::optional<detail::hole> {
                                 return _hole_of(bytes);
                             }) {}

            [[nodiscard]] auto recorder() -> detail::recorder& { return m_recorder; }

            template <typename SubmitType> auto record(const SubmitType& submit) -> detail::recorded {
                if (auto written = _write_constants(); !written) {
                    return written;
                }
                if (auto uploaded = _upload(); !uploaded) {
                    return uploaded;
                }

                auto most = dispatches_of_the_first_part;
                for (const auto& [index, pass] : std::views::zip(m_memory.computed, m_memory.passes)) {
                    if (!m_writes_over_given && m_recorder.dispatches() >= most) {
                        if (auto submitted = submit(m_recorder.take_part()); !submitted) {
                            return std::unexpected(std::move(submitted).error());
                        }
                        most *= 2;
                    }

                    const auto& step = m_plan.steps[index];
                    m_pass = pass;
                    const auto done =
                        _compute(index)
                            .and_then([&] -> detail::recorded { return _free_after(index, step.reads); })
                            .and_then([&] -> detail::recorded {
                                return _free_after(index, std::views::iota(index, index + step.results));
                            });
                    if (!done) {
                        return std::unexpected(ml::detail::error_of(m_plan.order[index], done.error().code(),
                                                                    done.error().detail()));
                    }
                }

                return {};
            }

            auto settle() const -> void {
                for (auto index = 0uz; index < m_plan.order.size(); index++) {
                    const auto& array = m_plan.order[index];
                    const auto& value = operation::output_of(array).value;
                    if (!m_plan.steps[index].kept || !m_memory.places[index] ||
                        value.type() == typeid(detail::storage)) {
                        continue;
                    }

                    const auto results = std::views::iota(index, index + m_plan.steps[index].results);
                    operation::of(array).settle(
                        results | std::views::transform([&](std::size_t result) -> std::any {
                            auto storage = _tensor(result).storage;
                            storage.buffer = m_memory.regions[m_memory.places[result]->region].buffer;
                            storage.path = m_plan.steps[result].choice.path;

                            return storage;
                        }) |
                        std::ranges::to<std::vector>());
                }
            }
        };
    } // namespace

    struct engine::state {
        detail::resources resources;
        std::mutex mutex{};
        std::vector<gpu::vk::ticket> running{};
        gpu::vk::ticket last{};
        gpu::vk::ticket awaited{};

        [[nodiscard]] auto choose(const ml::array& array) const -> detail::chosen {
            const auto& value = operation::output_of(array).value;
            if (value.has_value()) {
                const auto* const stored = std::any_cast<detail::storage>(&value);
                const auto ours = stored != nullptr && stored->engine == resources.engine;
                if (!ours && value.type() != typeid(ml::tensor)) {
                    return std::unexpected(ml::detail::error_of(array, ml::error_code::invalid_argument,
                                                                "another engine holds its value"));
                }

                return detail::choice{};
            }

            return std::visit(
                       [&]<typename NodeType>(const NodeType& node) -> detail::chosen {
                           if constexpr (detail::value_node<NodeType> || detail::view_node<NodeType>) {
                               return detail::choice{};
                           } else {
                               return detail::choose(resources.facts, node, array);
                           }
                       },
                       operation::of(array).node())
                .transform_error([&](const rei::error& error) -> rei::error {
                    return ml::detail::error_of(array, error.code(), error.detail());
                });
        }

        [[nodiscard]] auto plan_of(std::span<const ml::array> arrays) const
            -> std::expected<detail::plan, rei::error> {
            auto made = detail::plan_of(arrays);
            for (const auto& [array, step] : std::views::zip(made.order, made.steps)) {
                auto chosen = choose(array);
                if (!chosen) {
                    return std::unexpected(std::move(chosen).error());
                }
                step.choice = std::move(*chosen);

                const auto* const stored = std::any_cast<detail::storage>(&operation::output_of(array).value);
                step.kept = step.kept || (stored != nullptr && resources.pool->is_held(*stored->buffer));
            }
            if (resources.fuse) {
                fold_steps(made);
            }
            if (resources.fuse && resources.facts.joins_steps) {
                detail::join_chains(made);
            }

            return made;
        }

        auto catch_up() -> std::expected<void, rei::error> {
            while (running.size() >= most_running) {
                if (auto waited = resources.device.wait(running.front()); !waited) {
                    return waited;
                }

                resources.pool->finished(running.front());
                running.erase(running.begin());
            }

            return {};
        }

        auto submit_part(gpu::vk::commands commands, std::span<const gpu::vk::ticket> after)
            -> std::expected<gpu::vk::ticket, rei::error> {
            auto ticket = resources.queue.submit(std::move(commands), after);
            if (ticket) {
                resources.pool->submitted(*ticket);
                last = *ticket;
            }

            return ticket;
        }

        auto submit(detail::recorder& recorder, std::span<const gpu::vk::ticket> after)
            -> std::expected<gpu::vk::ticket, rei::error> {
            auto ticket = submit_part(std::move(recorder.commands()), after);
            if (ticket) {
                running.push_back(*ticket);
            }

            return ticket;
        }

        template <typename CallType> auto with_room(const CallType& call) -> std::invoke_result_t<CallType> {
            auto result = call();
            if (result || result.error().code() != gpu::vk::error_code::out_of_memory) {
                return result;
            }

            resources.pool->trim();
            if (auto waited = resources.device.wait(last); !waited) {
                return std::unexpected(std::move(waited).error());
            }

            return call();
        }

        auto evaluate(std::span<const ml::array> arrays, std::initializer_list<gpu::vk::ticket> after)
            -> std::expected<gpu::vk::ticket, rei::error> {
            for (const auto& array : arrays) {
                if (const auto& error = array.error()) {
                    return std::unexpected(*error);
                }
            }

            auto planned = plan_of(arrays);
            if (!planned) {
                return std::unexpected(std::move(planned).error());
            }

            auto filled = awaited;
            for (const auto& array : planned->order) {
                const auto* const stored = std::any_cast<detail::storage>(&operation::output_of(array).value);
                if (stored != nullptr && stored->filled_by && stored->filled_by->value > filled.value) {
                    filled = *stored->filled_by;
                }
            }

            auto waits = std::ranges::to<std::vector>(after);
            if (filled.value > awaited.value) {
                waits.push_back(filled);
            }
            if (waits.empty() && std::ranges::all_of(planned->order, &ml::array::evaluated)) {
                return last;
            }
            if (auto caught = catch_up(); !caught) {
                return std::unexpected(std::move(caught).error());
            }

            auto memory = detail::plan_memory(*planned, {
                                                            .bound = resources.facts.largest_buffer,
                                                            .allocated = resources.pool->block(),
                                                        });
            if (!memory) {
                return std::unexpected(std::move(memory).error());
            }
            resources.pool->next_evaluation();
            auto workspace = resources.pool->workspace(memory->workspace);
            if (!workspace) {
                return std::unexpected(std::move(workspace).error());
            }

            const auto before = last;
            auto recording = evaluation{resources, *planned, std::move(*memory), std::move(*workspace)};
            auto recorded = recording.record(
                [&](gpu::vk::commands commands) -> std::expected<gpu::vk::ticket, rei::error> {
                    return submit_part(std::move(commands), std::exchange(waits, {}));
                });
            auto ticket = std::move(recorded).and_then([&] -> std::expected<gpu::vk::ticket, rei::error> {
                return submit(recording.recorder(), waits);
            });
            if (ticket) {
                awaited = filled;
                recording.settle();
                while (!planned->order.empty()) {
                    planned->order.pop_back();
                }
            } else if (last.value != before.value) {
                running.push_back(last);
            }

            return ticket;
        }

        auto copy_out(const ml::array& array) -> std::expected<readback, rei::error> {
            if (auto evaluated = evaluate({&array, 1}, {}); !evaluated) {
                return std::unexpected(std::move(evaluated).error());
            }
            if (auto caught = catch_up(); !caught) {
                return std::unexpected(std::move(caught).error());
            }

            const auto source = tensor_of(array);
            const auto width = std::uint64_t{ml::bits(source.dtype)} / 8;
            const auto size = detail::elements(source.extents) * width;
            const auto transferred = detail::contiguous(source) && !source.storage.wrapped;
            if (const auto bound =
                    detail::bytes_of(source.dtype, source.extents, resources.facts.largest_buffer);
                !transferred && !bound) {
                return std::unexpected(
                    ml::detail::error_of(array, bound.error().code(), bound.error().detail()));
            }

            auto buffer =
                gpu::vk::buffer::make(resources.device, {
                                                            .size = size,
                                                            .usage = gpu::vk::buffer_usage::storage_buffer |
                                                                     gpu::vk::buffer_usage::transfer_dst,
                                                            .host = gpu::vk::host_access::read_write,
                                                            .name = "readback",
                                                        });
            if (!buffer) {
                return std::unexpected(std::move(buffer).error());
            }
            const auto target = std::make_shared<const gpu::vk::buffer>(std::move(*buffer));

            auto recorder = detail::recorder{resources, "read"};
            if (transferred) {
                recorder.commands().copy(*source.storage.buffer, *target,
                                         {.source_offset = source.storage.offset * width, .size = size});
            } else {
                auto copied = detail::copy(recorder, source,
                                           {
                                               .dtype = source.dtype,
                                               .extents = source.extents,
                                               .storage =
                                                   {
                                                       .buffer = target,
                                                       .strides = detail::dense_strides(source.extents),
                                                   },
                                           });
                if (!copied) {
                    return std::unexpected(
                        ml::detail::error_of(array, copied.error().code(), copied.error().detail()));
                }
            }

            return submit(recorder, {}).transform([&](gpu::vk::ticket ticket) -> readback {
                return {.buffer = target, .ticket = ticket};
            });
        }

        auto fill(const ml::array& array, const gpu::vk::image& image,
                  std::initializer_list<gpu::vk::ticket> after)
            -> std::expected<detail::storage, rei::error> {
            auto buffer =
                detail::bytes_of(array.dtype(), array.shape().extents(), resources.facts.largest_buffer)
                    .and_then([&](std::uint64_t bytes) -> std::expected<detail::shared_buffer, rei::error> {
                        return resources.pool->lend(bytes);
                    });
            if (!buffer) {
                return std::unexpected(std::move(buffer).error());
            }

            const auto graphics = resources.device.queue();
            auto commands = graphics.record("from an image");
            commands.copy(image, **buffer);
            auto waits = std::ranges::to<std::vector>(after);
            waits.push_back(last);
            const auto ticket = graphics.submit(std::move(commands), waits);
            if (!ticket) {
                return std::unexpected(ticket.error());
            }
            resources.pool->hold(**buffer, *ticket);

            return detail::storage{
                .engine = resources.engine,
                .buffer = std::move(*buffer),
                .strides = detail::dense_strides(array.shape().extents()),
                .filled_by = *ticket,
            };
        }

        auto copy_into(const gpu::vk::image& image, const ml::array& texels)
            -> std::expected<gpu::vk::ticket, rei::error> {
            const auto graphics = resources.device.queue();
            const auto refused = [&](const rei::error& error) -> rei::error {
                return ml::detail::error_of(texels, error.code(), error.detail());
            };
            if (const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(texels).value)) {
                auto commands = graphics.record("to an image");
                commands.upload(image, host->bytes());
                return graphics.submit(std::move(commands)).transform_error(refused);
            }

            auto computed = evaluate({&texels, 1}, {});
            if (!computed) {
                return computed;
            }

            auto source = tensor_of(texels);
            if (source.storage.wrapped || !detail::contiguous(source) ||
                source.storage.offset % source.extents.back() != 0) {
                if (auto caught = catch_up(); !caught) {
                    return std::unexpected(std::move(caught).error());
                }

                auto recorder = detail::recorder{resources, "to an image"};
                auto packed = recorder.scratch(source.dtype, source.extents);
                if (!packed) {
                    return std::unexpected(refused(packed.error()));
                }
                if (const auto copied = detail::copy(recorder, source, *packed); !copied) {
                    return std::unexpected(refused(copied.error()));
                }
                computed = submit(recorder, {});
                if (!computed) {
                    return computed;
                }
                source = std::move(*packed);
            }

            auto commands = graphics.record("to an image");
            commands.copy(*source.storage.buffer, image,
                          {.buffer_offset = source.storage.offset * ml::bits(source.dtype) / 8});
            auto ticket = graphics.submit(std::move(commands), {*computed}).transform_error(refused);
            if (ticket) {
                resources.pool->hold(*source.storage.buffer, *ticket);
            }

            return ticket;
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

    auto detail::resources_of(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<detail::resources, rei::error> {
        auto matrices = device.cooperative_matrices();
        if (!matrices) {
            return std::unexpected(std::move(matrices).error());
        }

        auto enabled = engine::features();
        std::erase_if(enabled, [&](gpu::vk::feature feature) -> bool { return !device.has(feature); });
        auto facts = detail::facts{
            .features = std::move(enabled),
            .matrices = std::move(*matrices),
            .subgroups = device.subgroups(),
            .largest_buffer = detail::buffer_limit(device),
            .shared_memory = device.limits().maxComputeSharedMemorySize,
            .threads_of_a_group = std::min(device.limits().maxComputeWorkGroupInvocations,
                                           device.limits().maxComputeWorkGroupSize[0]),
            .subgroups_of_a_group = detail::most_subgroups(device),
            .joins_steps = device.limits().maxPerStageDescriptorStorageBuffers >=
                           kernels::chain::set_0::bindings().size(),
            .narrow_float64 = options.narrow_float64,
            .prefer = options.prefer,
        };
        auto table = options.tuning
                         .transform([&](const vk::tuning& tuning) -> detail::table {
                             return detail::table_of(facts, tuning, device.physical().name);
                         })
                         .value_or(detail::table{});
        facts.tuned = std::move(table.choices);

        return detail::resources{
            .device = device,
            .queue = device.compute_queue().value_or(device.queue()),
            .facts = std::move(facts),
            .engine = next_engine.fetch_add(1, std::memory_order_relaxed),
            .pool = std::make_shared<detail::pool>(device, options.name, options.memory_limit),
            .compiler = gpu::vk::shader_compiler{options.compiler},
            .fuse = options.fuse,
            .overwrite_freed = options.overwrite_freed,
            .unused_tuning = std::move(table.unused),
        };
    }

    auto engine::make(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<vk::engine, rei::error> {
        return detail::resources_of(device, options).transform([](detail::resources resources) -> vk::engine {
            return vk::engine{std::make_shared<engine::state>(std::move(resources))};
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
        const auto lock = std::scoped_lock{m_state->mutex};

        return m_state->with_room(
            [&] -> std::expected<gpu::vk::ticket, rei::error> { return m_state->evaluate(arrays, after); });
    }

    auto engine::read(const ml::array& array) const -> std::expected<ml::tensor, rei::error> {
        auto& self = *m_state;

        auto lock = std::unique_lock{self.mutex};
        if (const auto* const host = std::any_cast<ml::tensor>(&operation::output_of(array).value)) {
            return *host;
        }
        const auto copied =
            self.with_room([&] -> std::expected<readback, rei::error> { return self.copy_out(array); });
        lock.unlock();

        if (!copied) {
            return std::unexpected(copied.error());
        }
        if (auto waited = self.resources.device.wait(copied->ticket); !waited) {
            return std::unexpected(std::move(waited).error());
        }
        self.resources.pool->finished(copied->ticket);

        auto made = ml::tensor::make(array.dtype(), array.shape());
        if (made) {
            if (auto read = copied->buffer->read(made->bytes()); !read) {
                return std::unexpected(std::move(read).error());
            }
        }

        return made;
    }

    auto engine::wrap(std::shared_ptr<const gpu::vk::buffer> buffer, ml::dtype dtype, ml::shape shape,
                      std::uint64_t offset, std::source_location location) const -> ml::array {
        auto made = operation::make(nodes::leaf{}, {}, dtype, std::move(shape), location);
        if (made.error()) {
            return made;
        }

        const auto refused = [&](std::error_code code, std::string_view reason) -> ml::array {
            return operation::failed(ml::detail::error_of(made, code, reason));
        };
        const auto width = std::uint64_t{ml::bits(dtype)} / 8;
        const auto size =
            detail::bytes_of(dtype, made.shape().extents(), m_state->resources.facts.largest_buffer);

        if (!buffer) {
            return refused(ml::error_code::invalid_argument, "there is no buffer to wrap");
        }
        if (buffer->device().handle() != m_state->resources.device.handle()) {
            return refused(ml::error_code::invalid_argument, "the buffer belongs to another device");
        }
        if (!gpu::vk::has(buffer->usage(), gpu::vk::buffer_usage::storage_buffer)) {
            return refused(ml::error_code::invalid_argument,
                           "the buffer was made without storage_buffer usage");
        }
        if (!size) {
            return refused(size.error().code(), size.error().detail());
        }
        if (offset % width != 0) {
            return refused(ml::error_code::invalid_argument,
                           std::format("the offset {} is no multiple of {} bytes", offset, width));
        }
        if (offset > buffer->size() || *size > buffer->size() - offset) {
            return refused(ml::error_code::invalid_argument,
                           std::format("{} bytes at offset {} go past the end of the buffer at {}", *size,
                                       offset, buffer->size()));
        }
        if (const auto& limits = m_state->resources.device.limits();
            (offset % limits.minStorageBufferOffsetAlignment) + *size > limits.maxStorageBufferRange) {
            return refused(ml::error_code::too_large,
                           std::format("{} bytes at offset {} are more than the {} that the device binds",
                                       *size, offset, limits.maxStorageBufferRange));
        }

        operation::output_of(made).value = detail::storage{
            .engine = m_state->resources.engine,
            .buffer = std::move(buffer),
            .wrapped = true,
            .offset = offset / width,
            .strides = detail::dense_strides(made.shape().extents()),
        };

        return made;
    }

    auto engine::from_image(const gpu::vk::image& image, std::initializer_list<gpu::vk::ticket> after,
                            std::source_location location) const -> ml::array {
        const auto picture = picture_of(image);
        if (!picture) {
            return operation::failed(rei::error{picture.error().code(), picture.error().detail(), location});
        }

        auto made = operation::make(nodes::leaf{}, {}, picture->dtype, picture->shape, location);
        if (made.error()) {
            return made;
        }

        const auto lock = std::scoped_lock{m_state->mutex};
        auto filled = m_state->with_room(
            [&] -> std::expected<detail::storage, rei::error> { return m_state->fill(made, image, after); });
        if (!filled) {
            return operation::failed(
                ml::detail::error_of(made, filled.error().code(), filled.error().detail()));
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
            return std::unexpected(
                ml::detail::error_of(texels, picture.error().code(), picture.error().detail()));
        }
        if (texels.dtype() != picture->dtype || texels.shape() != picture->shape) {
            return std::unexpected(
                ml::detail::error_of(texels, ml::error_code::invalid_argument,
                                     std::format("the image takes {} {}", picture->dtype, picture->shape)));
        }

        const auto lock = std::scoped_lock{m_state->mutex};

        return m_state->with_room(
            [&] -> std::expected<gpu::vk::ticket, rei::error> { return m_state->copy_into(image, texels); });
    }

    auto engine::path(const ml::array& array) const -> std::optional<ml::path> {
        if (array.error()) {
            return std::nullopt;
        }

        const auto lock = std::scoped_lock{m_state->mutex};
        const auto& value = operation::output_of(array).value;
        if (const auto* const stored = std::any_cast<detail::storage>(&value)) {
            return stored->path;
        }

        return m_state->choose(array).value_or(detail::choice{}).path;
    }

    auto engine::explain(std::initializer_list<ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        return explain(std::span{arrays.begin(), arrays.size()});
    }

    auto engine::explain(std::span<const ml::array> arrays) const
        -> std::expected<std::vector<ml::engine_step>, rei::error> {
        for (const auto& array : arrays) {
            if (const auto& error = array.error()) {
                return std::unexpected(*error);
            }
        }

        const auto lock = std::scoped_lock{m_state->mutex};
        const auto planned = m_state->plan_of(arrays);
        if (!planned) {
            return std::unexpected(planned.error());
        }

        auto steps = std::vector<ml::engine_step>{};
        for (const auto& [array, step] : std::views::zip(planned->order, planned->steps)) {
            const auto& source = operation::of(array);
            const auto computed = std::visit(
                []<typename NodeType>(const NodeType&) -> bool {
                    return !detail::value_node<NodeType> && !detail::view_node<NodeType>;
                },
                source.node());
            if (!computed || step.is_replaced || step.results == 0 || array.evaluated()) {
                continue;
            }

            const auto name_of = [](const ml::array& each) -> std::string_view {
                return ml::detail::name_of(operation::of(each).node());
            };
            auto names = std::vector<std::string_view>{};
            if (step.folded) {
                names.append_range(step.folded->replaced | std::views::transform(name_of));
            }
            for (const auto& [index, word] : step.chain.value_or(detail::chain{})) {
                if (planned->steps[index].is_replaced) {
                    names.push_back(name_of(planned->order[index]));
                }
            }
            names.push_back(name_of(array));

            const auto candidates = detail::candidates(m_state->resources.facts,
                                                       step.folded ? step.folded->replaced.front() : array);
            const auto taken = std::ranges::find_if(candidates, [&](const detail::candidate& each) -> bool {
                return each.choice.path == step.choice.path && each.choice.variant == step.choice.variant &&
                       each.choice.scheme == step.choice.scheme;
            });
            steps.push_back({
                .operation = std::string{names.front()},
                .dtype = array.dtype(),
                .shape = array.shape(),
                .path = step.choice.path,
                .kernel = taken == candidates.end() ? std::string_view{} : taken->kernel,
                .location = source.location(),
                .fused = names | std::views::drop(1) | std::ranges::to<std::vector>(),
                .held = step.kept,
            });
        }

        return steps;
    }

    auto engine::unused_tuning() const -> std::vector<std::string> {
        return m_state->resources.unused_tuning;
    }

    auto engine::memory() const -> ml::engine_memory {
        return m_state->resources.pool->memory();
    }

    auto engine::trim() const -> void {
        m_state->resources.pool->trim();
    }
} // namespace rei::ml::vk
