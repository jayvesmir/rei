#include "rei/ml/backend/metal/device.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/buffer.hpp"
#include "rei/gpu/metal/commands.hpp"
#include "rei/gpu/metal/device.hpp"
#include "rei/gpu/metal/error_code.hpp"
#include "rei/gpu/metal/pipeline.hpp"
#include "rei/gpu/metal/shader.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/gpu/chain.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/steps.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/metal/shaders.hpp"
#include "rei/ml/backend/neural/groups.hpp"
#include "rei/ml/backend/neural/text.hpp"
#include "rei/ml/backend/neural/unit.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/convert.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/engine_types.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/metal/engine.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml::backend::metal {
    namespace {
        constexpr auto most_under_way = 3uz;
        constexpr auto most_dispatches_of_a_command_buffer = 256uz;
        constexpr auto buffer_of_pushed_words = 0U;
        constexpr auto buffer_of_the_first_array = 1U;

        // macOS 27.3 fails the programs that were loaded first once a process has loaded some 145.
        constexpr auto most_programs = 64U;
        constexpr auto remembered_evaluations = 8U;
        constinit auto programs_of_the_process = std::atomic<std::uint32_t>{};

        auto limits_of(const gpu::metal::device& device) noexcept -> backend::limits {
            constexpr auto counted_in_32_bits = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
            const auto largest = device.limits().largest_buffer;

            return {
                .bound = std::min(largest, counted_in_32_bits) / backend::memory_unit * backend::memory_unit,
                .allocated = largest / backend::memory_unit * backend::memory_unit,
                .under_way = most_under_way,
                .dispatches_of_a_part = most_dispatches_of_a_command_buffer,
                .working_set = device.limits().working_set,
            };
        }

        auto is_ready(const metal::awaited_pipeline& pipeline) -> bool {
            return pipeline.wait_for(std::chrono::seconds{0}) == std::future_status::ready;
        }

        auto buffer_of(const auto& array) -> const std::shared_ptr<const gpu::metal::buffer>& {
            if constexpr (requires { array.buffer; }) {
                return array.buffer;
            } else {
                return metal::allocation_of(array.memory).buffer;
            }
        }

        auto surface_of(const backend::tensor& tensor) -> const neural::surface& {
            return metal::allocation_of(tensor.storage.memory).surface;
        }

        auto lies_in(const backend::tensor& tensor, const backend::extents& strides) -> bool {
            return tensor.storage.offset == 0 &&
                   std::ranges::all_of(std::views::zip(tensor.extents, tensor.storage.strides, strides),
                                       [](const auto& axis) -> bool {
                                           const auto& [extent, stride, wanted] = axis;
                                           return extent == 1 || stride == wanted;
                                       });
        }

        auto counted(const std::shared_ptr<const neural::program>& program)
            -> std::shared_ptr<const neural::program> {
            return {program.get(), [held = program](const neural::program*) mutable -> void {
                        held.reset();
                        programs_of_the_process--;
                    }};
        }

        auto compiled(const backend::group& group, const backend::constant_reader& read)
            -> std::expected<std::shared_ptr<const neural::program>, rei::error> {
            auto constants = std::vector<ml::tensor>{};
            for (const auto& constant : group.constants) {
                auto halves = read(ml::convert(neural::rebuilt(constant), ml::dtype::float16));
                if (!halves) {
                    return std::unexpected(std::move(halves).error());
                }
                constants.push_back(std::move(*halves));
            }

            return neural::unit::compile(group.text, neural::weights_of(constants));
        }

        auto misfit_of(const metal::pipeline& pipeline, const auto& arrays) -> std::optional<rei::error> {
            const auto& [native, buffers] = pipeline;
            for (const auto& [index, size, alignment, writable, name] : native.bindings()) {
                if (index == buffers.pushed) {
                    continue;
                }

                const auto place = std::ranges::find(buffers.arrays, index) - buffers.arrays.begin();
                const auto& array = arrays[place];
                if (array.size < size || array.offset % alignment != 0) {
                    return rei::error{
                        ml::error_code::invalid_argument,
                        std::format("array {} ('{}') has {} bytes at offset {}, and its shader reads {} at a "
                                    "multiple of {}",
                                    place, name, array.size, array.offset, size, alignment),
                    };
                }
            }

            return std::nullopt;
        }

        auto built_in(const gpu::metal::device& device, const backend::program& program, std::size_t arrays)
            -> metal::made_pipeline {
            const auto& [kernel, variant, constants, lanes] = program;
            const auto text = metal::text_of(kernel, variant);
            if (!text) {
                return std::unexpected(text.error());
            }

            auto specialize = std::vector<gpu::metal::specialization>{};
            for (const auto& [number, bits] : constants) {
                specialize.emplace_back(number, bits);
            }
            auto options = gpu::metal::specialized(*text, specialize);
            options.name = backend::name_of(program);

            auto native = gpu::metal::compute_pipeline::make(device, options);
            if (!native) {
                return std::unexpected(std::move(native).error());
            }
            if (lanes && native->lanes() != *lanes) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    std::format("the device runs the kernel {} in {} lanes", options.name, native->lanes()),
                });
            }

            const auto first = buffer_of_the_first_array;
            const auto last = first + static_cast<std::uint32_t>(arrays);
            return metal::pipeline{
                .native = std::move(*native),
                .buffers =
                    {
                        .arrays = {std::from_range, std::views::iota(first, last)},
                        .pushed = buffer_of_pushed_words,
                    },
            };
        }
    } // namespace

    target::target(metal::device& device, std::string_view name, backend::lender lender)
        : m_device(device), m_name(name), m_lender(std::move(lender)),
          m_commands(device.native().record(name)) {
        m_lender.pass_ended();
    }

    auto target::lend(std::uint64_t bytes) const -> std::expected<backend::lent_memory, rei::error> {
        return m_lender.lend(bytes);
    }

    auto target::lend_alone(std::uint64_t bytes) const -> std::expected<backend::memory, rei::error> {
        return m_lender.lend_alone(bytes);
    }

    auto target::_has_room_for(const metal::awaited_pipeline& pipeline) const -> bool {
        return m_held.empty() && m_dispatches < most_dispatches_of_a_command_buffer && is_ready(pipeline) &&
               pipeline.get();
    }

    template <typename ArraysType>
    auto target::_encode(const metal::pipeline& pipeline, const ArraysType& arrays,
                         std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void {
        const auto& [native, buffers] = pipeline;
        m_commands.bind(native);
        if (buffers.pushed && !pushed.empty()) {
            m_commands.push(*buffers.pushed, pushed);
        }
        for (const auto& [index, array] : std::views::zip(buffers.arrays, arrays)) {
            if (index) {
                m_commands.bind(*index, *buffer_of(array), array.offset);
            }
        }
        m_commands.dispatch(groups[0], groups[1], groups[2]);
        m_dispatches++;
    }

    auto target::_hold(const metal::awaited_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                       std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void {
        m_awaits_a_pipeline = m_awaits_a_pipeline || !is_ready(pipeline);
        m_held.emplace_back(target::held_dispatch{
            .step = m_step,
            .waits_for_writes = std::exchange(m_holds_a_barrier, false),
            .pipeline = pipeline,
            .arrays = arrays |
                      std::views::transform([](const backend::bound_memory& array) -> target::held_array {
                          return {
                              .buffer = buffer_of(array),
                              .offset = array.offset,
                              .size = array.size,
                          };
                      }) |
                      std::ranges::to<std::vector>(),
            .pushed = std::ranges::to<std::vector>(pushed),
            .groups = groups,
        });
    }

    auto target::run(const backend::dispatch& dispatch) -> backend::recorded {
        const auto& pipeline = m_device.pipeline_of(dispatch);
        if (_has_room_for(pipeline)) {
            _encode(*pipeline.get(), dispatch.arrays, dispatch.pushed, dispatch.groups);
        } else {
            _hold(pipeline, dispatch.arrays, dispatch.pushed, dispatch.groups);
        }

        return {};
    }

    auto target::run(const metal::awaited_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                     std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void {
        if (_has_room_for(pipeline) && !misfit_of(*pipeline.get(), arrays)) {
            _encode(*pipeline.get(), arrays, pushed, groups);
        } else {
            _hold(pipeline, arrays, pushed, groups);
        }
    }

    auto target::request(std::shared_ptr<const neural::program> program, std::vector<neural::surface> inputs,
                         neural::surface result) -> void {
        m_held.emplace_back(target::held_request{
            .program = std::move(program),
            .inputs = std::move(inputs),
            .result = std::move(result),
        });
    }

    auto target::wait_for_writes() -> void {
        if (m_held.empty()) {
            m_commands.barrier();
        } else {
            m_holds_a_barrier = true;
        }
        m_lender.pass_ended();
    }

    auto target::_submit_what_is_recorded(std::span<const gpu::metal::ticket> after)
        -> std::expected<gpu::metal::ticket, rei::error> {
        const auto& native = m_device.native();
        auto submitted = native.submit(std::move(m_commands), after);
        m_commands = native.record(m_name);
        m_dispatches = 0;

        return submitted;
    }

    auto target::submit(std::span<const gpu::metal::ticket> after)
        -> std::expected<gpu::metal::ticket, rei::error> {
        for (const auto& each : m_held) {
            const auto* const held = std::get_if<target::held_dispatch>(&each);
            if (held == nullptr) {
                continue;
            }

            const auto& made = held->pipeline.get();
            const auto failure = made ? misfit_of(*made, held->arrays) : std::optional{made.error()};
            if (failure) {
                return std::unexpected(held->step ? ml::detail::error_of(*held->step, *failure) : *failure);
            }
        }

        auto requested = gpu::metal::ticket{};
        for (auto& each : m_held) {
            auto* const request = std::get_if<target::held_request>(&each);
            const auto ends_here = m_dispatches == most_dispatches_of_a_command_buffer ||
                                   (request != nullptr && m_dispatches > 0);
            if (ends_here) {
                if (const auto submitted = _submit_what_is_recorded(std::exchange(after, {})); !submitted) {
                    return submitted;
                }
            }
            if (request != nullptr) {
                const auto begun = m_device.neural().submit(
                    std::move(request->program), std::move(request->inputs), std::move(request->result));
                if (!begun) {
                    return begun;
                }
                requested = *begun;
                continue;
            }

            const auto& [step, waits_for_writes, pipeline, arrays, pushed, groups] =
                std::get<target::held_dispatch>(each);
            if (waits_for_writes) {
                m_commands.barrier();
            }
            _encode(*pipeline.get(), arrays, pushed, groups);
        }
        if (_ends_in_a_request()) {
            return requested;
        }

        return m_device.native().submit(std::move(m_commands), after);
    }

    recording::recording(metal::device& device, std::string_view name, backend::lender lender)
        : m_target(std::make_unique<metal::target>(device, name, std::move(lender))),
          m_recorder(device.facts(), *m_target) {}

    auto recording::ready(std::span<const backend::tensor> operands) -> void {
        m_recorder.ready(operands);
    }

    auto recording::_laid_in_rows(const backend::tensor& read) -> std::expected<backend::tensor, rei::error> {
        auto strides = backend::strides_in_rows(read.dtype, read.extents);
        if (surface_of(read) && lies_in(read, strides)) {
            return read;
        }

        return m_target->lend_alone(backend::bytes_in_rows(read.dtype, read.extents))
            .and_then([&](backend::memory memory) -> std::expected<backend::tensor, rei::error> {
                auto laid = backend::tensor{
                    .dtype = read.dtype,
                    .extents = read.extents,
                    .storage = {.memory = std::move(memory), .strides = std::move(strides)},
                };
                if (auto copied = backend::copy(m_recorder, read, laid); !copied) {
                    return std::unexpected(std::move(copied).error());
                }

                return laid;
            });
    }

    auto recording::_request(const backend::work& work) -> backend::recorded {
        auto operands = std::vector<backend::tensor>{};
        for (const auto& read : work.reads) {
            auto laid = _laid_in_rows(read);
            if (!laid) {
                return std::unexpected(std::move(laid).error());
            }
            operands.push_back(std::move(*laid));
        }
        auto surfaces = operands | std::views::transform(&surface_of) | std::ranges::to<std::vector>();
        auto result = surface_of(work.results.front());
        if (!result || std::ranges::any_of(surfaces, std::logical_not{})) {
            return std::unexpected(m_target->device().leave_neural_engine());
        }

        m_recorder.touch(work.reads, work.results);
        m_recorder.wait_for_writes();
        m_target->request(work.group->get().program, std::move(surfaces), std::move(result));

        return {};
    }

    auto recording::compute(const backend::work& work) -> backend::recorded {
        m_target->begin(work.array);
        if (work.group) {
            return _request(work);
        }

        const auto* const own = std::get_if<nodes::kernel>(&work.node.get());
        return own == nullptr ? backend::record(m_recorder, work)
                              : metal::record(*this, *own, work.reads, work.results);
    }

    auto recording::copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded {
        m_target->begin(std::nullopt);
        return backend::copy(m_recorder, source, result);
    }

    device::device(const gpu::metal::device& native, const ml::metal::engine_options& options)
        : m_native(native), m_name(options.name.empty() ? "array" : std::format("{} array", options.name)),
          m_limits(limits_of(native)), m_facts(metal::facts_of(native)), m_compiler(options.compiler) {
        m_facts.largest_buffer = m_limits.bound;
        m_facts.narrow_float64 = options.narrow_float64;
        m_facts.prefer = options.prefer;
    }

    auto device::make(const gpu::metal::device& native, const ml::metal::engine_options& options)
        -> std::expected<metal::device, rei::error> {
        auto made = metal::device{native, options};
        if (!options.neural_engine) {
            return made;
        }

        return neural::unit::open(native).transform([&](neural::unit opened) -> metal::device {
            made.m_neural = std::move(opened);
            return std::move(made);
        });
    }

    auto device::leave_neural_engine() -> rei::error {
        m_neural.reset();
        m_programs.clear();

        return rei::error{device::out_of_memory, "the system gives this process no more surfaces"};
    }

    auto device::pipeline(const std::string& key, metal::pipeline_maker make)
        -> const metal::awaited_pipeline& {
        const auto found = m_pipelines.find(key);
        if (found != m_pipelines.end()) {
            return found->second;
        }

        constexpr auto beside_this_thread = std::launch::async | std::launch::deferred;
        return m_pipelines.emplace(key, std::async(beside_this_thread, std::move(make))).first->second;
    }

    auto device::pipeline_of(const backend::dispatch& dispatch) -> const metal::awaited_pipeline& {
        backend::write_key(dispatch.program, m_key);
        if (const auto found = m_pipelines.find(m_key); found != m_pipelines.end()) {
            return found->second;
        }

        const auto& [kernel, variant, constants, lanes] = dispatch.program;
        return pipeline(
            m_key,
            [native = m_native, kernel = std::string{kernel}, variant,
             constants = std::ranges::to<std::vector>(constants), lanes,
             arrays = dispatch.arrays.size()] -> metal::made_pipeline {
                return built_in(
                    native, {.kernel = kernel, .variant = variant, .constants = constants, .lanes = lanes},
                    arrays);
            });
    }

    auto device::memory_of(const device::allocation& allocation) noexcept -> backend::memory {
        const auto bytes = allocation.buffer->bytes();
        return {
            .handle = reinterpret_cast<std::uintptr_t>(allocation.buffer->handle()),
            .size = bytes.size(),
            .bytes = bytes,
        };
    }

    auto device::write(device::allocation& allocation, std::span<const std::byte> content)
        -> std::expected<void, rei::error> {
        std::ranges::copy(content, allocation.buffer->bytes().begin());
        return {};
    }

    auto device::read(const backend::memory& memory, std::uint64_t offset, std::span<std::byte> into)
        -> std::expected<void, rei::error> {
        std::ranges::copy(memory.bytes.subspan(offset, into.size()), into.begin());
        return {};
    }

    auto device::allocate(std::uint64_t size, backend::use use) const
        -> std::expected<device::allocation, rei::error> {
        const auto may_be_requested =
            m_neural && size >= backend::bytes_of_a_page && use != backend::use::readbacks;
        if (const auto surface = may_be_requested ? neural::unit::make_surface(size) : nullptr) {
            return gpu::metal::buffer::adopt(m_native, neural::unit::bytes_of(surface), surface)
                .transform([&](gpu::metal::buffer made) -> device::allocation {
                    return {
                        .buffer = std::make_shared<const gpu::metal::buffer>(std::move(made)),
                        .surface = surface,
                    };
                });
        }

        return gpu::metal::buffer::make(m_native,
                                        {
                                            .size = size,
                                            .name = use == backend::use::readbacks ? "readback" : m_name,
                                        })
            .transform([](gpu::metal::buffer made) -> device::allocation {
                return {.buffer = std::make_shared<const gpu::metal::buffer>(std::move(made))};
            });
    }

    auto device::choose(const ml::array& array) const -> backend::chosen {
        const auto* const own = std::get_if<nodes::kernel>(&ml::detail::operation::of(array).node());
        if (own != nullptr && !std::holds_alternative<std::string>(own->kernel->source)) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                "its shader is SPIR-V, and Metal takes text in Slang or in its own language",
            });
        }

        return backend::choose(m_facts, array);
    }

    auto device::join(backend::plan& plan) const -> void {
        if (m_neural && m_facts.prefer == ml::preference::speed) {
            neural::find_groups(plan);
            for (auto i = 0uz; i < plan.groups.size(); i++) {
                auto& group = plan.groups[i];
                const auto made = m_programs.find(group.text + group.origins);
                if (made != m_programs.end() && made->second) {
                    group.program = made->second;
                    neural::join(plan, i);
                }
            }
        }
        backend::join_tails(plan, &backend::takes_a_tail);
        backend::join_chains(plan, backend::limits_of_chains());
    }

    auto device::make_programs(const backend::plan& plan, const backend::constant_reader& read) -> bool {
        if (plan.groups.empty()) {
            return false;
        }

        m_evaluation++;
        auto made_one = false;
        for (const auto& group : plan.groups) {
            const auto key = group.text + group.origins;
            if (m_programs.contains(key)) {
                continue;
            }
            const auto [seen, is_first] = m_seen.try_emplace(key, m_evaluation);
            const auto comes_again = !is_first && std::exchange(seen->second, m_evaluation) < m_evaluation;
            if (!comes_again) {
                continue;
            }
            if (programs_of_the_process.fetch_add(1) >= most_programs) {
                programs_of_the_process--;
                continue;
            }

            const auto program = compiled(group, read);
            if (program) {
                m_programs.emplace(key, counted(*program));
                made_one = true;
                continue;
            }
            programs_of_the_process--;
            if (program.error().code() == gpu::metal::error_code::compile_failed) {
                m_programs.emplace(key, nullptr);
            }
        }
        std::erase_if(m_seen, [&](const auto& each) -> bool {
            return m_evaluation - each.second >= remembered_evaluations;
        });

        return made_one;
    }

    auto device::record(std::string_view name, backend::lender lender) -> metal::recording {
        return {*this, name, std::move(lender)};
    }

    auto device::submit(metal::recording recording, std::span<const gpu::metal::ticket> after)
        -> std::expected<gpu::metal::ticket, rei::error> {
        auto submitted = recording.target().submit(after);
        if (!submitted) {
            std::erase_if(m_pipelines, [](const auto& each) -> bool {
                const auto& [key, pipeline] = each;
                return is_ready(pipeline) && !pipeline.get();
            });
        }

        return submitted;
    }

    auto device::wait(gpu::metal::ticket ticket) const -> std::expected<void, rei::error> {
        return m_native.wait(ticket);
    }

    auto device::done(gpu::metal::ticket ticket) const noexcept -> bool {
        return m_native.done(ticket);
    }

    auto allocation_of(const backend::memory& memory) noexcept -> const device::allocation& {
        return *static_cast<const device::allocation*>(memory.owner.get());
    }
} // namespace rei::ml::backend::metal
