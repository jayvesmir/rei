#include "rei/ml/backend/metal/device.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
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
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/metal/engine.hpp"

namespace rei::ml::backend::metal {
    namespace {
        constexpr auto most_under_way = 3uz;
        constexpr auto buffer_of_pushed_words = 0U;
        constexpr auto buffer_of_the_first_array = 1U;

        auto limits_of(const gpu::metal::device& device) noexcept -> backend::limits {
            constexpr auto counted_in_32_bits = std::uint64_t{std::numeric_limits<std::uint32_t>::max()};
            const auto largest = device.limits().largest_buffer;

            return {
                .bound = std::min(largest, counted_in_32_bits) / backend::memory_unit * backend::memory_unit,
                .allocated = largest / backend::memory_unit * backend::memory_unit,
                .under_way = most_under_way,
            };
        }
    } // namespace

    target::target(metal::device& device, gpu::metal::commands commands, backend::lender lender)
        : m_device(device), m_commands(std::move(commands)), m_lender(std::move(lender)) {
        m_lender.pass_ended();
    }

    auto target::lend(std::uint64_t bytes) const -> std::expected<backend::lent_memory, rei::error> {
        return m_lender.lend(bytes);
    }

    auto target::run(const backend::dispatch& dispatch) -> backend::recorded {
        return m_device.pipeline_of(dispatch).transform([&](const metal::pipeline& pipeline) -> void {
            run(pipeline, dispatch.arrays, dispatch.pushed, dispatch.groups);
        });
    }

    auto target::run(const metal::pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                     std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void {
        const auto& [native, buffers] = pipeline;
        m_commands.bind(native);
        if (buffers.pushed && !pushed.empty()) {
            m_commands.push(*buffers.pushed, pushed);
        }
        for (const auto& [index, array] : std::views::zip(buffers.arrays, arrays)) {
            if (index) {
                m_commands.bind(*index, metal::buffer_of(array.memory), array.offset);
            }
        }
        m_commands.dispatch(groups[0], groups[1], groups[2]);
        m_dispatches++;
    }

    auto target::wait_for_writes() -> void {
        m_commands.barrier();
        m_lender.pass_ended();
    }

    recording::recording(metal::device& device, gpu::metal::commands commands, backend::lender lender)
        : m_target(std::make_unique<metal::target>(device, std::move(commands), std::move(lender))),
          m_recorder(device.facts(), *m_target) {}

    auto recording::ready(std::span<const backend::tensor> operands) -> void {
        m_recorder.ready(operands);
    }

    auto recording::compute(const backend::work& work) -> backend::recorded {
        const auto* const own = std::get_if<nodes::kernel>(&work.node.get());
        return own == nullptr ? backend::record(m_recorder, work)
                              : metal::record(*this, *own, work.reads, work.results);
    }

    auto recording::copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded {
        return backend::copy(m_recorder, source, result);
    }

    device::device(const gpu::metal::device& native, const ml::metal::engine_options& options,
                   backend::facts facts)
        : m_native(native), m_name(options.name.empty() ? "array" : std::format("{} array", options.name)),
          m_limits(limits_of(native)), m_facts(std::move(facts)), m_compiler(options.compiler) {}

    auto device::make(const gpu::metal::device& native, const ml::metal::engine_options& options)
        -> std::expected<metal::device, rei::error> {
        auto facts = metal::facts_of(native);
        facts.largest_buffer = limits_of(native).bound;
        facts.narrow_float64 = options.narrow_float64;
        facts.prefer = options.prefer;

        return metal::device{native, options, std::move(facts)};
    }

    auto device::_key_of(const backend::program& program) -> const std::string& {
        const auto add = [&](std::uint32_t word) -> void {
            const auto bytes = std::bit_cast<std::array<char, sizeof(word)>>(word);
            m_key.append(bytes.data(), bytes.size());
        };

        m_key.assign(program.kernel);
        m_key.push_back('\0');
        add(program.variant);
        for (const auto& constant : program.constants) {
            add(constant.id);
            add(constant.bits);
        }

        return m_key;
    }

    auto device::pipeline_of(const backend::dispatch& dispatch)
        -> std::expected<metal::known_pipeline, rei::error> {
        const auto& [kernel, variant, constants, lanes] = dispatch.program;

        return pipeline(_key_of(dispatch.program), [&] -> std::expected<metal::pipeline, rei::error> {
            const auto text = metal::text_of(kernel, variant);
            if (!text) {
                return std::unexpected(text.error());
            }

            auto name = std::format("{} {}", kernel, variant);
            auto specialize = std::vector<gpu::metal::specialization>{};
            for (const auto& [number, bits] : constants) {
                std::format_to(std::back_inserter(name), " {}={}", number, bits);
                specialize.emplace_back(number, bits);
            }
            auto options = gpu::metal::specialized(*text, specialize);
            options.name = std::move(name);

            auto native = gpu::metal::compute_pipeline::make(m_native, options);
            if (!native) {
                return std::unexpected(std::move(native).error());
            }
            if (lanes && native->lanes() != *lanes) {
                return std::unexpected(rei::error{
                    ml::error_code::no_kernel,
                    std::format("the kernel {} takes {} lanes, and the device runs it in {}", options.name,
                                *lanes, native->lanes()),
                });
            }

            const auto first = buffer_of_the_first_array;
            const auto last = first + static_cast<std::uint32_t>(dispatch.arrays.size());
            return metal::pipeline{
                .native = std::move(*native),
                .buffers =
                    {
                        .arrays = {std::from_range, std::views::iota(first, last)},
                        .pushed = buffer_of_pushed_words,
                    },
            };
        });
    }

    auto device::memory_of(const device::allocation& allocation) noexcept -> backend::memory {
        const auto bytes = allocation->bytes();
        return {
            .handle = reinterpret_cast<std::uintptr_t>(allocation->handle()),
            .size = bytes.size(),
            .bytes = bytes,
        };
    }

    auto device::write(device::allocation& allocation, std::span<const std::byte> content)
        -> std::expected<void, rei::error> {
        std::ranges::copy(content, allocation->bytes().begin());
        return {};
    }

    auto device::read(const backend::memory& memory, std::uint64_t offset, std::span<std::byte> into)
        -> std::expected<void, rei::error> {
        std::ranges::copy(memory.bytes.subspan(offset, into.size()), into.begin());
        return {};
    }

    auto device::allocate(std::uint64_t size, backend::use use) const
        -> std::expected<device::allocation, rei::error> {
        return gpu::metal::buffer::make(m_native,
                                        {
                                            .size = size,
                                            .name = use == backend::use::readbacks ? "readback" : m_name,
                                        })
            .transform([](gpu::metal::buffer made) -> device::allocation {
                return std::make_shared<const gpu::metal::buffer>(std::move(made));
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
        backend::join_tails(plan, &backend::takes_a_tail);
        backend::join_chains(plan, backend::limits_of_chains());
    }

    auto device::record(std::string_view name, backend::lender lender) -> metal::recording {
        return {*this, m_native.record(name), std::move(lender)};
    }

    auto device::submit(metal::recording recording, std::span<const gpu::metal::ticket> after) const
        -> std::expected<gpu::metal::ticket, rei::error> {
        return m_native.submit(std::move(recording.target().commands()), after);
    }

    auto device::wait(gpu::metal::ticket ticket) const -> std::expected<void, rei::error> {
        return m_native.wait(ticket);
    }

    auto device::done(gpu::metal::ticket ticket) const noexcept -> bool {
        return m_native.done(ticket);
    }

    auto buffer_of(const backend::memory& memory) noexcept -> const gpu::metal::buffer& {
        return **static_cast<const device::allocation*>(memory.owner.get());
    }
} // namespace rei::ml::backend::metal
