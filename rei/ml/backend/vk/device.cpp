#include "rei/ml/backend/vk/device.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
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
#include "rei/gpu/vk/buffer.hpp"
#include "rei/gpu/vk/commands.hpp"
#include "rei/gpu/vk/descriptor.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/pipeline.hpp"
#include "rei/gpu/vk/raw.hpp"
#include "rei/gpu/vk/shader.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/chains.hpp"
#include "rei/ml/backend/gpu/chain.hpp"
#include "rei/ml/backend/gpu/dispatch.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/backend/gpu/recorder.hpp"
#include "rei/ml/backend/gpu/steps.hpp"
#include "rei/ml/backend/memory.hpp"
#include "rei/ml/backend/places.hpp"
#include "rei/ml/backend/plan.hpp"
#include "rei/ml/backend/tails.hpp"
#include "rei/ml/backend/vk/shaders.hpp"
#include "rei/ml/backend/vk/tuned.hpp"
#include "rei/ml/backend/work.hpp"
#include "rei/ml/detail/graph.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/error_code.hpp"
#include "rei/ml/kernel.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::backend::vk {
    namespace {
        constexpr auto most_under_way = 2uz;

        auto most_subgroups(const gpu::vk::device& device) -> std::uint32_t {
            auto vulkan_13 = VkPhysicalDeviceVulkan13Properties{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
            };
            auto properties = VkPhysicalDeviceProperties2{
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &vulkan_13,
            };
            device.instance().raw().vkGetPhysicalDeviceProperties2(device.physical().handle, &properties);

            return vulkan_13.maxComputeWorkgroupSubgroups;
        }
    } // namespace

    target::target(vk::device& device, gpu::vk::commands commands, backend::lender lender)
        : m_device(device), m_commands(std::move(commands)), m_lender(std::move(lender)) {
        m_lender.pass_ended();
    }

    auto target::lend(std::uint64_t bytes) const -> std::expected<backend::lent_memory, rei::error> {
        return m_lender.lend(bytes);
    }

    auto target::run(const backend::dispatch& dispatch) -> backend::recorded {
        return m_device.pipeline_of(dispatch).transform(
            [&](const gpu::vk::compute_pipeline& pipeline) -> void {
                run(pipeline, dispatch.arrays, dispatch.pushed, dispatch.groups);
            });
    }

    auto target::run(const gpu::vk::compute_pipeline& pipeline, std::span<const backend::bound_memory> arrays,
                     std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void {
        if (!m_open) {
            m_open.emplace(m_commands);
        }
        m_descriptors.clear();
        for (const auto& [memory, offset, size] : arrays) {
            m_descriptors.emplace_back(static_cast<std::uint32_t>(m_descriptors.size()),
                                       vk::buffer_of(memory), offset, size);
        }

        auto& pass = m_open->pass;
        pass.bind(pipeline);
        pass.push_descriptors(0, m_descriptors);
        if (!pushed.empty()) {
            pass.push_constants(pushed);
        }
        pass.dispatch(groups[0], groups[1], groups[2]);
        m_dispatches++;
    }

    auto target::wait_for_writes() -> void {
        m_open.reset();
        m_lender.pass_ended();
    }

    recording::recording(vk::device& device, gpu::vk::commands commands, backend::lender lender)
        : m_target(std::make_unique<vk::target>(device, std::move(commands), std::move(lender))),
          m_recorder(device.facts(), *m_target) {}

    auto recording::commands() -> gpu::vk::commands& {
        m_recorder.wait_for_writes();
        return m_target->commands();
    }

    auto recording::upload(const backend::memory& memory, std::span<const std::byte> content) -> void {
        commands().upload(vk::buffer_of(memory), content);
    }

    auto recording::ready(std::span<const backend::tensor> operands) -> void {
        m_recorder.ready(operands);
    }

    auto recording::compute(const backend::work& work) -> backend::recorded {
        const auto* const own = std::get_if<nodes::kernel>(&work.node.get());
        return own == nullptr ? backend::record(m_recorder, work)
                              : vk::record(*this, *own, work.reads, work.results);
    }

    auto recording::copy(const backend::tensor& source, const backend::tensor& result) -> backend::recorded {
        if (source.storage.wrapped || !backend::contiguous(source) || !backend::contiguous(result)) {
            return backend::copy(m_recorder, source, result);
        }

        const auto width = std::uint64_t{ml::bits(source.dtype)} / 8;
        commands().copy(vk::buffer_of(source.storage.memory), vk::buffer_of(result.storage.memory),
                        {
                            .source_offset = source.storage.offset * width,
                            .destination_offset = result.storage.offset * width,
                            .size = backend::elements(source.extents) * width,
                        });

        return {};
    }

    device::device(const gpu::vk::device& native, const ml::vk::engine_options& options, backend::facts facts,
                   std::vector<std::string> unused_tuning)
        : m_native(native), m_queue(native.compute_queue().value_or(native.queue())),
          m_name(options.name.empty() ? "array" : std::format("{} array", options.name)),
          m_limits(vk::limits_of(native)), m_facts(std::move(facts)), m_compiler(options.compiler),
          m_joins_steps(native.limits().maxPerStageDescriptorStorageBuffers >
                        backend::limits_of_chains().inputs),
          m_unused_tuning(std::move(unused_tuning)) {}

    auto device::make(const gpu::vk::device& native, const ml::vk::engine_options& options)
        -> std::expected<vk::device, rei::error> {
        auto matrices = native.cooperative_matrices();
        if (!matrices) {
            return std::unexpected(std::move(matrices).error());
        }

        auto enabled = ml::vk::engine::features();
        std::erase_if(enabled, [&](gpu::vk::feature feature) -> bool { return !native.has(feature); });
        const auto subgroups = native.subgroups();
        const auto& limits = native.limits();
        auto facts = vk::facts_of(enabled, *matrices);
        facts.lanes = {.min = subgroups.min, .max = subgroups.max, .selectable = subgroups.selectable};
        facts.largest_buffer = vk::limits_of(native).bound;
        facts.offset_alignment = limits.minStorageBufferOffsetAlignment;
        facts.shared_memory = limits.maxComputeSharedMemorySize;
        facts.threads_of_a_group = std::min({
            limits.maxComputeWorkGroupInvocations,
            limits.maxComputeWorkGroupSize[0],
            limits.maxComputeWorkGroupSize[1],
        });
        facts.subgroups_of_a_group = most_subgroups(native);
        facts.most_groups = std::to_array(limits.maxComputeWorkGroupCount);
        facts.narrow_float64 = options.narrow_float64;
        facts.prefer = options.prefer;
        auto table = options.tuning
                         .transform([&](const ml::vk::tuning& tuning) -> vk::table {
                             return vk::table_of(facts, tuning, native.physical().name);
                         })
                         .value_or(vk::table{});
        facts.tuned = std::move(table.choices);

        return vk::device{native, options, std::move(facts), std::move(table.unused)};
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
        if (program.lanes) {
            add(*program.lanes);
        }

        return m_key;
    }

    auto device::_shader_of(std::string_view kernel, std::uint32_t variant)
        -> std::expected<gpu::vk::shader, rei::error> {
        auto name = std::format("{} {}", kernel, variant);
        if (const auto found = m_shaders.find(name); found != m_shaders.end()) {
            return found->second;
        }

        auto made =
            vk::module_of(kernel, variant)
                .and_then(
                    [](std::span<const std::uint32_t> words) -> std::expected<gpu::vk::shader, rei::error> {
                        return gpu::vk::shader::make(words);
                    });
        if (made) {
            m_shaders.emplace(std::move(name), *made);
        }

        return made;
    }

    auto device::pipeline_of(const backend::dispatch& dispatch)
        -> std::expected<vk::known_pipeline, rei::error> {
        const auto& [kernel, variant, constants, lanes] = dispatch.program;

        return pipeline(_key_of(dispatch.program),
                        [&] -> std::expected<gpu::vk::compute_pipeline_options, rei::error> {
                            auto shader = _shader_of(kernel, variant);
                            if (!shader) {
                                return std::unexpected(std::move(shader).error());
                            }
                            auto set = vk::layout_of(m_native, dispatch.arrays.size());
                            if (!set) {
                                return std::unexpected(std::move(set).error());
                            }

                            auto name = std::format("{} {}", kernel, variant);
                            auto specialize = std::vector<gpu::vk::specialization>{};
                            for (const auto& [number, bits] : constants) {
                                std::format_to(std::back_inserter(name), " {}={}", number, bits);
                                specialize.emplace_back(number, bits);
                            }
                            if (lanes) {
                                std::format_to(std::back_inserter(name), " lanes={}", *lanes);
                            }

                            return gpu::vk::compute_pipeline_options{
                                .shader = std::move(*shader),
                                .specialize = std::move(specialize),
                                .subgroup_size = lanes,
                                .sets = {std::move(*set)},
                                .push_constant_size = static_cast<std::uint32_t>(dispatch.pushed.size()),
                                .name = std::move(name),
                            };
                        });
    }

    auto device::memory_of(const gpu::vk::buffer& buffer) noexcept -> backend::memory {
        return {.handle = reinterpret_cast<std::uintptr_t>(buffer.handle()), .size = buffer.size()};
    }

    auto device::write(gpu::vk::buffer& buffer, std::span<const std::byte> content)
        -> std::expected<void, rei::error> {
        return buffer.write(content);
    }

    auto device::read(const backend::memory& memory, std::uint64_t offset, std::span<std::byte> into)
        -> std::expected<void, rei::error> {
        return vk::buffer_of(memory).read(into, offset);
    }

    auto device::allocate(std::uint64_t size, backend::use use) const
        -> std::expected<gpu::vk::buffer, rei::error> {
        const auto usage = gpu::vk::buffer_usage::storage_buffer | gpu::vk::buffer_usage::transfer_dst;
        if (use == backend::use::readbacks) {
            return gpu::vk::buffer::make(m_native, {
                                                       .size = size,
                                                       .usage = usage,
                                                       .host = gpu::vk::host_access::read_write,
                                                       .name = "readback",
                                                   });
        }

        const auto holds_numbers = use == backend::use::numbers;
        return gpu::vk::buffer::make(
            m_native, {
                          .size = size,
                          .usage = usage | gpu::vk::buffer_usage::transfer_src,
                          .host = holds_numbers ? gpu::vk::host_access::write : gpu::vk::host_access::none,
                          .name = m_name,
                      });
    }

    auto device::choose(const ml::array& array) const -> backend::chosen {
        const auto* const own = std::get_if<nodes::kernel>(&ml::detail::operation::of(array).node());
        if (own != nullptr && own->kernel->language == ml::shader_language::metal) {
            return std::unexpected(rei::error{
                ml::error_code::no_kernel,
                "its shader is text in Metal's language, and Vulkan takes text in Slang or SPIR-V",
            });
        }

        return backend::choose(m_facts, array);
    }

    auto device::join(backend::plan& plan) const -> void {
        backend::join_tails(plan, &backend::takes_a_tail);
        if (m_joins_steps) {
            backend::join_chains(plan, backend::limits_of_chains());
        }
    }

    auto device::record(std::string_view name, backend::lender lender) -> vk::recording {
        return {*this, m_queue.record(name), std::move(lender)};
    }

    auto device::submit(vk::recording recording, std::span<const gpu::vk::ticket> after) const
        -> std::expected<gpu::vk::ticket, rei::error> {
        return m_queue.submit(std::move(recording.commands()), after);
    }

    auto device::wait(gpu::vk::ticket ticket) const -> std::expected<void, rei::error> {
        return m_native.wait(ticket);
    }

    auto device::done(gpu::vk::ticket ticket) const noexcept -> bool {
        return m_native.done(ticket);
    }

    auto device::collect() const -> void {
        m_native.collect();
    }

    auto limits_of(const gpu::vk::device& device) -> backend::limits {
        auto maintenance = VkPhysicalDeviceMaintenance4Properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
        };
        auto vulkan_11 = VkPhysicalDeviceVulkan11Properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
            .pNext = &maintenance,
        };
        auto properties = VkPhysicalDeviceProperties2{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &vulkan_11,
        };
        device.instance().raw().vkGetPhysicalDeviceProperties2(device.physical().handle, &properties);

        const auto largest = std::min(vulkan_11.maxMemoryAllocationSize, maintenance.maxBufferSize);
        const auto bound =
            std::min(largest, VkDeviceSize{properties.properties.limits.maxStorageBufferRange});

        return {
            .bound = bound / backend::memory_unit * backend::memory_unit,
            .allocated = largest / backend::memory_unit * backend::memory_unit,
            .under_way = most_under_way,
        };
    }

    auto layout_of(const gpu::vk::device& device, std::size_t arrays)
        -> std::expected<gpu::vk::set_layout, rei::error> {
        return gpu::vk::set_layout::make(
            device, {
                        .bindings = std::views::iota(0U, static_cast<std::uint32_t>(arrays)) |
                                    std::views::transform([](std::uint32_t binding) -> gpu::vk::set_binding {
                                        return {
                                            .binding = binding,
                                            .type = gpu::vk::descriptor_type::storage_buffer,
                                            .stages = gpu::vk::shader_stage::compute,
                                        };
                                    }) |
                                    std::ranges::to<std::vector>(),
                        .pushed = true,
                    });
    }

    auto buffer_of(const backend::memory& memory) noexcept -> const gpu::vk::buffer& {
        return *static_cast<const gpu::vk::buffer*>(memory.owner.get());
    }
} // namespace rei::ml::backend::vk
