#include "rei/ml/vk/detail/recording.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include "rei/ml/vk/detail/chain.hpp"
#include "rei/ml/vk/detail/dispatch.hpp"
#include "rei/ml/vk/detail/memory.hpp"
#include "rei/ml/vk/detail/places.hpp"
#include "rei/ml/vk/detail/pool.hpp"
#include "rei/ml/vk/detail/shaders.hpp"
#include "rei/ml/vk/detail/tuned.hpp"
#include "rei/ml/vk/engine.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    namespace {
        constinit auto next_engine = std::atomic<std::uint64_t>{1};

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

    auto limits_of(const gpu::vk::device& device) -> detail::buffer_limits {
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
            .bound = bound / detail::memory_unit * detail::memory_unit,
            .allocated = largest / detail::memory_unit * detail::memory_unit,
        };
    }

    auto resources_of(const gpu::vk::device& device, const vk::engine_options& options)
        -> std::expected<detail::resources, rei::error> {
        auto matrices = device.cooperative_matrices();
        if (!matrices) {
            return std::unexpected(std::move(matrices).error());
        }

        auto enabled = vk::engine::features();
        std::erase_if(enabled, [&](gpu::vk::feature feature) -> bool { return !device.has(feature); });
        const auto subgroups = device.subgroups();
        const auto& limits = device.limits();
        auto facts = detail::facts_of(enabled, *matrices);
        facts.lanes = {.min = subgroups.min, .max = subgroups.max, .selectable = subgroups.selectable};
        facts.largest_buffer = detail::limits_of(device).bound;
        facts.offset_alignment = limits.minStorageBufferOffsetAlignment;
        facts.shared_memory = limits.maxComputeSharedMemorySize;
        facts.threads_of_a_group = std::min({
            limits.maxComputeWorkGroupInvocations,
            limits.maxComputeWorkGroupSize[0],
            limits.maxComputeWorkGroupSize[1],
        });
        facts.subgroups_of_a_group = most_subgroups(device);
        facts.most_groups = std::to_array(limits.maxComputeWorkGroupCount);
        facts.narrow_float64 = options.narrow_float64;
        facts.prefer = options.prefer;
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
            .pool = std::make_shared<detail::buffer_pool>(device, options.name, options.memory_limit),
            .compiler = gpu::vk::shader_compiler{options.compiler},
            .joins_steps = limits.maxPerStageDescriptorStorageBuffers > detail::limits_of_chains().inputs,
            .fuse = options.fuse,
            .overwrite_freed = options.overwrite_freed,
            .unused_tuning = std::move(table.unused),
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

    auto memory_of(std::shared_ptr<const gpu::vk::buffer> buffer) -> detail::memory {
        const auto handle = reinterpret_cast<std::uintptr_t>(buffer->handle());
        const auto size = buffer->size();

        return {.owner = std::move(buffer), .handle = handle, .size = size};
    }

    auto buffer_of(const detail::memory& memory) noexcept -> const gpu::vk::buffer& {
        return *static_cast<const gpu::vk::buffer*>(memory.owner.get());
    }

    auto write(const detail::memory& memory, std::span<const std::byte> content)
        -> std::expected<void, rei::error> {
        return const_cast<gpu::vk::buffer&>(detail::buffer_of(memory)).write(content);
    }

    target::target(detail::resources& resources, std::string_view name, detail::hole_source holes)
        : m_resources(resources), m_name(name), m_commands(resources.queue.record(name)),
          m_holes(std::move(holes)) {
        m_resources.pool->next_pass();
    }

    auto target::_key_of(const detail::program& program) -> const std::string& {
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

    auto target::_shader_of(std::string_view kernel, std::uint32_t variant)
        -> std::expected<gpu::vk::shader, rei::error> {
        auto name = std::format("{} {}", kernel, variant);
        if (const auto found = m_resources.shaders.find(name); found != m_resources.shaders.end()) {
            return found->second;
        }

        auto made =
            detail::module_of(kernel, variant)
                .and_then(
                    [](std::span<const std::uint32_t> words) -> std::expected<gpu::vk::shader, rei::error> {
                        return gpu::vk::shader::make(words);
                    });
        if (made) {
            m_resources.shaders.emplace(std::move(name), *made);
        }

        return made;
    }

    auto target::_pipeline_of(const detail::dispatch& dispatch)
        -> std::expected<detail::known_pipeline, rei::error> {
        const auto& [kernel, variant, constants, lanes] = dispatch.program;

        return pipeline(_key_of(dispatch.program),
                        [&] -> std::expected<gpu::vk::compute_pipeline_options, rei::error> {
                            auto shader = _shader_of(kernel, variant);
                            if (!shader) {
                                return std::unexpected(std::move(shader).error());
                            }
                            auto set = detail::layout_of(m_resources.device, dispatch.arrays.size());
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

    auto target::take_part() -> gpu::vk::commands {
        m_dispatches = 0;
        return std::exchange(m_commands, m_resources.queue.record(m_name));
    }

    auto target::lend(std::uint64_t bytes) -> std::expected<detail::lent_memory, rei::error> {
        if (auto hole = m_holes ? m_holes(bytes) : std::nullopt) {
            return std::move(*hole);
        }

        return m_resources.pool->lend(bytes).transform(
            [](detail::memory memory) -> detail::lent_memory { return {.memory = std::move(memory)}; });
    }

    auto target::run(const detail::dispatch& dispatch) -> detail::recorded {
        return _pipeline_of(dispatch).transform([&](const gpu::vk::compute_pipeline& pipeline) -> void {
            run(pipeline, dispatch.arrays, dispatch.pushed, dispatch.groups);
        });
    }

    auto target::run(const gpu::vk::compute_pipeline& pipeline, std::span<const detail::bound_memory> arrays,
                     std::span<const std::byte> pushed, std::array<std::uint32_t, 3> groups) -> void {
        if (!m_open) {
            m_open.emplace(m_commands);
        }
        m_descriptors.clear();
        for (const auto& [memory, offset, size] : arrays) {
            m_descriptors.emplace_back(static_cast<std::uint32_t>(m_descriptors.size()),
                                       detail::buffer_of(memory), offset, size);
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
        m_resources.pool->next_pass();
    }

    recording::recording(detail::resources& resources, std::string_view name, detail::hole_source holes)
        : m_target(std::make_unique<detail::target>(resources, name, std::move(holes))),
          m_recorder(resources.facts, *m_target) {}

    auto recording::commands() -> gpu::vk::commands& {
        m_recorder.wait_for_writes();
        return m_target->commands();
    }

    auto recording::take_part() -> gpu::vk::commands {
        m_recorder.wait_for_writes();
        return m_target->take_part();
    }
} // namespace rei::ml::vk::detail
